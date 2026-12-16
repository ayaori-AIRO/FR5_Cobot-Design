"""FR5 multi-view capture. P previews, A executes only after a successful preview."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import tempfile
import time
from threading import Thread
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import open3d as o3d
import rclpy
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import DisplayTrajectory
from moveit_msgs.srv import GetPositionIK, GetPositionFK
from scipy.spatial.transform import Rotation

from camera import Camera, ROOT, DEPTH_FRAMES, median_depth
import workspace

sys.path.insert(0, str(ROOT / "calibration/eye_in_hand"))
from handeye_motion import JOINTS, Replay, plan_request
from wrist_handeye import FlangeFeedback

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "config/scan_poses.json"
WRIST_CAL = ROOT / "calibration/eye_in_hand/result/result.json"


def feedback_gap(error):
    return str(error) in (
        "No FR5 feedback near image: FR5 feedback queries exceeded the sampling window",
        "Incomplete FR5 feedback around image",
    )


class FeedbackTimeout(ValueError):
    """No continuous, recent stationary interval within the read deadline."""


class ReturnUnverified(ValueError):
    def __init__(self, folder, error):
        self.folder = folder
        super().__init__(f"촬영 완료 · 정면 복귀 미확인 | {error}")


class ScanReplay(Replay):
    def measured(self, *, timeout=3.):
        # Retry only the stationary read, never a trajectory or a stale image stamp.
        deadline = time.monotonic()+timeout
        warned = False
        while not self.stop.is_set():
            try:
                joints = super().measured()
            except ValueError as exc:
                if not feedback_gap(exc):
                    raise
                if time.monotonic() >= deadline:
                    raise FeedbackTimeout(f"FR5 정지 피드백 복구 시간 초과 | {exc}") from exc
                if not warned:
                    print("FR5 피드백 지연 | 새 정지 상태 확인 중", flush=True)
                    warned = True
                self.stop.wait(.1)
                continue
            if not self.stop.is_set():
                return joints
        raise ValueError("중단 요청")


def wrist_transform():
    data = json.loads(WRIST_CAL.read_text())
    if (data["parent"], data["child"], data["units"]) != ("fairino_flange", "wrist_color_optical_frame", "m"):
        raise ValueError("손목 보정 파일을 확인하세요.")
    return np.array(data["parent_T_child"])


def record_front(feedback):
    flange, joints = feedback.at_rest(feedback.clock.now().nanoseconds)
    camera = flange @ wrist_transform()
    angle = np.rad2deg(np.arcsin(-camera[2, 2]))
    data = dict(joints_rad=joints.tolist(), base_T_flange=flange.tolist(),
                downward_deg=float(angle))
    REFERENCE.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=REFERENCE.parent, delete=False) as stream:
        json.dump(data, stream, indent=2)
    Path(stream.name).replace(REFERENCE)
    print(f"정면 자세 저장 {angle:.1f}도 | {REFERENCE}")


def viewpoints(front, vertices):
    center = vertices.mean(axis=0)
    center[2] += .05
    # Looking forward from the base, +Y is left. The view axis points back toward the center.
    direction = center[:2] - front[:2, 3]
    if np.linalg.norm(direction) < .08:
        raise ValueError("정면 자세에서 작업대 방향을 결정할 수 없습니다.")
    forward = np.r_[direction / np.linalg.norm(direction), 0.]
    up = np.array([0., 0., 1.])
    poses = {"front": front}
    for name, angle, distance in (("right", 30, .61), ("left", -38, .61), ("top", 0, .48)):
        rotation = Rotation.from_euler("z", angle, degrees=True)
        z = -up if name == "top" else (rotation.apply(forward)-up)/np.sqrt(2)
        # Keep the camera roll close to the front pose to limit wrist rotation.
        x = front[:3, 0] - z * (front[:3, 0] @ z)
        x /= np.linalg.norm(x)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((x, np.cross(z, x), z))
        pose[:3, 3] = center - distance*z
        poses[name] = pose
    return poses


def inverse_kinematics(motion, client, seed, pose):
    req = GetPositionIK.Request()
    ik = req.ik_request
    ik.group_name = "fairino5_v6_group"
    ik.ik_link_name = "wrist3_link"
    ik.robot_state.is_diff = True
    ik.robot_state.joint_state.name = JOINTS
    ik.robot_state.joint_state.position = seed.tolist()
    ik.avoid_collisions = True
    ik.timeout.sec = 1
    ik.pose_stamped = PoseStamped()
    ik.pose_stamped.header.frame_id = "base_link"
    target = ik.pose_stamped.pose
    # The URDF flange is 100 mm along wrist3_link Z.
    target.position.x, target.position.y, target.position.z = pose[:3, 3] - .100*pose[:3, 2]
    q = target.orientation
    q.x, q.y, q.z, q.w = Rotation.from_matrix(pose[:3, :3]).as_quat()
    reply = motion.wait(client.call_async(req), 4.)
    if reply.error_code.val != 1:
        raise ValueError(f"IK 실패 {reply.error_code.val}")
    state = reply.solution.joint_state
    result = np.array([state.position[state.name.index(j)] for j in JOINTS])
    if not np.isfinite(result).all() or np.max(np.abs(result-seed)) > np.deg2rad(95):
        raise ValueError("관절 이동 범위를 벗어났습니다.")
    return result


def check_height(motion, fk, path, minimum_z):
    # Check the flange along the path because the tabletop mesh is visual-only.
    req = GetPositionFK.Request()
    req.header.frame_id = "base_link"
    req.fk_link_names = ["fairino_flange"]
    req.robot_state.is_diff = True
    req.robot_state.joint_state.name = JOINTS
    last = None
    for index, joints in enumerate(path):
        if last is not None and index < len(path)-1 and np.max(abs(last-joints)) < .04:
            continue
        req.robot_state.joint_state.position = joints.tolist()
        result = motion.wait(fk.call_async(req), 2.)
        if result.error_code.val != 1 or not result.pose_stamped:
            raise ValueError("경로 높이 확인 실패")
        height = result.pose_stamped[0].pose.position.z
        if not np.isfinite(height) or height < minimum_z:
            raise ValueError(f"플랜지 높이 부족 {height*1000:.0f} mm")
        last = joints


def scan_request(start, goal, *, slow=False):
    return plan_request(start, goal, scaling=.05 if slow else .10)


def preview(motion, client, publisher, poses, start, minimum_z, *, slow=False):
    if not client.wait_for_service(timeout_sec=3) or not motion.plan.wait_for_service(timeout_sec=3):
        raise ValueError("MoveIt IK 및 계획 서비스가 필요합니다.")
    fk = motion.node.create_client(GetPositionFK, "/compute_fk")
    if not fk.wait_for_service(timeout_sec=2):
        raise ValueError("MoveIt FK 서비스가 필요합니다.")
    display = DisplayTrajectory()
    display.trajectory_start.joint_state.name = JOINTS
    display.trajectory_start.joint_state.position = start.tolist()
    targets = {"front": (start, None)}
    previous = start
    travel_seconds = 0.
    for name in ("right", "via_front", "left", "top", "return_front"):
        print(f"{name} 계획 중", flush=True)
        if name in ("via_front", "return_front"):
            goal = start
        else:
            goal = inverse_kinematics(motion, client, previous, poses[name] @ np.linalg.inv(wrist_transform()))
        request = scan_request(previous, goal, slow=slow)
        reply = motion.wait(motion.plan.call_async(request), 10.).motion_plan_response
        if reply.error_code.val != 1:
            raise ValueError(f"{name} 경로 계획 실패 {reply.error_code.val}")
        jt = reply.trajectory.joint_trajectory
        order = [jt.joint_names.index(j) for j in JOINTS]
        path = np.array([p.positions for p in jt.points])[:, order]
        if (not np.isfinite(path).all() or (path < np.minimum(previous, goal)-np.deg2rad(1)).any()
                or (path > np.maximum(previous, goal)+np.deg2rad(1)).any()):
            raise ValueError("예상 관절 범위를 벗어난 우회 경로입니다.")
        if not np.allclose(path[-1], goal, atol=.005, rtol=0):
            raise ValueError("촬영 자세와 계획 종점이 다릅니다.")
        check_height(motion, fk, path, minimum_z)
        duration = jt.points[-1].time_from_start
        travel_seconds += duration.sec + duration.nanosec*1e-9
        display.trajectory.append(reply.trajectory)
        targets[name] = (goal, reply.trajectory)
        previous = goal
    motion.node.destroy_client(fk)
    publisher.publish(display)
    print(f"스캔 관절 속도·가속도 배율 {request.motion_plan_request.max_velocity_scaling_factor:.0%}"
          f" | 계획 이동 시간 {travel_seconds:.1f}초 (촬영·대기 제외)", flush=True)
    return targets


def capture(camera, feedback, after, expected, stop):
    deadline = time.monotonic()+6
    reason = "RGB 또는 정렬 깊이 수신 실패"
    while time.monotonic() < deadline:
        if stop.is_set():
            raise ValueError("중단 요청")
        pair = camera.read()
        if pair is None or camera.stamp_ns < after:
            time.sleep(.02)
            continue
        try:
            flange, joints = feedback.at_rest(camera.stamp_ns)
        except ValueError as exc:
            reason = str(exc)
            continue
        if not np.allclose(joints, expected, atol=.01, rtol=0):
            raise ValueError("촬영 자세가 계획과 다릅니다.")
        image, depth = pair
        if np.count_nonzero(depth) < depth.size*.1:
            reason = "유효 깊이 부족"
            continue
        return image, depth, flange, joints
    raise ValueError(reason)


def save_view(folder, name, camera, sample, transform):
    image, depth, flange, joints = sample
    valid = depth > 0
    xyz = camera.optical_rays[valid]*depth[valid, None]
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz @ transform[:3, :3].T + transform[:3, 3])
    cloud.colors = o3d.utility.Vector3dVector(image[valid][:, ::-1]/255.)
    if not o3d.io.write_point_cloud(str(folder / f"{name}.ply"), cloud):
        raise OSError(f"{name} PLY 저장 실패")
    np.savez_compressed(folder / f"{name}.npz", bgr=image, depth_m=depth,
                        stamp_ns=camera.stamp_ns, depth_frames=DEPTH_FRAMES if name == "worktable" else 1,
                        base_T_optical=transform, base_T_flange=flange,
                        joints_rad=joints, k=camera.info.k, d=camera.info.d)
    print(f"{name} 저장 완료", flush=True)


def clearance(fixed, depth, config):
    from segmentation import segment
    points, objects = segment(fixed, depth, config)
    if not objects:
        raise ValueError("작업 영역에서 물체를 찾지 못했습니다.")
    highest = max(np.percentile(points[obj.pixels][:, 2], 99) for obj in objects)
    # Reserve 220 mm for the AG95 and 40 mm of additional vertical clearance.
    return max(.32, highest + .26)


def capture_worktable(camera, motion, after, target, config, minimum_z):
    # A lost feedback interval cannot be recovered for old frame timestamps.
    for attempt in range(2):
        try:
            return worktable_burst(camera, motion, after, target, config, minimum_z)
        except ValueError as exc:
            if attempt or not feedback_gap(exc) or motion.stop.is_set():
                raise
            print("FR5 피드백 지연 | 작업대 영상 15장 새로 수집", flush=True)
            after = motion.node.get_clock().now().nanoseconds


def worktable_burst(camera, motion, after, target, config, minimum_z):
    image, depth, _, _ = capture(camera, motion.feedback, after, target, motion.stop)
    first = stamp = camera.stamp_ns
    samples = deque([(stamp, depth)])
    deadline = time.monotonic()+10
    clock = motion.node.get_clock()
    expired = 0
    print(f"작업대 깊이 수집 중 | 2초 이내 {DEPTH_FRAMES}장", flush=True)
    while len(samples) < DEPTH_FRAMES:
        if motion.stop.is_set():
            raise ValueError("중단 요청")
        if time.monotonic() >= deadline:
            cutoff = clock.now().nanoseconds-2_000_000_000
            recent = sum(t >= cutoff for t, _ in samples)
            expired += len(samples)-recent
            raise ValueError(f"작업대 깊이 수집 시간 초과 | 최근 2초 {recent}/{DEPTH_FRAMES}장, "
                             f"만료 {expired}장. 작업대 RGB와 정렬 깊이 수신을 확인하세요.")
        pair = camera.read()
        if pair is None or camera.stamp_ns <= stamp:
            time.sleep(.005)
            continue
        stamp = camera.stamp_ns
        age = clock.now().nanoseconds-stamp
        if age < -500_000_000:
            raise ValueError("작업대 영상 시간 불일치")
        image, depth = pair
        if age >= 500_000_000 or np.count_nonzero(depth) < depth.size*.1:
            continue
        while samples and stamp-samples[0][0] > 2_000_000_000:
            samples.popleft()
            expired += 1
            if expired == 1:
                print("작업대 깊이 수신 지연 | 정지 상태에서 최신 영상 수집 중", flush=True)
        samples.append((stamp, depth))
    if samples[0][0] != first:
        _, initial = motion.feedback.at_rest(samples[0][0])
        if not np.allclose(initial, target, atol=.01, rtol=0):
            raise ValueError("작업대 촬영 중 자세 변경")
    frames = [sample for _, sample in samples]
    flange, joints = motion.feedback.at_rest(stamp)
    if not np.allclose(joints, target, atol=.01, rtol=0):
        raise ValueError("작업대 촬영 중 자세 변경")
    filtered = median_depth(frames)
    # Keep the original height checks on raw depth as well.
    for sample in (frames[0], frames[-1], filtered):
        if clearance(camera, sample, config) > minimum_z:
            raise ValueError("물체 높이가 변경됐습니다. 다시 계획하세요.")
    return image, filtered, flange, joints


def scan(motion, fixed, wrist, plans, config, minimum_z):
    started = time.monotonic()
    results = HERE / "result"
    results.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="scan_", dir=results))
    print(folder, flush=True)
    (folder / "workspace.json").write_text(json.dumps(config, indent=2))
    for name, (target, trajectory) in plans.items():
        if motion.stop.is_set():
            raise ValueError("중단 요청")
        try:
            if trajectory is not None:
                print(f"{name} 이동 준비", flush=True)
                motion.execute_checked(trajectory)
            time.sleep(.4)
            if name == "return_front":
                print("촬영 완료 | 정면 도착 확인 중", flush=True)
                if not np.allclose(motion.measured(timeout=8.), target, atol=.005, rtol=0):
                    raise ValueError("정면 복귀 후 관절값을 확인하세요.")
        except FeedbackTimeout as exc:
            if name != "return_front" or motion.stop.is_set():
                raise
            # The timeout may be before dispatch or after arrival. Never resend.
            raise ReturnUnverified(folder, exc) from exc
        if name == "return_front":
            print(f"5개 시점 저장 및 정면 복귀 완료. 총 {time.monotonic()-started:.1f}초", flush=True)
            return folder
        after = motion.node.get_clock().now().nanoseconds
        if name == "front":
            fixed_frame = capture_worktable(fixed, motion, after, target, config, minimum_z)
            save_view(folder, "worktable", fixed, fixed_frame, fixed.transform)
        if name.startswith("via"):
            continue
        after = motion.node.get_clock().now().nanoseconds
        sample = capture(wrist, motion.feedback, after, target, motion.stop)
        save_view(folder, name, wrist, sample, sample[2] @ wrist_transform())


def run(node, feedback, *, slow=False, control=None):
    """One scan pipeline. Qt supplies the confirmation instead of OpenCV keys."""
    from pick_one import RemoteCmdInterface, command, opening, gripper_state, pose_check, require
    from tilt_rviz import flange
    motion = ScanReplay(node, feedback)
    if control is not None:
        motion.stop = control.stop
    gripper = node.create_client(RemoteCmdInterface, '/fairino_remote_command_service')
    client = node.create_client(GetPositionIK, "/compute_ik")
    pub = node.create_publisher(DisplayTrajectory, "/display_planned_path", 1)
    fixed = Camera(node, queue_size=DEPTH_FRAMES)
    wrist = Camera(node, "wrist")
    worker = Thread(target=rclpy.spin, args=(node,), daemon=True)
    worker.start()
    title = "FR5 Scan | P preview | A move and capture | Q stop"
    plans = None
    executor = ThreadPoolExecutor(max_workers=1)
    job = None
    try:
        reference = json.loads(REFERENCE.read_text())
        start = np.array(reference["joints_rad"])
        front = np.array(reference["base_T_flange"]) @ wrist_transform()
        fixed_frame = wrist_frame = None
        deadline = time.monotonic()+8
        while fixed_frame is None or wrist_frame is None:
            if time.monotonic() > deadline:
                raise ValueError("worktable 및 wrist 정렬 깊이 입력을 확인하세요.")
            fixed_frame = fixed.read() or fixed_frame
            wrist_frame = wrist.read() or wrist_frame
            time.sleep(.02)
        config = workspace.load(fixed)
        if not config:
            raise ValueError("먼저 main.py에서 작업 영역을 등록하세요.")
        poses = viewpoints(front, np.array(config["vertices_m"]))

        def ready(initial):
            def send(txt):
                return command(motion, gripper, txt)
            require(gripper.wait_for_service(timeout_sec=4.), '그리퍼 서비스 없음')
            require(opening(send) >= 98 and gripper_state(send) == 1, 'AG95 완전 열림 필요')
            require(np.max(abs(motion.measured()-initial)) < .001, '시작 자세 변경')
            pose_check(feedback.at_rest(node.get_clock().now().nanoseconds)[0], flange(initial))
            require(pub.get_subscription_count() > 0, 'RViz 경로 표시를 켜주세요.')

        def prepare():
            initial = motion.measured()
            require(np.allclose(initial, start, atol=.005, rtol=0), '저장한 정면 자세에서 시작하세요.')
            ready(initial)
            frame = fixed.read(latest=True)
            require(frame is not None and abs(node.get_clock().now().nanoseconds-fixed.stamp_ns)
                    <= 500_000_000, '최신 작업대 깊이 영상이 필요합니다.')
            minimum = clearance(fixed, frame[1], config) + .005
            path = preview(motion, client, pub, poses, start, minimum, slow=slow)
            return initial, path, minimum

        def capture_plan(initial, path, minimum):
            ready(initial)
            return scan(motion, fixed, wrist, path, config, minimum)

        if control is not None:
            plans = prepare()
            require(control.confirm('scan') == 'A', '스캔 취소')
            return capture_plan(*plans)

        while rclpy.ok():
            if job and job.done():
                return job.result()
            display = np.hstack([cv2.resize(camera.preview(), (640, 480)) for camera in (fixed, wrist)])
            status = "Scanning / returning | Q stop" if job else ("A: move and capture" if plans else "P: preview")
            cv2.putText(display, status, (10, 30), 0, .7, (0, 255, 255), 2)
            cv2.imshow(title, display)
            key = cv2.waitKey(30) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if job:
                continue
            if key in (ord("p"), ord("P")):
                plans = None
                try:
                    plans = prepare()
                    print("RViz 경로 확인 후 A를 누르면 로봇이 움직입니다.", flush=True)
                except (ValueError, TimeoutError) as error:
                    print(error, flush=True)
            elif key in (ord("a"), ord("A")) and plans:
                job = executor.submit(capture_plan, *plans)
    finally:
        motion.stop.set()
        executor.shutdown(wait=True)
        if control is None:
            cv2.destroyAllWindows()
        rclpy.try_shutdown()
        worker.join(timeout=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-front", action="store_true", help="현재 정지 자세를 새 정면 기준으로 저장")
    parser.add_argument("--slow", action="store_true", help="기존 스캔 관절 속도·가속도 배율 5%% 사용 (기본 10%%)")
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("worktable_scan")
    feedback = FlangeFeedback(node.get_clock(), use_rpc=True)
    try:
        if args.record_front:
            time.sleep(.8)
            record_front(feedback)
        else:
            run(node, feedback, slow=args.slow)
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        raise SystemExit(str(exc))
    finally:
        feedback.stop.set()
        node.destroy_node()
        rclpy.try_shutdown()
