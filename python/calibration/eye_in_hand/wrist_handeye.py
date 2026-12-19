"""Collect stationary eye-in-hand observations from the wrist RealSense ROS stream."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import socket
import struct
import tempfile
import time
import xmlrpc.client
from pathlib import Path
from threading import Event, Lock, Thread

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image


def transform(rotation, position):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = np.ravel(position)
    return matrix


class FeedbackTransport(xmlrpc.client.Transport):
    def make_connection(self, host):
        conn = super().make_connection(host)
        conn.timeout = 1
        return conn


class FlangeFeedback:
    """Read FR5 state frames. Timestamps are host receipt times in the ROS clock."""
    def __init__(self, clock, *, use_rpc=False, retry_slow_sample=False, log_dir=None, mode="rpc"):
        self.retry_slow_sample = retry_slow_sample
        self.slow_samples = 0
        self.last_slow_ms = 0.
        self.clock = clock
        self.frames = deque(maxlen=1024)
        self.lock = Lock()
        self.stop = Event()
        self.error = "Waiting for FR5 feedback"
        self.source = "FR5 read-only XML-RPC" if use_rpc else "FR5 state port 20004"
        self.timing = None
        if use_rpc and log_dir is not None:
            from rpc_timing import RpcTiming
            self.timing = RpcTiming(log_dir, mode)
        self.worker = Thread(target=self.receive_rpc if use_rpc else self.receive, daemon=True)
        self.worker.start()

    def close(self):
        self.stop.set()
        self.worker.join(timeout=1.2)
        if self.timing:
            self.timing.close()

    def receive_rpc(self):
        # ros2_control already consumes port 20004 during automatic movement.
        methods = ('GetActualToolFlangePose', 'GetActualJointSpeedsDegree', 'GetActualJointPosDegree')
        while not self.stop.is_set():
            start = elapsed = None
            durations = {}
            outcome = 'connection_error'
            try:
                with xmlrpc.client.ServerProxy("http://192.168.58.2:20003/RPC2",
                                               transport=FeedbackTransport()) as controller:
                    while not self.stop.is_set():
                        durations = dict.fromkeys(methods)
                        elapsed = None
                        outcome = 'rpc_error'
                        start = self.clock.now().nanoseconds
                        values = []
                        for name in methods:
                            before = time.perf_counter_ns()
                            try:
                                reply = getattr(controller, name)(1)
                            finally:
                                durations[name] = (time.perf_counter_ns()-before)/1e6
                            outcome = 'invalid_reply'
                            if not isinstance(reply, (list, tuple)) or len(reply) != 7 or reply[0] != 0:
                                raise ValueError(f"{name} failed: {reply}")
                            vector = np.asarray(reply[1:], dtype=float)
                            if not np.isfinite(vector).all():
                                raise ValueError(f"Invalid {name} feedback")
                            values.append(vector)
                            outcome = 'rpc_error'
                        end = self.clock.now().nanoseconds
                        elapsed = (end-start)/1e6
                        if self.retry_slow_sample and end - start > 40_000_000:
                            # A slow but complete response does not invalidate the RPC
                            # connection. Require an entirely new stationary interval.
                            with self.lock:
                                cleared = len(self.frames)
                                self.frames.clear()
                                self.slow_samples += 1
                                self.last_slow_ms = (end-start)/1e6
                                self.error = "FR5 feedback queries exceeded the sampling window"
                            if self.timing:
                                self.timing.sample(start, elapsed, durations, 'slow', cleared)
                            self.stop.wait(.02)
                            continue
                        if not 0 <= end - start <= 40_000_000:
                            outcome = 'slow' if end > start else 'clock_error'
                            raise ValueError("FR5 feedback queries exceeded the sampling window")
                        with self.lock:
                            self.frames.append(((start + end) // 2, *values))
                            if self.retry_slow_sample:
                                self.error = "No matching timestamp"
                        if self.timing:
                            self.timing.sample(start, elapsed, durations, 'ok')
                        self.stop.wait(.02)
            except (OSError, ValueError, xmlrpc.client.Error) as exc:
                with self.lock:
                    cleared = len(self.frames)
                    self.frames.clear()
                    self.error = str(exc)
                if self.timing:
                    if start is not None and elapsed is None:
                        elapsed = (self.clock.now().nanoseconds-start)/1e6
                    self.timing.sample(start, elapsed, durations, outcome, cleared, str(exc))
                self.stop.wait(.5)

    def receive(self):
        while not self.stop.is_set():
            try:
                with socket.create_connection(("192.168.58.2", 20004), timeout=1) as sock:
                    buffer = bytearray()
                    while not self.stop.is_set():
                        chunk = sock.recv(8192)
                        if not chunk:
                            raise OSError("FR5 disconnected")
                        stamp = self.clock.now().nanoseconds
                        buffer.extend(chunk)
                        while len(buffer) >= 5:
                            size = int.from_bytes(buffer[3:5], "little") + 7
                            if buffer[:2] != b"ZZ" or not 210 <= size <= 16384:
                                raise ValueError("Invalid FR5 state frame")
                            if len(buffer) < size:
                                break
                            packet = buffer[:size]
                            del buffer[:size]
                            if sum(packet[:-2]) % 65536 != int.from_bytes(packet[-2:], "little"):
                                raise ValueError("FR5 state checksum mismatch")
                            # Packed fields in SDK robot_types.h: flange mm/deg, then joint deg/s.
                            joints = struct.unpack_from("<6d", packet, 16)
                            pose = struct.unpack_from("<6d", packet, 112)
                            speeds = struct.unpack_from("<6d", packet, 160)
                            with self.lock:
                                self.frames.append((stamp, pose, speeds, joints))
            except (OSError, ValueError) as exc:
                with self.lock:
                    self.frames.clear()
                    self.error = str(exc)
                self.stop.wait(.5)

    def at_rest(self, stamp):
        # Require a continuous stationary interval bracketing image acquisition.
        deadline = time.monotonic() + .4
        while time.monotonic() < deadline:
            with self.lock:
                if self.frames and self.frames[-1][0] >= stamp + 150_000_000:
                    break
            time.sleep(.01)
        with self.lock:
            frames = [f for f in self.frames if abs(f[0] - stamp) <= 200_000_000]
            error = self.error
        if not frames:
            raise ValueError("No FR5 feedback near image: " + error)
        if (frames[0][0] > stamp - 100_000_000 or frames[-1][0] < stamp + 100_000_000
                or any(b[0] - a[0] > 80_000_000 for a, b in zip(frames, frames[1:]))):
            raise ValueError("Incomplete FR5 feedback around image")
        poses = np.array([f[1] for f in frames])
        speeds = np.array([f[2] for f in frames])
        if not np.isfinite(poses).all() or not np.isfinite(speeds).all():
            raise ValueError("Invalid flange feedback")
        rotations = Rotation.from_euler("xyz", poses[:, 3:], degrees=True)
        if (np.abs(speeds).max() > .5 or np.ptp(poses[:, :3], axis=0).max() > 1
                or (rotations[0].inv() * rotations).magnitude().max() > np.deg2rad(.2)):
            raise ValueError("Flange moving: wait until stationary")
        i = min(range(len(frames)), key=lambda i: abs(frames[i][0] - stamp))
        joints = np.deg2rad(frames[i][3])
        if not np.isfinite(joints).all():
            raise ValueError("Invalid FR5 joint feedback")
        return transform(rotations[i].as_matrix(), poses[i, :3] / 1000), joints


def solve(samples):
    wrists, boards = map(np.stack, zip(*samples))
    # A single rotation axis cannot constrain every component of hand-eye pose.
    relative = wrists[0, :3, :3].T @ wrists[:, :3, :3]
    spans = np.linalg.svd(Rotation.from_matrix(relative).as_rotvec(), compute_uv=False)
    if spans[1] < 0.25:
        raise ValueError("Need more orientations about a second wrist axis")
    r, t = cv2.calibrateHandEye(wrists[:, :3, :3], wrists[:, :3, 3],
                                boards[:, :3, :3], boards[:, :3, 3],
                                method=cv2.CALIB_HAND_EYE_PARK)
    if not np.isfinite(r).all() or not np.isfinite(t).all() or abs(np.linalg.det(r)-1) > 0.001:
        raise ValueError("Unstable solution: collect more diverse poses")
    return transform(r, t)


def detect_board(msg, info, board, detector, board_ids):
    if msg.encoding != 'rgb8' or info.distortion_model != 'plumb_bob':
        raise RuntimeError(f"Unsupported camera model: {msg.encoding}, {info.distortion_model}")
    raw = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    frame = cv2.cvtColor(raw[:, :msg.width*3].reshape(msg.height, msg.width, 3), cv2.COLOR_RGB2BGR)
    corners, ids, _, _ = detector.detectBoard(frame)
    count = 0 if ids is None else len(ids)
    full_board = count == len(board_ids) and np.array_equal(np.sort(ids.ravel()), board_ids)
    rms = None
    pose = None
    enough_corners = count >= 6
    if enough_corners and not board.checkCharucoCornersCollinear(ids):
        obj, img = board.matchImagePoints(corners, ids)
        k, d = np.reshape(info.k, (3, 3)), np.asarray(info.d)
        ok, rv, tv = cv2.solvePnP(obj, img, k, d)
        if not ok:
            return frame, count, full_board, None, None
        projected = cv2.projectPoints(obj, rv, tv, k, d)[0]
        rms = np.sqrt(np.mean(np.sum((projected-img)**2, axis=-1)))
        if ok and tv[2, 0] > 0 and rms < 1.5:
            pose = transform(cv2.Rodrigues(rv)[0], tv)
        cv2.aruco.drawDetectedCornersCharuco(frame, corners, ids)
    return frame, count, full_board, pose, rms


def latest_image_pair(wrist_images, worktable_images, now_ns):
    """Newest usable wrist exposure with its nearest fresh worktable exposure."""
    def recent(images):
        result = []
        for image in images.copy():
            stamp = image.header.stamp
            ns = stamp.sec * 1_000_000_000 + stamp.nanosec
            if 0 <= now_ns - ns <= 600_000_000:
                result.append((ns, image))
        return result

    references = recent(worktable_images)
    if references:
        for ns, wrist_image in reversed(recent(wrist_images)):
            ref_ns, ref_image = min(references, key=lambda item: abs(item[0] - ns))
            if abs(ref_ns - ns) <= 50_000_000:
                return wrist_image, ref_image
    return None


def dual_estimate(samples, reference_boards):
    estimates = np.stack([np.linalg.inv(wrist) @ base_board @ np.linalg.inv(board)
                          for (wrist, board), base_board in zip(samples, reference_boards)])
    rotation = Rotation.from_matrix(estimates[:, :3, :3]).mean()
    return transform(rotation.as_matrix(), estimates[:, :3, 3].mean(axis=0))


def camera_transform(data, parent, child):
    pose = np.asarray(data.get('parent_T_child'), dtype=float)
    if ((data.get('parent'), data.get('child'), data.get('units')) != (parent, child, 'm')
            or pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) < 0):
        raise ValueError(f'Invalid calibration: {parent} -> {child}')
    return pose


def fixed_from_wrist(samples, fixed_boards, flange_camera, previous=None):
    """Solve base_T_fixed from simultaneous views, keeping flange_T_wrist fixed."""
    if len(samples) != 24 or len(fixed_boards) != len(samples):
        raise ValueError('Need 24 synchronized board pairs')
    base = np.stack([flange @ flange_camera @ camera_board for flange, camera_board in samples])
    fixed = np.stack(fixed_boards)
    estimates = base @ np.linalg.inv(fixed)
    if not np.isfinite(estimates).all():
        raise ValueError('Invalid board observation')
    # Align at the physical board centre, avoiding translation bias from averaging
    # rotations about the camera origin instead of the observed board.
    center = np.array([7*.035/2, 5*.035/2, 0., 1.])
    def fit(rows):
        rotation = Rotation.from_matrix(estimates[rows, :3, :3]).mean().as_matrix()
        xyz = (base[rows] @ center)[:, :3] - (fixed[rows] @ center)[:, :3] @ rotation.T
        return transform(rotation, xyz.mean(axis=0))

    trial = fit(slice(None, -1))
    delta = np.linalg.inv(base[-1]) @ trial @ fixed[-1]
    mm = 1000*np.linalg.norm(delta[:3, 3])
    deg = np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude())
    result = fit(slice(None))
    def errors(pose):
        diff = ((pose @ fixed @ center) - (base @ center))[:, :3]*1000
        return dict(median_z_mm=float(np.median(diff[:, 2])),
                    p95_xyz_mm=float(np.percentile(np.linalg.norm(diff, axis=1), 95)))
    stats = {'candidate': errors(result)}
    if previous is not None:
        stats['previous'] = errors(previous)
    return result, mm, deg, stats


def main(*, fixed_camera=False, result_dir=None, camera=None):
    camera = camera or ("loading_box" if fixed_camera else "wrist")
    optical_frame = f"{camera}_color_optical_frame"
    color_topic = f"/camera/{camera}/color/"
    run_name = f"{camera}_handeye"
    description = f"Calibrate the fixed {camera} camera with a flange-mounted ChArUco board." if fixed_camera else __doc__
    if fixed_camera and camera == 'loading_box':
        description = ("Fixed loading box camera. For a stationary ChArUco board visible to both cameras "
                       "use --auto --wrist-reference. Other modes require a flange-mounted board.")
    parser = argparse.ArgumentParser(description=description)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--auto', action='store_true',
                       help='Collect 24 valid samples from candidate poses around the current wrist pose after pressing A')
    parser.set_defaults(replay=None)
    if camera != "worktable":
        modes.add_argument('--replay', metavar='samples.jsonl',
                           help='Replay previously taught joint poses via MoveIt after pressing A')
    parser.set_defaults(worktable_reference=False, wrist_reference=False, resume=None)
    if fixed_camera and camera == 'loading_box':
        parser.add_argument('--resume', type=Path, metavar='RUN_DIR',
                            help='Continue a partial --auto --wrist-reference run in a new folder')
        parser.add_argument('--wrist-reference', action='store_true',
                            help='Use --auto with a stationary board seen by wrist and loading_box')
    if not fixed_camera:
        parser.add_argument('--worktable-reference', action='store_true',
                            help='Use paired wrist and fixed worktable images during --auto')
    args = parser.parse_args()
    resumed = []
    if args.resume and not args.wrist_reference:
        parser.error("--resume requires --auto --wrist-reference")
    wrist_reference = args.wrist_reference
    dual = args.worktable_reference or wrist_reference
    if dual:
        reference_boards = []
        second = 'loading_box' if wrist_reference else 'worktable'
        second_title = 'Loading box' if wrist_reference else 'Worktable'
        second_frame = f'{second}_color_optical_frame'
    if wrist_reference:
        if not args.auto:
            parser.error("--wrist-reference requires --auto")
        anchor_path = Path(__file__).resolve().parent/'result/result.json'
        anchor = json.loads(anchor_path.read_text())
        if args.resume:
            from loading_resume import load_partial, check_board, resume_targets
            try:
                resumed = load_partial(args.resume, anchor_path, anchor)
            except (KeyError, OSError, ValueError, TypeError) as error:
                parser.error(f'이어 촬영 불가 | {error}')
        flange_camera = camera_transform(anchor, 'fairino_flange', 'wrist_color_optical_frame')
        old = result_dir/'result.json'
        previous = camera_transform(json.loads(old.read_text()), 'base_link', second_frame) if old.exists() else None
        # Keep the primary stream tied to flange feedback, as in worktable mode.
        color_topic = '/camera/wrist/color/'
        optical_frame = anchor['child']
        run_name = 'loading_box_wrist_handeye'
    elif args.worktable_reference:
        if not args.auto:
            parser.error("--worktable-reference requires --auto")
        path = Path(__file__).resolve().parent.parent / "worktable/result/result.json"
        anchor = json.loads(path.read_text())
        base_camera = camera_transform(anchor, 'base_link', second_frame)
        run_name = 'wrist_worktable_handeye'

    targets = []
    if args.auto or args.replay:
        from handeye_motion import Replay, automatic_targets, load_targets
    if fixed_camera and args.replay:
        from profile_scene import ProfileAwareReplay
    if args.replay:
        targets = load_targets(args.replay)
    rclpy.init()
    node = rclpy.create_node(run_name + "_capture")
    feedback = FlangeFeedback(node.get_clock(), use_rpc=bool(args.auto or args.replay), retry_slow_sample=wrist_reference)
    replay = None
    if args.auto or args.replay:
        replay = ProfileAwareReplay(node, feedback) if fixed_camera and args.replay else Replay(node, feedback)
    pool = ThreadPoolExecutor(max_workers=1) if replay else None
    moving = None
    arrival_ns = None
    target_index = 0
    pending = deque()
    skipped = []
    pass_start_count = 0
    latest = {}
    if dual:
        wrist_images = deque(maxlen=24)
    for name, kind in [('image_raw', Image), ('camera_info', CameraInfo)]:
        if dual and name == 'image_raw':
            node.create_subscription(Image, color_topic + name, wrist_images.append, qos_profile_sensor_data)
            continue
        node.create_subscription(kind, color_topic + name,
                                 lambda msg, k=name: latest.update({k: msg}), qos_profile_sensor_data)
    if dual:
        ref_images = deque(maxlen=24)
        node.create_subscription(Image, f'/camera/{second}/color/image_raw',
                                 ref_images.append, qos_profile_sensor_data)
        node.create_subscription(CameraInfo, f'/camera/{second}/color/camera_info',
                                 lambda msg: latest.update(second_info=msg), qos_profile_sensor_data)
    worker = Thread(target=rclpy.spin, args=(node,), daemon=True)
    worker.start()
    board = cv2.aruco.CharucoBoard((7, 5), .035, .025,
                                   cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250))
    detector = cv2.aruco.CharucoDetector(board)
    if result_dir is None:
        result_dir = Path(__file__).resolve().parent / "result"
    result_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=run_name + "_", dir=result_dir))
    if wrist_reference:
        (folder/'wrist_reference.json').write_text(json.dumps(anchor, indent=2))
    samples = [(np.array(r['base_T_wrist']), np.array(r['color_T_board'])) for r in resumed]
    if resumed:
        reference_boards.extend(np.array(r['loading_box_T_board']) for r in resumed)
        (folder/'samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in resumed))
        print(f"기존 {len(samples)}/24개 로드 | 첫 정지 영상에서 보정판 위치 확인 예정")
    started = False
    title = "Wrist D435i / FR5 flange - SPACE capture / C solve / Q quit"
    status = "A: start taught route / Q: stop" if replay else "Hold robot still before capture"
    if args.auto:
        title = "FR5 auto hand-eye / A start / Q stop"
        status = "Center board, then press A: automatic 24-pose capture"
    if fixed_camera:
        title = f"{camera.replace('_', ' ').capitalize()} D435i / " + ("A start / Q stop" if replay else "SPACE capture / C solve / Q quit")
    if fixed_camera and args.auto:
        status = "Check clearance: J5 +/-6 deg, J6 +/-7 deg; A start / Q stop"
    if wrist_reference:
        title = "Wrist + Loading box / fixed board / A start / Q stop"
        print("고정 보정판 | 손목 기준 적재함 보정 | J5 ±6°, J6 ±7° | A 시작, Q 중단", flush=True)
    require_full_board = args.auto and (not fixed_camera or wrist_reference)
    board_ids = np.arange(len(board.getChessboardCorners()))
    print(folder, flush=True)
    next_notice = time.monotonic() + 3
    try:
        while rclpy.ok():
            if wrist_reference and arrival_ns is not None and time.monotonic() >= deadline:
                print(f"동기화 10초 초과 | {reason} | {len(samples)}/24개 보존 | 추가 이동 중단", flush=True)
                break
            msg, info = latest.get('image_raw'), latest.get('camera_info')
            if dual:
                pair = latest_image_pair(wrist_images, ref_images, node.get_clock().now().nanoseconds)
                if pair is not None:
                    msg, ref_msg = pair
                else:
                    msg = wrist_images[-1] if wrist_images else None
                    ref_msg = ref_images[-1] if ref_images else None
            if msg is None or info is None:
                if time.monotonic() >= next_notice:
                    missing = [name for name in ('image_raw', 'camera_info') if (msg if name == 'image_raw' else info) is None]
                    print(f"카메라 입력 대기 중: {color_topic} " + ", ".join(missing), flush=True)
                    if node.count_publishers(color_topic + 'image_raw') == 0:
                        primary = 'wrist' if wrist_reference else camera
                        serial = {"loading_box": "263622079687", "wrist": "332322073999"}.get(primary)
                        if serial is None:
                            print("물건 작업대 D435i의 RealSense 시리얼을 WORKTABLE_SERIAL에 지정하세요.", flush=True)
                            serial = "${WORKTABLE_SERIAL:?}"
                        print(f"ros2 launch realsense2_camera rs_launch.py camera_name:={primary} "
                              f"serial_no:=_{serial} enable_depth:=false "
                              "rgb_camera.color_profile:=640x480x30", flush=True)
                    next_notice = time.monotonic() + 30
                time.sleep(.05)
                continue
            if fixed_camera and (msg.header.frame_id != optical_frame
                                 or info.header.frame_id != msg.header.frame_id):
                raise ValueError(f"Expected {optical_frame} for both the image and camera info")
            frame, count, full_board, pose, rms = detect_board(msg, info, board, detector, board_ids)
            if dual:
                if msg.header.frame_id != optical_frame or info.header.frame_id != optical_frame:
                    raise ValueError("Unexpected wrist optical frame")
                ref_info = latest.get('second_info')
                ref_pose = None
                ref_count = 0
                ref_stamp = None
                if ref_info is None or ref_msg is None:
                    ref_frame = np.zeros_like(frame)
                    ref_label = f"{second_title}: waiting for camera"
                else:
                    ref_stamp = Time.from_msg(ref_msg.header.stamp).nanoseconds
                    if ref_msg.header.frame_id != second_frame or ref_info.header.frame_id != second_frame:
                        raise ValueError(f"Expected {second_frame} for both image and camera info")
                    ref_frame, ref_count, ref_full, ref_pose, ref_rms = detect_board(
                        ref_msg, ref_info, board, detector, board_ids)
                    ref_label = f"{second_title}: corners {ref_count}/24"
                    if pair is None:
                        ref_label += "  Waiting for synced pair"
                        ref_pose = None
                    if not ref_full:
                        ref_pose = None
                cv2.putText(ref_frame, ref_label, (8, 24), 0, .55, (0, 220, 255), 2)
            capture_ready = pose is not None and (not require_full_board or full_board)
            if dual:
                capture_ready = capture_ready and ref_pose is not None
            progress = f"{len(samples)}/24" if args.auto else str(len(samples))
            prefix = "Wrist: " if dual else ""
            cv2.putText(frame, f"{prefix}Corners {count}/24   Samples {progress}   {'READY' if capture_ready else 'Find board'}",
                        (8, 24), 0, .55, (0, 220, 255), 2)
            cv2.putText(frame, status, (8, frame.shape[0]-12), 0, .5, (0, 220, 255), 1)
            if dual:
                if ref_frame.shape[0] != frame.shape[0]:
                    scale = frame.shape[0] / ref_frame.shape[0]
                    ref_frame = cv2.resize(ref_frame, (round(ref_frame.shape[1] * scale), frame.shape[0]))
                frame = cv2.hconcat([frame, ref_frame])
            cv2.imshow(title, frame)
            key = cv2.waitKey(10) & 255
            if key == ord('q') or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            skip_pose = False
            if replay:
                if key == ord('a') and moving is None and arrival_ns is None and not started:
                    if (dual and not capture_ready) or pose is None or abs((node.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds) > 1e9:
                        status = "Fresh visible board required to start"
                        continue
                    if args.auto:
                        try:
                            center = replay.measured()
                            if resumed:
                                replay.sweep_center, targets = resume_targets(resumed, center, automatic_targets)
                            else:
                                targets = automatic_targets(center)
                            if fixed_camera and not resumed:
                                targets = center + .5 * (targets - center)
                                replay.sweep_center = center.copy()
                        except ValueError as error:
                            status = str(error)
                            print(status, flush=True)
                            continue
                    started = True
                    pending = deque(range(1, len(targets)))
                    moving = pool.submit(replay.visit, targets[0], first=True)
                if moving is not None:
                    status = f"MoveIt: pose {target_index+1}/{len(targets)} (Q: stop)"
                    if moving.done():
                        try:
                            moving.result()
                        except Exception as exc:
                            print(f"Replay stopped: {exc}", flush=True)
                            break
                        moving = None
                        arrival_ns = node.get_clock().now().nanoseconds
                        deadline = time.monotonic() + 10.
                        last_attempt = (0, 0)
                        reason = "새 동기 영상 대기"
                        next_retry_log = time.monotonic() + 2.
                    continue
                key = 0
                if arrival_ns is not None:
                    if not args.auto and node.get_clock().now().nanoseconds - arrival_ns > 5_000_000_000:
                        print(f"Replay stopped before capture: {status}", flush=True)
                        break
                    now_ns = node.get_clock().now().nanoseconds
                    image_ns = Time.from_msg(msg.header.stamp).nanoseconds
                    if args.auto and not wrist_reference and now_ns - arrival_ns > 2_000_000_000 and abs(now_ns - image_ns) > 1_000_000_000:
                        print("Camera stream stale; stopping automatic motion", flush=True)
                        break
                    settled_frame = image_ns > arrival_ns + 400_000_000
                    if dual and (pair is None or ref_info is None or not settled_frame
                                 or ref_stamp <= arrival_ns + 400_000_000
                                 or (wrist_reference and (image_ns <= last_attempt[0] or ref_stamp <= last_attempt[1]))):
                        if not wrist_reference and now_ns - arrival_ns > 2_000_000_000:
                            print("No fresh synchronized camera pair after settling; stopping", flush=True)
                            break
                        status = "Waiting for settled synchronized images"
                        if wrist_reference and time.monotonic() >= next_retry_log:
                            print(f"제자리 동기화 재시도 | {reason} | 새 영상 대기", flush=True)
                            next_retry_log = time.monotonic()+2.
                        continue
                    if resumed and target_index == 0 and not capture_ready:
                        reason = "이어 촬영 전 양쪽 24개 기준점 확인 대기"
                        status = "Resume: waiting for 24/24 in both cameras"
                        continue
                    if settled_frame and require_full_board and not full_board:
                        status = f"Skipping pose {target_index+1}: ChArUco corners {count}/{len(board_ids)}"
                        skip_pose = True
                    elif settled_frame and dual and (ref_pose is None or ref_stamp <= arrival_ns + 400_000_000):
                        status = f"Skipping pose {target_index+1}: missing settled {second} detection ({ref_count}/24)"
                        skip_pose = True
                    elif settled_frame and capture_ready:
                        key = 32
                    elif args.auto and image_ns - arrival_ns >= 1_500_000_000:
                        status = f"Skipping pose {target_index+1}: no valid board pose"
                        skip_pose = True
                    else:
                        status = "Waiting for fresh ChArUco detection"
            if key == 32 and capture_ready:
                stamp = Time.from_msg(msg.header.stamp)
                if abs((node.get_clock().now()-stamp).nanoseconds) > 1e9:
                    status = "Image stale"
                    continue
                if wrist_reference:
                    last_attempt = (stamp.nanoseconds, ref_stamp)
                try:
                    wrist, joints = feedback.at_rest(stamp.nanoseconds)
                except ValueError as exc:
                    status = str(exc)
                    if wrist_reference:
                        reason = status
                        if time.monotonic() >= next_retry_log:
                            print(f"제자리 동기화 재시도 | {reason}", flush=True)
                            next_retry_log = time.monotonic()+2.
                    else:
                        print(status, flush=True)
                    continue
                if wrist_reference and time.monotonic() >= deadline:
                    continue
                if replay and not np.allclose(joints, targets[target_index], atol=.01, rtol=0):
                    print("Replay stopped: physical pose differs from target", flush=True)
                    break
                if resumed and target_index == 0:
                    try:
                        check_board(reference_boards, ref_pose)
                        check_board([f @ flange_camera @ b for f, b in samples], wrist @ flange_camera @ pose)
                    except ValueError as error:
                        print(f"이어 촬영 중단 | {error}", flush=True)
                        break
                    print("양쪽 보정판 위치 확인 완료 | 이어 촬영", flush=True)
                duplicate = False
                for index, (prior, _) in enumerate(samples, 1):
                    mm = 1000 * np.linalg.norm(wrist[:3, 3] - prior[:3, 3])
                    deg = np.rad2deg(Rotation.from_matrix(prior[:3, :3].T @ wrist[:3, :3]).magnitude())
                    if mm < 5 and deg < (1.4 if fixed_camera and args.auto else np.rad2deg(.05)):
                        status = f"Duplicate #{index}: {mm:.1f} mm / {deg:.2f} deg"
                        print(status, flush=True)
                        duplicate = True
                        break
                if duplicate and not args.auto:
                    continue
                skip_pose = duplicate
                if not duplicate:
                    record = dict(joints_rad=joints.tolist(), parent='fairino_flange', pose_source=feedback.source, stamp_ns=stamp.nanoseconds, base_T_wrist=wrist.tolist(),
                                  color_T_board=pose.tolist(), rms_px=float(rms), corners=count)
                    if dual:
                        reference_boards.append(ref_pose if wrist_reference else base_camera @ ref_pose)
                        record.update({f'{second}_stamp_ns': ref_stamp, f'{second}_T_board': ref_pose.tolist(),
                                       f'{second}_rms_px': float(ref_rms), f'{second}_corners': ref_count})
                    with (folder/'samples.jsonl').open('a') as out:
                        print(json.dumps(record), file=out)
                    samples.append((wrist, pose))
                    status = f"Saved sample {len(samples)}"
                    print(status, flush=True)
            if replay and (skip_pose or key == 32):
                arrival_ns = None
                if skip_pose:
                    print(status, flush=True)
                    if not require_full_board or (full_board and (not dual or capture_ready)):
                        skipped.append(target_index)
                goal_count = 24 if args.auto else len(targets)
                if len(samples) == goal_count:
                    key = ord('c')
                else:
                    if not pending:
                        if not skipped or len(samples) == pass_start_count:
                            print(f"Collection incomplete: {len(samples)}/{goal_count}; no further valid viewpoints", flush=True)
                            break
                        pending.extend(skipped)
                        skipped.clear()
                        pass_start_count = len(samples)
                    target_index = pending.popleft()
                    moving = pool.submit(replay.visit, targets[target_index], local_path=args.auto)
            if key == ord('c'):
                if len(samples) < 12:
                    status = "Collect 12 or more poses"
                    continue
                try:
                    if wrist_reference:
                        result, mm, deg, stats = fixed_from_wrist(samples, reference_boards, flange_camera, previous)
                    elif dual:
                        trial = dual_estimate(samples[:-1], reference_boards[:-1])
                        wrist, board_pose = samples[-1]
                        delta = np.linalg.inv(reference_boards[-1]) @ wrist @ trial @ board_pose
                        mm = 1000 * np.linalg.norm(delta[:3, 3])
                        deg = np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude())
                        result = dual_estimate(samples, reference_boards)
                    else:
                        # For a fixed camera, inv(base_T_flange) @ base_T_camera @ camera_T_board
                        # is the constant flange_T_board. Reuse the moving-camera solve on inverse poses.
                        observations = [(np.linalg.inv(w), b) for w, b in samples] if fixed_camera else samples
                        trial = solve(observations[:-1])
                        reference = np.stack([w @ trial @ b for w,b in observations[:-1]])
                        w,b = observations[-1]
                        held = w @ trial @ b
                        mm = 1000*np.linalg.norm(held[:3,3]-reference[:,:3,3].mean(axis=0))
                        mean = Rotation.from_matrix(reference[:,:3,:3]).mean()
                        deg = (mean.inv()*Rotation.from_matrix(held[:3,:3])).magnitude()*180/np.pi
                        result = solve(observations)
                except (ValueError, cv2.error) as error:
                    status = str(error)
                    if replay:
                        print(f"Calibration failed: {error}", flush=True)
                        break
                    continue
                data = dict(parent='base_link' if fixed_camera else 'fairino_flange', child=second_frame if wrist_reference else msg.header.frame_id, units='m',
                            parent_T_child=result.tolist(), samples=len(samples),
                            last_pose_holdout_mm=float(mm), last_pose_holdout_deg=float(deg))
                if wrist_reference:
                    data.update(method="dual_camera_wrist_reference", reference_calibration=anchor,
                                board_center_error=stats)
                    for key, label in [('previous', '기존'), ('candidate', '신규')]:
                        if key in stats:
                            print(f"{label} 보정판 중심 | 적재함 - 손목 Z 중앙값 {stats[key]['median_z_mm']:+.2f} mm"
                                  f" | 3D 거리 95백분위 {stats[key]['p95_xyz_mm']:.2f} mm")
                elif dual:
                    data.update(method="dual_camera_worktable_reference", reference_calibration=anchor)
                payload = json.dumps(data, indent=2)
                (folder / 'result.json').write_text(payload)
                if wrist_reference:
                    print(f"적재함 보정 후보 저장 | {folder / 'result.json'} | 기존 보정 및 RViz 유지", flush=True)
                else:
                    latest_file = folder / 'latest.tmp'
                    latest_file.write_text(payload)
                    latest_file.replace(result_dir / 'result.json')
                status = f"Result saved; holdout {mm:.1f} mm / {deg:.2f} deg"
                print(status, flush=True)
                if args.auto:
                    break
    finally:
        if replay:
            replay.stop.set()
            pool.shutdown(wait=True)
        feedback.stop.set()
        feedback.worker.join()
        cv2.destroyAllWindows()
        rclpy.try_shutdown()
        worker.join()


if __name__ == '__main__':
    main()
