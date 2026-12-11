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
    def __init__(self, clock, *, use_rpc=False):
        self.clock = clock
        self.frames = deque(maxlen=1024)
        self.lock = Lock()
        self.stop = Event()
        self.error = "Waiting for FR5 feedback"
        self.source = "FR5 read-only XML-RPC" if use_rpc else "FR5 state port 20004"
        self.worker = Thread(target=self.receive_rpc if use_rpc else self.receive, daemon=True)
        self.worker.start()

    def receive_rpc(self):
        # ros2_control already consumes port 20004 during automatic movement.
        methods = ('GetActualToolFlangePose', 'GetActualJointSpeedsDegree', 'GetActualJointPosDegree')
        while not self.stop.is_set():
            try:
                with xmlrpc.client.ServerProxy("http://192.168.58.2:20003/RPC2",
                                               transport=FeedbackTransport()) as controller:
                    while not self.stop.is_set():
                        start = self.clock.now().nanoseconds
                        values = []
                        for name in methods:
                            reply = getattr(controller, name)(1)
                            if not isinstance(reply, (list, tuple)) or len(reply) != 7 or reply[0] != 0:
                                raise ValueError(f"{name} failed: {reply}")
                            vector = np.asarray(reply[1:], dtype=float)
                            if not np.isfinite(vector).all():
                                raise ValueError(f"Invalid {name} feedback")
                            values.append(vector)
                        end = self.clock.now().nanoseconds
                        if not 0 <= end - start <= 40_000_000:
                            raise ValueError("FR5 feedback queries exceeded the sampling window")
                        with self.lock:
                            self.frames.append(((start + end) // 2, *values))
                        self.stop.wait(.02)
            except (OSError, ValueError, xmlrpc.client.Error) as exc:
                with self.lock:
                    self.frames.clear()
                    self.error = str(exc)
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


def main(*, fixed_camera=False, result_dir=None):
    camera = "loading_box" if fixed_camera else "wrist"
    color_topic = f"/camera/{camera}/color/"
    run_name = "loading_box_handeye" if fixed_camera else "wrist_handeye"
    description = "Calibrate a fixed loading-box camera with a flange-mounted ChArUco board." if fixed_camera else __doc__
    parser = argparse.ArgumentParser(description=description)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--auto', action='store_true',
                       help='Collect 24 valid samples from candidate poses around the current wrist pose after pressing A')
    modes.add_argument('--replay', metavar='samples.jsonl',
                        help='Replay previously taught joint poses via MoveIt after pressing A')
    args = parser.parse_args()
    targets = []
    if args.auto or args.replay:
        from handeye_motion import Replay, automatic_targets, load_targets
    if fixed_camera and args.replay:
        from profile_scene import ProfileAwareReplay
    if args.replay:
        targets = load_targets(args.replay)
    rclpy.init()
    node = rclpy.create_node(run_name + "_capture")
    feedback = FlangeFeedback(node.get_clock(), use_rpc=bool(args.auto or args.replay))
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
    for name, kind in [('image_raw', Image), ('camera_info', CameraInfo)]:
        node.create_subscription(kind, color_topic + name,
                                 lambda msg, k=name: latest.update({k: msg}), qos_profile_sensor_data)
    worker = Thread(target=rclpy.spin, args=(node,), daemon=True)
    worker.start()
    board = cv2.aruco.CharucoBoard((7, 5), .035, .025,
                                   cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250))
    detector = cv2.aruco.CharucoDetector(board)
    if result_dir is None:
        result_dir = Path(__file__).resolve().parent / "result"
    result_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=run_name + "_", dir=result_dir))
    samples = []
    title = "Wrist D435i / FR5 flange - SPACE capture / C solve / Q quit"
    status = "A: start taught route / Q: stop" if replay else "Hold robot still before capture"
    if args.auto:
        title = "FR5 auto hand-eye / A start / Q stop"
        status = "Center board, then press A: automatic 24-pose capture"
    if fixed_camera:
        title = "Loading box D435i / " + ("A start / Q stop" if replay else "SPACE capture / C solve / Q quit")
    if fixed_camera and args.auto:
        status = "Check clearance: J5 +/-6 deg, J6 +/-7 deg; A start / Q stop"
    print(folder, flush=True)
    next_notice = time.monotonic() + 3
    try:
        while rclpy.ok():
            msg, info = latest.get('image_raw'), latest.get('camera_info')
            if msg is None or info is None:
                if time.monotonic() >= next_notice:
                    missing = [name for name in ('image_raw', 'camera_info') if name not in latest]
                    print(f"카메라 입력 대기 중: {color_topic} " + ", ".join(missing), flush=True)
                    if node.count_publishers(color_topic + 'image_raw') == 0:
                        serial = "263622079687" if fixed_camera else "332322073999"
                        print(f"ros2 launch realsense2_camera rs_launch.py camera_name:={camera} "
                              f"serial_no:=_{serial} enable_depth:=false "
                              "rgb_camera.color_profile:=640x480x30", flush=True)
                    next_notice = time.monotonic() + 30
                time.sleep(.05)
                continue
            if fixed_camera and (msg.header.frame_id != "loading_box_color_optical_frame"
                                 or info.header.frame_id != msg.header.frame_id):
                raise ValueError("Expected loading_box_color_optical_frame for both the image and camera info")
            if msg.encoding != 'rgb8' or info.distortion_model != 'plumb_bob':
                raise RuntimeError(f"Unsupported camera model: {msg.encoding}, {info.distortion_model}")
            raw = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
            frame = cv2.cvtColor(raw[:, :msg.width*3].reshape(msg.height, msg.width, 3), cv2.COLOR_RGB2BGR)
            corners, ids, _, _ = detector.detectBoard(frame)
            count = 0 if ids is None else len(ids)
            pose = None
            enough_corners = count >= 6
            if enough_corners and not board.checkCharucoCornersCollinear(ids):
                obj, img = board.matchImagePoints(corners, ids)
                k, d = np.reshape(info.k, (3, 3)), np.asarray(info.d)
                ok, rv, tv = cv2.solvePnP(obj, img, k, d)
                projected = cv2.projectPoints(obj, rv, tv, k, d)[0]
                rms = np.sqrt(np.mean(np.sum((projected-img)**2, axis=-1)))
                if ok and tv[2, 0] > 0 and rms < 1.5:
                    pose = transform(cv2.Rodrigues(rv)[0], tv)
                cv2.aruco.drawDetectedCornersCharuco(frame, corners, ids)
            progress = f"{len(samples)}/24" if args.auto else str(len(samples))
            cv2.putText(frame, f"Corners {count}/24   Samples {progress}   {'READY' if pose is not None else 'Find board'}",
                        (8, 24), 0, .55, (0, 220, 255), 2)
            cv2.putText(frame, status, (8, frame.shape[0]-12), 0, .5, (0, 220, 255), 1)
            cv2.imshow(title, frame)
            key = cv2.waitKey(10) & 255
            if key == ord('q') or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            skip_pose = False
            if replay:
                if key == ord('a') and moving is None and arrival_ns is None and not samples:
                    if pose is None or abs((node.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds) > 1e9:
                        status = "Fresh visible board required to start"
                        continue
                    if args.auto:
                        try:
                            center = replay.measured()
                            targets = automatic_targets(center)
                            if fixed_camera:
                                targets = center + .5 * (targets - center)
                                replay.sweep_center = center.copy()
                        except ValueError as error:
                            status = str(error)
                            print(status, flush=True)
                            continue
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
                    continue
                key = 0
                if arrival_ns is not None:
                    if not args.auto and node.get_clock().now().nanoseconds - arrival_ns > 5_000_000_000:
                        print(f"Replay stopped before capture: {status}", flush=True)
                        break
                    now_ns = node.get_clock().now().nanoseconds
                    image_ns = Time.from_msg(msg.header.stamp).nanoseconds
                    if args.auto and now_ns - arrival_ns > 2_000_000_000 and abs(now_ns - image_ns) > 1_000_000_000:
                        print("Camera stream stale; stopping automatic motion", flush=True)
                        break
                    if image_ns > arrival_ns + 400_000_000 and pose is not None:
                        key = 32
                    elif args.auto and image_ns - arrival_ns >= 1_500_000_000:
                        status = f"Skipping pose {target_index+1}: no valid board pose"
                        skip_pose = True
                    else:
                        status = "Waiting for fresh ChArUco detection"
            if key == 32 and pose is not None:
                stamp = Time.from_msg(msg.header.stamp)
                if abs((node.get_clock().now()-stamp).nanoseconds) > 1e9:
                    status = "Image stale"
                    continue
                try:
                    wrist, joints = feedback.at_rest(stamp.nanoseconds)
                except ValueError as exc:
                    status = str(exc)
                    print(status, flush=True)
                    continue
                if replay and not np.allclose(joints, targets[target_index], atol=.01, rtol=0):
                    print("Replay stopped: physical pose differs from target", flush=True)
                    break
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
                    with (folder/'samples.jsonl').open('a') as out:
                        print(json.dumps(record), file=out)
                    samples.append((wrist, pose))
                    status = f"Saved sample {len(samples)}"
                    print(status, flush=True)
            if replay and (skip_pose or key == 32):
                arrival_ns = None
                if skip_pose:
                    print(status, flush=True)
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
                data = dict(parent='base_link' if fixed_camera else 'fairino_flange', child=msg.header.frame_id, units='m',
                            parent_T_child=result.tolist(), samples=len(samples),
                            last_pose_holdout_mm=float(mm), last_pose_holdout_deg=float(deg))
                payload = json.dumps(data, indent=2)
                (folder / 'result.json').write_text(payload)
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
