"""Read synchronized RealSense color and registered depth, in metres."""
from pathlib import Path
from collections import deque
import json

import cv2
import message_filters
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "calibration/worktable/result/result.json"
FRAME = "worktable_color_optical_frame"
LOADING_CALIBRATION = ROOT / "calibration/loading_box/result/result.json"


DEPTH_FRAMES = 15


def median_depth(frames):
    """Median of valid metre readings. Require a strict majority per pixel."""
    if len(frames) != DEPTH_FRAMES:
        raise ValueError('깊이 영상 수집 미완료')
    stack = np.stack(frames, axis=-1)
    stack[(stack <= 0) | ~np.isfinite(stack)] = np.inf
    stack.sort(axis=-1)
    count = np.isfinite(stack).sum(axis=-1)
    indices = np.stack((np.maximum(count-1, 0)//2, count//2), axis=-1)
    middle = np.take_along_axis(stack, indices, axis=-1).mean(axis=-1)
    middle[count <= DEPTH_FRAMES//2] = 0
    return middle


class Camera:
    def __init__(self, node, name="worktable", *, depth_only=False, queue_size=None, transform=None):
        if transform is None:
            loading = name == "loading_box"
            path = LOADING_CALIBRATION if loading else CALIBRATION
            expected = "loading_box_color_optical_frame" if loading else FRAME
            calibration = json.loads(path.read_text())
            if (calibration["parent"], calibration["child"], calibration["units"]) != ("base_link", expected, "m"):
                raise ValueError(f"{path} 보정 좌표계와 단위를 확인하세요.")
            transform = calibration["parent_T_child"]
        self.transform = np.asarray(transform)
        self.info = self.signature = None
        self.frame_id = name + "_color_optical_frame"
        self.depth_only = depth_only
        self.queue = deque(maxlen=queue_size or (5 if depth_only else 1))
        self.preview_rgb = None
        prefix = f"/camera/{name}/"
        node.create_subscription(CameraInfo, prefix+"color/camera_info", self.set_info, qos_profile_sensor_data)
        if depth_only:
            # Registered depth uses color intrinsics but does not need RGB pixels.
            node.create_subscription(Image, prefix+"aligned_depth_to_color/image_raw",
                                     lambda depth: self.receive(None, depth), qos_profile_sensor_data)
            return
        self.subs = [message_filters.Subscriber(node, Image, prefix+topic, qos_profile=qos_profile_sensor_data)
                     for topic in ("color/image_raw", "aligned_depth_to_color/image_raw")]
        self.sync = message_filters.ApproximateTimeSynchronizer(self.subs, 5, .04)
        self.sync.registerCallback(self.receive)

    def set_info(self, info):
        self.info = info

    def receive(self, rgb, depth):
        if self.info is not None:
            self.queue.append((rgb, depth, self.info))
            self.preview_rgb = rgb

    @staticmethod
    def color_image(rgb):
        if rgb.encoding not in ("rgb8", "bgr8"):
            raise ValueError("지원하지 않는 컬러 형식입니다.")
        frame = np.ndarray((rgb.height, rgb.width, 3), np.uint8, rgb.data, strides=(rgb.step, 3, 1))
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) if rgb.encoding == "rgb8" else frame

    def preview(self):
        # Display the latest synchronized color without consuming the capture queue.
        return self.color_image(self.preview_rgb)

    def read(self, *, latest=False, after_ns=None):
        if after_ns is not None:
            # Reject pre-arrival RGB as well as pre-arrival depth, before decoding.
            for _ in range(len(self.queue)):
                rgb, depth, info = self.queue.popleft()
                if all(m.header.stamp.sec*10**9 + m.header.stamp.nanosec >= after_ns
                       for m in (rgb, depth) if m is not None):
                    break
            else:
                return None
            return self._decode(rgb, depth, info)
        if not self.queue:
            return None
        rgb, depth, info = self.queue.pop() if latest else self.queue.popleft()
        return self._decode(rgb, depth, info)

    def _decode(self, rgb, depth, info):
        self.stamp_ns = depth.header.stamp.sec*10**9 + depth.header.stamp.nanosec
        shape = (depth.height, depth.width)
        messages = (depth, info) if self.depth_only else (rgb, depth, info)
        if any((m.height, m.width) != shape or m.header.frame_id != self.frame_id for m in messages):
            raise ValueError("컬러와 정렬 깊이의 크기 또는 좌표계가 다릅니다.")
        if info.distortion_model != "plumb_bob" or depth.encoding not in ("16UC1", "32FC1"):
            raise ValueError("카메라 보정 모델 또는 이미지 형식을 확인하세요.")
        signature = dict(shape=list(shape), k=list(info.k), d=list(info.d), transform=self.transform.tolist())
        if self.signature is None:
            self.signature = signature
            v, u = np.indices(shape)
            pixels = np.stack((u, v), axis=-1).astype(np.float32)
            uv = cv2.undistortPoints(pixels.reshape(-1, 1, 2), info.k.reshape(3, 3), np.array(info.d))
            rays = np.ones((*shape, 3), np.float32)
            rays[:, :, :2] = uv.reshape(*shape, 2)
            self.optical_rays = rays
            self.rays = rays @ self.transform[:3, :3].T
            self.origin = self.transform[:3, 3]
        elif signature != self.signature:
            raise ValueError("카메라 설정 변경 감지. 재실행 후 영역을 등록하세요.")
        frame = None if self.depth_only else self.color_image(rgb)
        dtype = np.dtype((">" if depth.is_bigendian else "<") + ("u2" if depth.encoding == "16UC1" else "f4"))
        z = np.ndarray(shape, dtype, depth.data, strides=(depth.step, dtype.itemsize)).astype(np.float32)
        if depth.encoding == "16UC1":
            z *= .001
        z[~np.isfinite(z) | (z < .08) | (z > 3)] = 0
        return frame, z


class WorktableScanCamera(Camera):
    """Independent color and registered depth streams for the stationary table."""
    def __init__(self, node):
        super().__init__(node, depth_only=True, queue_size=DEPTH_FRAMES)
        self.rgb_queue = deque(maxlen=DEPTH_FRAMES)
        node.create_subscription(Image, '/camera/worktable/color/image_raw',
                                 self.receive_color, qos_profile_sensor_data)
        self.latest_color = None

    def receive_color(self, msg):
        self.latest_color = msg
        self.rgb_queue.append(msg)

    def preview(self):
        return self.color_image(self.latest_color)

    def read_color(self):
        if not self.rgb_queue:
            return None
        msg = self.rgb_queue.popleft()
        if msg.header.frame_id != self.frame_id or (msg.height, msg.width) != tuple(self.signature['shape']):
            raise ValueError('작업대 RGB와 정렬 깊이의 크기 또는 좌표계가 다릅니다.')
        return msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec, self.color_image(msg)
