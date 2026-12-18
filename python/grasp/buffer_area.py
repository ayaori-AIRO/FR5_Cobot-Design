"""Read-only wrist inspection at the recorded buffer viewpoint."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from camera import Camera
from scanning import FlangeFeedback, wrist_transform

POSE = Path(__file__).resolve().parent / "config/buffer_pose.json"
CONFIG = POSE.with_name("buffer_workspace.json")


def viewpoint():
    ref = json.loads(POSE.read_text())
    return np.asarray(ref['base_T_flange']), np.asarray(ref['joints_rad'])


def check_pose(reference, measured):
    target, joints = reference
    actual, observed = measured
    mm = np.linalg.norm(target[:3, 3] - actual[:3, 3])*1000
    angle = np.degrees(Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).magnitude())
    if not (mm <= 3 and angle <= .4 and np.max(abs(joints-observed)) <= .01):
        raise ValueError(f"버퍼 촬영 자세 불일치 | 위치 {mm:.1f} mm, 회전 {angle:.2f}도")


class BufferCamera(Camera):
    def __init__(self, node):
        self.reference = viewpoint()
        super().__init__(node, "wrist", queue_size=30,
                         transform=self.reference[0] @ wrist_transform())
        self.feedback = FlangeFeedback(node.get_clock(), use_rpc=True, retry_slow_sample=True)
        self.after_ns = self.feedback.clock.now().nanoseconds + 300_000_000
        self.last_error = "손목 카메라 RGB 및 정렬 깊이 대기"

    def read(self):
        # Let feedback around the exposure accumulate without blocking the display.
        now = self.feedback.clock.now().nanoseconds
        while self.queue:
            rgb, depth, _ = self.queue[0]
            stamp = depth.header.stamp.sec*10**9 + depth.header.stamp.nanosec
            if stamp < max(self.after_ns, now-600_000_000):
                self.queue.popleft()
                continue
            if now-stamp < 160_000_000:
                return None
            self.after_ns = stamp+1
            try:
                measured = self.feedback.at_rest(stamp)
            except ValueError as error:
                self.last_error = str(error)
                self.queue.popleft()
                continue
            check_pose(self.reference, measured)
            return super().read()
        return None

    def close(self):
        self.feedback.stop.set()
        self.feedback.worker.join()
