"""Clearance for the fully open AG95 along optional label-view routes."""
import numpy as np

from tilt_geometry import parts


class LabelScene:
    # Original overhead budget: 260 mm reach and margin + 5 mm, minus
    # 220 mm nominal tool reach. Retain the independent base Z floor too.
    margin = 45.
    minimum_z = 105.

    def __init__(self, points, objects, plane):
        if not objects:
            raise ValueError('라벨 경로 검사에 필요한 작업대 물체 없음')
        self.normal = np.r_[-np.asarray(plane[:2]), 1.]
        self.intercept = plane[2]*1000
        clouds = [points[obj.pixels]*1000 for obj in objects]
        low = np.array([c.min(axis=0) for c in clouds])
        high = np.array([c.max(axis=0) for c in clouds])
        if not all(np.isfinite(a).all() for a in (low, high, plane)):
            raise ValueError('라벨 검사 기준 좌표 오류')
        # Include the unobserved underside down to the lowest table corner.
        bottom = np.minimum(low[:, :2]*plane[:2], high[:, :2]*plane[:2]).sum(1)
        low[:, 2] = np.minimum(low[:, 2], bottom+self.intercept)
        self.centers = (low+high)/2
        self.radii = (high-low)/2
        pieces = list(parts(0))
        lo = np.array([p.min(0) for p in pieces])
        hi = np.array([p.max(0) for p in pieces])
        self.tool_centers = (lo+hi)/2
        self.tool_radii = (hi-lo)/2
        self.vertices = np.vstack(pieces)

    def distances(self, pose):
        rot, pos = pose[:3, :3], pose[:3, 3]*1000
        bottom = pos[2] + np.min(self.vertices @ rot[2])
        floor = (pos @ self.normal - self.intercept +
                 np.min(self.vertices @ (rot.T @ self.normal))) / np.linalg.norm(self.normal)
        # Separating axes of each rotating link box and each world object box.
        # The largest projected gap is a lower bound on Euclidean clearance.
        cross = np.cross(np.eye(3)[:, None], rot.T).reshape(-1, 3)
        axes = np.vstack((np.eye(3), rot.T, cross))
        axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-9)
        delta = (self.tool_centers @ rot.T + pos)[:, None, :] - self.centers
        gaps = (abs(delta @ axes.T) - (self.tool_radii @ abs(rot.T @ axes.T))[:, None, :]
                - self.radii @ abs(axes.T))
        return bottom, floor, gaps.max(axis=2).min()

    def check(self, joints, stop=None):
        from tilt_rviz import flange
        minima = np.full(3, np.inf)
        for i, end in enumerate(joints):
            start = joints[i-1] if i else end
            steps = max(1, int(np.ceil(np.max(abs(end-start))/.003)))
            for row in np.linspace(start, end, steps+1)[1:]:
                if stop is not None and stop.is_set():
                    raise ValueError('중단 요청')
                values = self.distances(flange(row))
                z, floor, gap = values
                if not np.isfinite(values).all() or z < self.minimum_z or min(floor, gap) < self.margin:
                    raise ValueError(f'라벨 경로 여유 부족 | 최저점 Z {z:.1f} mm, '
                                     f'바닥 {floor:.1f} mm, 물체 {gap:.1f} mm')
                minima = np.minimum(minima, values)
        return minima
