"""Offline AG95 visual-mesh diagnostics. No ROS, trajectory planning or commands."""
from copy import deepcopy
from functools import lru_cache
import json

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from grasp_planning import OPEN_TIP_M
from tilt_geometry import (DESCRIPTION, ARM, PIVOT, PAD_OFFSET, OPEN_ANGLE,
                           pad_profile, parts, preview_shift, section, tilt_poses)

NAMES = ('base_link', 'gripper_body', 'finger_pad', 'finger', 'outer_knuckle', 'inner_knuckle')
LINKS = NAMES[:2] + tuple(n for n in NAMES[2:] for _ in range(2))
LABELS = ('장착부', '몸체', '패드', '손가락', '외측 링크', '내측 링크')
COLORS = ([.75, .81, .88], [.28, .36, .47], [.1, .86, .88],
          [.48, .59, .72], [.42, .51, .64], [.62, .71, .8])
RED, AMBER = [1., .03, .06], [1., .55, .04]


@lru_cache(None)
def model(name):
    path = DESCRIPTION/'meshes/dh_ag95/visual'/f'{name}.stl'
    mesh = o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_triangles():
        raise ValueError(f'AG95 STL 누락: {name}')
    mesh.remove_duplicated_vertices()
    mesh.compute_vertex_normals()
    scene = None
    # Ray parity is unreliable for open or self-intersecting meshes.
    if mesh.is_watertight():
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return mesh, scene


def frames(above, goal, angle):
    # Mirror candidates(): 2 mm approach steps and 50 closure steps.
    for t in np.linspace(0, 1, 56):
        yield above+t*(goal-above), 0.
    for q in np.linspace(0, angle, 51)[1:]:
        yield goal, q


def local_frames(q):
    # Transform a unit frame using the same linkage as the planner (mm).
    basis = np.vstack((np.zeros(3), np.eye(3)))
    for frame in parts(q, source=lambda _: basis):
        yield frame[0], frame[1:]-frame[0]


def overlaps(points, pose, q):
    """Return per-point masks and link names, excluding the intended payload."""
    local = (points-pose[:3, 3]*1000) @ pose[:3, :3]
    box = np.zeros(len(points), bool)
    inside = np.zeros(len(points), bool)
    labels = set()
    for name, piece, (offset, axes) in zip(LINKS, parts(q), local_frames(q)):
        hit = np.all((local >= piece.min(0)) & (local <= piece.max(0)), axis=1)
        if not hit.any():
            continue
        box |= hit
        labels.add(LABELS[NAMES.index(name)])
        _, scene = model(name)
        if scene is not None:
            xyz = ((local[hit]-offset) @ axes.T).astype('f')
            inside[hit] |= scene.compute_signed_distance(xyz, nthreads=1, nsamples=5).numpy() < 0
    return inside, box & ~inside, sorted(labels)


def gripper(pose, q):
    for name, (offset, axes) in zip(LINKS, local_frames(q)):
        mesh = deepcopy(model(name)[0])
        transform = np.eye(4)
        transform[:3, :3] = axes.T
        transform[:3, 3] = offset
        mesh.transform(transform)
        mesh.scale(.001, center=np.zeros(3))
        mesh.transform(pose)
        yield mesh.paint_uniform_color(COLORS[NAMES.index(name)])


def poses(points, plane, grasp, highest, spec=None):
    data = section(points, plane, spec=spec)
    if data is not None:
        radius = data[1]/2
        ratio = (radius-PIVOT+PAD_OFFSET)/ARM
        if -1 <= ratio <= 1:
            q = np.arccos(ratio)-OPEN_ANGLE
            if 0 < q <= .93:
                shift = preview_shift(data[1], pad_profile())
                for sign, above, goal in tilt_poses(data, plane, q, shift):
                    yield f'{30*sign:+d}°', above, goal, q
    if grasp:
        goal = np.eye(4)
        goal[:3, :3] = Rotation.from_euler('xyz', [180, 0, grasp['closing_yaw_deg']], degrees=True).as_matrix()
        goal[:3, 3] = np.array(grasp['tip_center_mm'])/1000 + [0, 0, OPEN_TIP_M]
        above = goal.copy()
        above[2, 3] = max(goal[2, 3]+.09, highest+.26)
        yield '수직', above, goal, .93*(1-grasp['width_mm']/95)


def cloud(points, color):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points/1000))
    return pc.paint_uniform_color(color)


class Inspector:
    def __init__(self, folder, shapes, number=None):
        plane = np.array(json.loads((folder/'workspace.json').read_text())['plane'])
        rows = json.loads((folder/'grasp_points.json').read_text())['objects']
        self.points = {i: xyz*1000 for i, xyz in enumerate(shapes, 1)}
        if (folder/'reconstruction.json').exists():
            from reconstruction import saved_obstacles
            extra = saved_obstacles(folder)
            if len(extra):
                self.points[0] = extra*1000  # ID 0 denotes unassigned obstacles.
        highest = max(x[:, 2].max() for x in shapes)
        self.options = {}
        for row in sorted(rows, key=lambda r: r['id']):
            i = row['id']
            choices = list(poses(self.points[i], plane, row['grasp'], highest, row.get('spec')))
            if choices:
                self.options[i] = choices
        if number is None:
            number = next((i for i, opts in self.options.items() if opts[0][0] != '수직'),
                          next(iter(self.options), None))
        if number not in self.options:
            raise ValueError('해당 물체에 표시할 파지 자세가 없습니다.')
        self.hidden = False
        self.select(number, 0)

    def select(self, number, direction):
        self.number, self.direction = number, direction
        self.title, above, goal, q = self.options[number][direction]
        self.steps = list(frames(above, goal, q))
        self.others = np.vstack([np.empty((0, 3)), *(v for i, v in self.points.items() if i != number)])
        self.ids = np.concatenate([np.empty(0, int), *(np.full(len(v), i) for i, v in self.points.items() if i != number)])
        self.hits = [overlaps(self.others, pose, angle) for pose, angle in self.steps]
        self.peak = max(range(len(self.steps)), key=lambda j: (self.hits[j][0].sum(), self.hits[j][1].sum(), j))
        self.index = self.peak

    def change(self, key):
        if key == 'N':
            ids = list(self.options)
            self.select(ids[(ids.index(self.number)+1) % len(ids)], 0)
        elif key == 'T':
            self.select(self.number, (self.direction+1) % len(self.options[self.number]))
        elif key == 'X':
            self.hidden = not self.hidden
        elif key == 'G':
            self.index = self.peak
        elif key in ('[', ']'):
            self.index = int(np.clip(self.index + (1 if key == ']' else -1), 0, len(self.steps)-1))

    def render(self):
        pose, q = self.steps[self.index]
        red, amber, labels = self.hits[self.index]
        ids = np.unique(self.ids[red | amber]).tolist()
        remaining = np.linalg.norm(pose[:3, 3]-self.steps[-1][0][:3, 3])*1000
        stage = f'접근 잔여 {remaining:.1f} mm' if self.index <= 55 else f'닫기 {(self.index-55)*2}%'
        print(f'간섭 진단 전용 | 물체 {self.number} {self.title} | {stage} | 이웃 {ids} | '
              f'빨강 STL 내부 {red.sum()}점 · 주황 박스만/미확정 {amber.sum()}점 | {", ".join(labels)}',
              flush=True)
        yield cloud(self.points[self.number], [.33, .79, .99])
        if len(self.others):
            yield cloud(self.others, [.55, .6, .66])
        if not self.hidden:
            yield from gripper(pose, q)
        # Enlarge the marked samples so they remain visible among the cloud.
        for mask, color in ((amber, AMBER), (red, RED)):
            if mask.any():
                dots = o3d.geometry.TriangleMesh()
                for xyz in self.others[mask]/1000:
                    dots += o3d.geometry.TriangleMesh.create_sphere(.0016, resolution=3).translate(xyz)
                yield dots.paint_uniform_color(color)
