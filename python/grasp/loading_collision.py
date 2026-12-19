"""Zero-padding convex collision models in base millimetres."""
from functools import lru_cache
from itertools import product
from xml.etree import ElementTree

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

from packing import ROOT, outline


@lru_cache(maxsize=1)
def wrist_camera():
    """D435i URDF collision box relative to fairino_flange, via bottom screw."""
    path = ROOT.parents[1]/'src/frcobot_ros2/fairino5_v6_moveit2_config/config/fairino5_v6_robot.urdf.xacro'
    node = ElementTree.parse(path).find(".//{*}sensor_d435i[@name='wrist']")
    if node is None or node.get('parent') != 'fairino_flange':
        raise ValueError('손목 카메라 장착 좌표 확인 필요')
    origin = node.find('origin')
    xyz, rpy = (np.fromstring(origin.attrib[k], sep=' ') for k in ('xyz','rpy'))
    # realsense2_description/_d435.urdf.xacro, depth frame offset cancels in Y.
    corners = np.array(list(product((-1,1), repeat=3))) * [12.525,45.,12.5]
    return Rotation.from_euler('xyz', rpy).apply(corners+[14.9-.1-4.2,0.,12.5])+1000*xyz


class Solid:
    def __init__(self, row, plane):
        # A lying hex has a narrower roof and foot, with full width at mid-height.
        levels = [(0., False), (1., False)]
        if row['shape'].startswith('HEX') and row['pose']:
            levels = [(0., True), (.5, False), (1., True)]
        layers = []
        for t, contact in levels:
            xy = outline(row, contact).astype(float)
            z = xy @ plane[:2] + plane[2]*1000 + (1-t)*row['z'] + t*row['top']
            layers.append(np.column_stack((xy,z)))
        self._set_geometry(row['id'], np.vstack(layers))

    @classmethod
    def from_vertices(cls, number, vertices):
        obj = cls.__new__(cls)
        obj._set_geometry(number, vertices)
        return obj

    def _set_geometry(self, number, vertices):
        self.number = number
        self.xyz = vertices
        self.lo, self.hi = self.xyz.min(0), self.xyz.max(0)
        self.faces = ConvexHull(self.xyz).equations

    def intersects(self, vertices, *, gap_xy=0.):
        # Strict penetration. Coincident support faces are permitted.
        margin = np.array([gap_xy, gap_xy, 0.]) if gap_xy else 0.
        if np.any(vertices.max(0)+margin <= self.lo) or np.any(vertices.min(0)-margin >= self.hi):
            return False
        limit = gap_xy*np.linalg.norm(self.faces[:,:2],axis=1) if gap_xy else 0.
        if np.any((vertices @ self.faces[:,:3].T + self.faces[:,3]).min(0) >= limit):
            return False
        # The origin is inside the Minkowski difference iff the solids overlap.
        diff = (vertices[:,None,:]-self.xyz).reshape(-1,3)
        faces = ConvexHull(diff).equations
        # Horizontal support of a disk on each separating plane, no Z padding.
        limit = gap_xy*np.linalg.norm(faces[:,:2],axis=1) if gap_xy else 0.
        return (faces[:,3]-limit).max() < -1e-8


@lru_cache(maxsize=1)
def camera_faces():
    return ConvexHull(wrist_camera()).equations


def camera_tree(points):
    return cKDTree(points) if len(points) else None


class SolidIndex:
    """Use bounds of the complete tool, swept camera and payload at each sample."""
    def __init__(self, solids):
        self.items = tuple(solids)
        self.lo = np.array([obj.lo for obj in self.items])
        self.hi = np.array([obj.hi for obj in self.items])

    def __len__(self):
        return len(self.items)

    def nearby(self, *clouds, gap_xy=0.):
        lo = np.minimum.reduce([v.min(0) for v in clouds if v is not None])
        hi = np.maximum.reduce([v.max(0) for v in clouds if v is not None])
        if gap_xy:
            lo = lo - [gap_xy, gap_xy, 0.]
            hi = hi + [gap_xy, gap_xy, 0.]
        far = np.any((self.hi <= lo) | (self.lo >= hi), axis=1)
        return [self.items[i] for i in np.flatnonzero(~far)]


def check_pose(label, pose, solids, pieces, load=None, released=None, tree=None, previous=None, tool_gap=0.):
    rot, trans = pose[:3,:3], pose[:3,3]*1000
    camera = wrist_camera() @ rot.T + trans
    if tree is not None:
        center = camera.mean(0)
        ids = tree.query_ball_point(center, np.linalg.norm(camera[0]-center))
        if ids:
            local = (tree.data[ids]-trans) @ rot
            faces = camera_faces()
            if np.any(np.all(local @ faces[:,:3].T + faces[:,3] < 0, axis=1)):
                raise ValueError(f'{label} 손목 카메라와 관측 점군 간섭')
    if previous is not None:
        camera = np.vstack((camera, wrist_camera() @ previous[:3,:3].T + previous[:3,3]*1000))
    if solids:
        vertices, slices = pieces
        tool = vertices @ rot.T + trans
        if isinstance(solids, SolidIndex):
            solids = solids.nearby(camera, tool, load, gap_xy=tool_gap)
    for obj in solids or ():
        if obj.intersects(camera):
            raise ValueError(f'{label} 손목 카메라와 적재물 #{obj.number} 간섭')
    if released is not None and released.intersects(camera):
        raise ValueError(f'{label} 손목 카메라와 배치 물체 간섭')
    if not solids:
        return
    lo, hi = tool.min(0), tool.max(0)
    for obj in solids:
        if load is not None and obj.intersects(load):
            raise ValueError(f'{label} 이송 물체와 적재물 #{obj.number} 간섭')
        if not tool_gap and (np.any(hi <= obj.lo) or np.any(lo >= obj.hi)):
            continue
        if any(obj.intersects(tool[s], gap_xy=tool_gap) for s in slices):
            raise ValueError(f'{label} 그리퍼와 적재물 #{obj.number} 간섭')


def tool_model(parts):
    pieces = list(parts)
    ends = np.cumsum([0]+[len(p) for p in pieces])
    return np.vstack(pieces), [slice(a,b) for a,b in zip(ends,ends[1:])]


@lru_cache(maxsize=1)
def opening_models():
    from tilt_geometry import parts
    return tuple(tool_model(parts(q)) for q in np.linspace(0., .93, 95))


def check_opening(label, pose, solids, *, tool_gap=0.):
    if solids:
        for model in opening_models():
            check_pose(label, pose, solids, model, tool_gap=tool_gap)


def check_camera_path(above, drop, solids):
    """Reject a blocked straight descent before requesting an IK plan."""
    if not solids:
        return
    box = wrist_camera() @ drop[:3,:3].T + drop[:3,3]*1000
    swept = np.vstack((box, box + (above[:3,3]-drop[:3,3])*1000))
    for obj in solids:
        if obj.intersects(swept):
            raise ValueError(f'배치 하강 손목 카메라와 적재물 #{obj.number} 간섭')
