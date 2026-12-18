"""AG95 tilt screening for visualization only. STL coordinates are in mm."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

DESCRIPTION = Path(__file__).resolve().parents[2]/'src/frcobot_ros2/fairino_description'
MARGIN = 10.  # preview threshold, not a certified safety clearance


# Dimensions in mm from ag95.xacro and visual/finger_pad.stl.
PIVOT = 36.673
ARM = 55.
OPEN_ANGLE = np.deg2rad(44.691)
PAD_OFFSET = 91.673 - 63.5
PAD_LENGTH = 34.
MIN_OVERLAP = 16.
REFINED_END_TOLERANCE_MM = 3.5
SIN, COS = .5, np.sqrt(3)/2


def dense_ends(layer, axial, transverse, center, side, top):
    """Locate both end faces in the interior strip, clear of the shoulders."""
    x = layer @ axial
    y = layer @ transverse - center
    ends = []
    for sign in (-1, 1):
        mask = (abs(y) < .4*side) & (sign*(x-top.mean()) > .35*np.ptp(top))
        u, v = x[mask], y[mask]
        if len(u) < 20:
            return None
        # Find the densest 4 mm interval without choosing a histogram origin.
        ordered = np.sort(u)
        counts = np.searchsorted(ordered, ordered+4, side='right') - np.arange(len(u))
        start = ordered[np.argmax(counts)]
        inside = (u >= start) & (u <= start+4)
        if inside.sum() < max(20, .5*len(u)) or np.ptp(v[inside]) < .3*side:
            return None
        ends.append(np.median(u[inside]))
    return np.array(ends)


def section(points, plane, *, spec=None):
    """Estimate a flat-resting regular hex from three upper slices, in mm."""
    if spec and spec.get('shape','unknown') != 'unknown':
        if not spec['shape'].startswith('HEX') or not spec['pose']:
            return None
    if len(points) < 150 or not np.isfinite(points).all():
        return None
    h = points[:, 2] - points[:, :2] @ plane[:2] - 1000*plane[2]
    roof = np.percentile(h, 97)
    if roof <= 0:
        return None
    drop = 1 - h/roof
    slices = [points[(drop >= a) & (drop < b), :2]
              for a, b in ((-.06, .08), (.14, .26), (.32, .46))]
    if min(map(len, slices)) < 45:
        return None
    angles = np.deg2rad(np.arange(180))
    axes = np.array([np.cos(angles), np.sin(angles)])
    bounds = np.array([np.percentile(layer @ axes, [3, 97], axis=0) for layer in slices])
    widths = bounds[:, 1]-bounds[:, 0]
    costs = widths.sum(0)
    yaw = int(np.argmin(costs + np.roll(costs, 90)))
    height = np.median(h[abs(drop) < .06])
    side = height/np.sqrt(3)
    for across in (yaw, yaw+90):
        along = (across+90) % 180
        a, b, c = widths[:, across]/side
        left, right = (bounds[2, :, across]-bounds[0, :, across])/side
        if not (.70 < a < 1.32 and a < b < c and 1.55 < c < 2.25 and c-a > .52
                and left < -.18 and right > .18):
            continue
        length = np.median(widths[:, along])
        centers = np.median(bounds.mean(axis=1), axis=0)
        short_roof = np.ptp(widths[:, along]) >= .36*side
        if short_roof:
            # A partial roof can shorten the visible span. Require agreement
            # at BOTH ends of the two deeper slices before using their axis.
            top, mid, low = bounds[:, :, along]
            # Keep the 3 mm trigger for independent end-face measurements.
            if np.max(abs(mid-low)) > 3:
                # Sparse depth tails can move a percentile outside the face.
                # Require independent face evidence in BOTH slices.
                mid, low = (dense_ends(layer, axes[:, along], axes[:, across],
                                       centers[across], side, top) for layer in slices[1:])
                if mid is None or low is None:
                    continue
            ends = (mid+low)/2
            length = ends[1]-ends[0]
            if (np.max(abs(mid-low)) > REFINED_END_TOLERANCE_MM
                    or not .75*length <= widths[0, along] < length
                    or top[0] < ends[0] or top[1] > ends[1]
                    or abs(top.mean()-ends.mean()) > 3):
                continue
            centers[along] = ends.mean()
        x = points[:, :2] @ axes[:, across] - centers[across]
        y = points[:, :2] @ axes[:, along] - centers[along]
        middle = abs(y) < min(15, length*.32)
        # Require actual upper slope samples on both sides of the middle section.
        residual = abs(h-height+np.sqrt(3)*np.maximum(abs(x)-side/2, 0))
        slope = middle & (drop > .1) & (drop < .48) & (residual < 5)
        if short_roof:
            # Check both shoulders along the prism, away from the end faces.
            bands = np.linspace(-.32*length, .32*length, 4)
            support = (drop > .1) & (drop < .48) & (residual < 5)
            if any(np.sum(support & (sign*x > side/2) & (y >= lo) & (y < hi)) < 10
                   for sign in (-1, 1) for lo, hi in zip(bands, bands[1:])):
                continue
        if min(np.sum(slope & (x*sign > 0)) for sign in (-1, 1)) >= 15:
            xy = axes[:, across]*centers[across] + axes[:, along]*centers[along]
            return along, height, length, np.column_stack(((1 if across >= 90 else -1)*x[middle], h[middle])), xy
    return None


def pad_profile():
    path = DESCRIPTION/'meshes/dh_ag95/visual/finger_pad.stl'
    vertices = np.asarray(o3d.io.read_triangle_mesh(str(path)).vertices)
    if not len(vertices):
        raise ValueError('AG95 패드 STL 누락')
    # Positive coordinates point outwards and towards the fingertip.
    return cv2.convexHull((vertices[:, [0, 2]]-[63.5, 128.76]).astype('f')).reshape(-1, 2)


def evaluate(height, profile, shift=0.):
    """Lowest pad Z for a fixed flange during closure, tangent shift towards wrist."""
    radius = height/2
    if not 0 < radius < PIVOT-PAD_OFFSET+ARM*np.cos(OPEN_ANGLE):
        raise ValueError('개구 폭 범위 밖')
    closed = np.arccos((radius-PIVOT+PAD_OFFSET)/ARM)
    # Minimum of -sin(tilt)*x - cos(tilt)*z occurs at linkage angle 60 degrees.
    worst = np.clip(np.pi/3, OPEN_ANGLE, closed)
    half_gap = PIVOT-PAD_OFFSET+ARM*np.cos(worst)
    advance = ARM*(np.sin(worst)-np.sin(closed))
    gap = radius - SIN*half_gap + COS*(shift-advance) - np.max(profile @ [SIN, COS])
    half_face = height/(2*np.sqrt(3))
    overlap = max(0., min(half_face, shift+PAD_LENGTH/2)-max(-half_face, shift-PAD_LENGTH/2))
    return gap, overlap


def preview_shift(height, profile):
    return max(0., (MARGIN+1-evaluate(height, profile)[0])/COS)


@lru_cache(None)
def vertices(name):
    path = DESCRIPTION/'meshes/dh_ag95/visual'/f'{name}.stl'
    points = np.asarray(o3d.io.read_triangle_mesh(str(path)).vertices)
    if not len(points):
        raise ValueError(f'AG95 모델 누락 {name}')
    return points[ConvexHull(points).vertices]


def parts(q, *, source=vertices):
    """Mirror ag95.xacro joint frames and coupled fingers at opening angle q."""
    angle = np.deg2rad(44.691)+q
    yield source('base_link')
    yield source('gripper_body')
    for name in ('finger_pad', 'finger', 'outer_knuckle', 'inner_knuckle'):
        p = source(name)
        if name.startswith('finger'):
            p = p + 55*np.array([np.cos(angle)-1, 0, np.sin(angle)])
        else:
            inner = name == 'inner_knuckle'
            pivot = np.array([16, -25.4, 105.86] if inner else [36.673, -8.75, 98.336])
            p = Rotation.from_euler('y', inner*np.pi/2-angle).apply(p-pivot)+pivot
        yield p
        yield p*[-1, -1, 1]


def local_obstacles(pose, obstacles):
    local = (obstacles-pose[:3, 3]*1000) @ pose[:3, :3]
    return local[np.all(np.abs(local) < [183, 135, 302], axis=1)]


def clearance(pose, plane, obstacles, pieces, *, local=None):
    """Lowest vertex over the plane and nearest point to part-local bounding boxes."""
    rotation = pose[:3, :3]
    pos = pose[:3, 3]*1000
    normal = np.r_[-plane[:2], 1.]
    if local is None:
        local = local_obstacles(pose, obstacles)
    floor, gap = np.inf, 100.  # neighbor distances capped at 100 mm
    for p in pieces:
        floor = min(floor, (p @ (rotation.T @ normal)).min()+pos@normal-1000*plane[2])
        if len(local):
            delta = np.maximum(np.maximum(p.min(0)-local, local-p.max(0)), 0)
            gap = min(gap, np.linalg.norm(delta, axis=1).min())
    return floor/np.linalg.norm(normal), gap


def tilt_poses(data, plane, q, shift):
    """Both nominal approaches, before surrounding clearance checks."""
    yaw, height, _, _, xy = data
    z = np.r_[-plane[:2], 1.]
    z /= np.linalg.norm(z)
    a = np.deg2rad(yaw)
    cross = np.cross(z, [np.cos(a), np.sin(a), 0])
    cross /= np.linalg.norm(cross)
    center = np.r_[xy, xy@plane[:2]+plane[2]*1000] + z*height/2
    reach = 128.76+ARM*np.sin(OPEN_ANGLE+q)
    for sign in (-1, 1):
        jaw = COS*cross + sign*SIN*z
        up = COS*z - sign*SIN*cross
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((jaw, np.cross(-up, jaw), -up))
        pose[:3, 3] = (center+up*(shift+reach))/1000
        above = pose.copy()
        above[:3, 3] += .11*up
        yield sign, above, pose


def candidates(data, plane, others, profile):
    _, height, length, _, _ = data
    if length < 42:
        return []
    q = np.arccos((height/2-PIVOT+PAD_OFFSET)/ARM)-OPEN_ANGLE
    if not 0 < q <= .93:
        return []
    shift = preview_shift(height, profile)
    _, overlap = evaluate(height, profile, shift)
    if overlap < MIN_OVERLAP:
        print(f'±30° 경사 파지 제외 | 예상 접촉 길이 {overlap:.1f} mm, 최소 기준 {MIN_OVERLAP:.1f} mm')
        return []
    choices = []
    for sign, above, pose in tilt_poses(data, plane, q, shift):
        checks = []
        opened = list(parts(0))
        for t in np.linspace(0, 1, 56):
            checks.append(clearance(above+t*(pose-above), plane, others, opened))
        for angle in np.linspace(0, q, 51):
            checks.append(clearance(pose, plane, others, parts(angle)))
        floor, gap = np.min(checks, axis=0)
        # This is a sampled model check, not proof of physical contact or clearance.
        ok = min(floor, gap) >= MARGIN
        print(f'{sign*30:+d}° | 패드 이동 {shift:.1f} mm | 바닥 {floor:.1f} mm | '
              f'주변 {gap:.1f} mm | ' + ('경로 후보' if ok else '제외'))
        if ok:
            choices.append((gap, sign, above, pose, q, others))
    return sorted(choices, key=lambda c: c[0], reverse=True)


def open_pad_hits(points, goal, *, margin_mm=0.):
    """Screen the saved vertical pick against open pads in the flange frame (mm)."""
    local = (points-goal[:3, 3]*1000) @ goal[:3, :3]
    hits = np.zeros(len(points), dtype=bool)
    for pad in list(parts(0))[2:4]:
        low, high = pad.min(0)-margin_mm, pad.max(0)+margin_mm
        inside = np.all((local[:, :2] >= low[:2]) & (local[:, :2] <= high[:2]), axis=1)
        hits |= inside & (local[:, 2] <= high[2])
    return hits


def check_open_descent(points, goal):
    count = np.count_nonzero(open_pad_hits(points, goal))
    if count:
        raise ValueError(f'복원 파지점 하강 중 열린 패드와 대상 물체 간섭 {count}점')
