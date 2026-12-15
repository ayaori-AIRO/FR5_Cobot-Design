"""Offline parallel-jaw candidates for scanned objects. Geometry in mm, base_link."""
import json

import cv2
import numpy as np
import open3d as o3d

OPEN = 95.
# Approximate finger envelope for preview, not a robot collision model.
THICK, SPAN = 12., 24.


# Required open-tip clearance before the linkage extends during closure.
MIN_FLOOR_GAP_MM = 25.


# Half-extents along/across closure and lowest Z relative to fully open tips.
# Rounded out from ag95.xacro visual + collision STL bounds over 0..0.93 rad.
# Each box extends upwards to cover descent, closure, lift and withdrawal.
SWEEP_MM = (
    (60, 12, -17),  # pads, including four-bar extension
    (82, 11, -8),   # fingers and outer knuckles
    (64, 27, 17),   # inner knuckles and body
    (47, 34, 169),  # mounting base
)
MIN_NEIGHBOR_MM = 10.  # planning margin, not a measured accuracy guarantee
OPEN_TIP_M = .18444


def sweep_clearance_mm(neighbors, tip, yaw_deg):
    """Horizontal clearance to observed points during vertical motion, in mm."""
    if not (np.isfinite(neighbors).all() and np.isfinite(tip).all() and np.isfinite(yaw_deg)):
        raise ValueError('그리퍼 주변 좌표 또는 닫힘축 오류')
    delta = neighbors - tip
    delta = delta[delta[:, 2] >= -17-MIN_NEIGHBOR_MM]
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    xy = np.abs(delta[:, :2] @ np.array([[c, -s], [s, c]]))
    # Retain the original 95 mm radial exclusion near the wrist and camera.
    high = xy[delta[:, 2] >= 100-MIN_NEIGHBOR_MM]
    if np.any(np.linalg.norm(high, axis=1) < 95):
        return 0.
    clearance = np.inf
    for half_x, half_y, bottom in SWEEP_MM:
        relevant = xy[delta[:, 2] >= bottom-MIN_NEIGHBOR_MM]
        gaps = np.maximum(relevant - [half_x, half_y], 0)
        clearance = min(clearance, np.linalg.norm(gaps, axis=1).min(initial=np.inf))
    return float(clearance)


def floor_gap_mm(tip_mm, yaw_deg, plane):
    """Minimum gap over the jaw envelope. Plane intercept is in metres."""
    x, y, z = tip_mm
    a, b, c = plane
    yaw = np.radians(yaw_deg)
    cs, sn = np.cos(yaw), np.sin(yaw)
    rise = abs(a*cs+b*sn)*(OPEN/2+THICK) + abs(b*cs-a*sn)*SPAN/2
    return float(z - (a*x+b*y+c*1000+rise))


def contact(local, sign, edge):
    # Estimate the normal from a measured patch spanning both height and width.
    patch = local[(np.abs(local[:, 0]-edge) < 5) & (np.abs(local[:, 1]) < SPAN/2)]
    if len(patch) < 15 or np.any(np.ptp(patch[:, 1:], axis=0) < [10, 8]):
        return None
    values, axes = np.linalg.eigh(np.cov(patch.T))
    normal = axes[:, 0]
    if abs(normal[0]) < .90 or values[0] > .36*values[1]:
        return None
    distance = np.linalg.norm(patch[:, 1:], axis=1)
    if distance.min() > 4:
        return None
    return patch[distance.argmin()], normal * sign * np.sign(normal[0]), np.sqrt(values[0])


def hex_axes(image, k, distortion, pose, center_mm):
    """Use the dark silhouette only for yaw. Contacts still require depth support."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 0, 60)
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        hull = cv2.convexHull(contour)
        vertices = cv2.approxPolyDP(hull, .02*cv2.arcLength(hull, True), True)
        if len(vertices) != 6 or cv2.contourArea(contour) < .9*cv2.contourArea(hull):
            continue
        uv = cv2.undistortPoints(vertices.astype('f'), k.reshape(3, 3), distortion).reshape(-1, 2)
        rays = np.column_stack((uv, np.ones(6))) @ pose[:3, :3].T
        if np.any(rays[:, 2] > -.8):
            continue
        origin = pose[:3, 3]*1000
        xyz = origin + rays*((center_mm[2]-origin[2])/rays[:, 2:3])
        xy = xyz[:, :2]
        if np.linalg.norm(xy.mean(0)-center_mm[:2]) > 8:
            continue
        edges = np.roll(xy, -1, axis=0)-xy
        lengths = np.linalg.norm(edges, axis=1)
        if lengths.min() < 15 or lengths.max() > 1.9*lengths.min():
            continue
        angles = np.degrees(np.arctan2(edges[:, 1], edges[:, 0])) + 90
        # The three opposing pairs of a regular hexagon repeat every 60 degrees.
        offset = np.median((angles-angles[0]+30) % 60-30) + angles[0]
        if np.max(abs((angles-offset+30) % 60-30)) > 10:
            continue
        if len(np.unique(np.rint((angles-offset)/60) % 6)) != 6:
            continue
        return sorted(int(round(offset+i*60)) % 180 for i in range(3))
    return None


def lying_hex_axes(points, plane):
    """Detect a flat-resting regular hex prism using only its upper half.

    None means no hex signature. An empty list vetoes ambiguous end grasps.
    Under the flat roof the transverse span grows from one to two side
    lengths, while the distance between the hexagonal ends stays constant.
    """
    h = points[:, 2] - points[:, :2] @ plane[:2] - 1000*plane[2]
    height = np.percentile(h, 97)
    if height < MIN_FLOOR_GAP_MM + 20:
        return None
    drop = (height-h)/height
    layers = [points[(drop >= a) & (drop < b), :2]
              for a, b in ((-.06, .08), (.14, .26), (.32, .46))]
    if min(map(len, layers)) < 45:
        return None
    angles = np.radians(np.arange(180))
    axes = np.array([np.cos(angles), np.sin(angles)])
    bounds = np.array([np.percentile(layer @ axes, [3, 97], axis=0) for layer in layers])
    spans = bounds[:, 1] - bounds[:, 0]
    # Fit a common rectangle orientation across slices, independent of length.
    costs = spans.sum(axis=0)
    angle = int(np.argmin(costs + np.roll(costs, 90)))
    side = height/np.sqrt(3)
    for transverse in (angle, angle+90):
        roof, middle, shoulder = spans[:, transverse]/side
        if not (.70 < roof < 1.32 and 1.55 < shoulder < 2.25 and shoulder-roof > .52):
            continue
        axis = (transverse+90) % 180
        left, right = (bounds[2, :, transverse]-bounds[0, :, transverse])/side
        if not (roof < middle < shoulder and left < -.18 and right > .18
                and np.ptp(spans[:, axis]) < .32*side):
            return []
        # Never fall back to a ridge if either end lacks measured contacts.
        return [(axis+i) % 180 for i in range(-2, 3)]
    return None


def candidate(points, others, plane, depth, axes=None):
    top = np.percentile(points[:, 2], 97)
    face = points[np.abs(points[:, 2]-top) < 5]
    if len(face) < 30:
        return None
    center = np.array(cv2.minAreaRect(face[:, :2].astype('f'))[0])
    top = np.median(face[:, 2])
    floor = center @ plane[:2] + plane[2]*1000
    tip = top-depth
    if depth < 20 or tip-floor < MIN_FLOOR_GAP_MM:
        return None
    band = points[(points[:, 2] > tip+2) & (points[:, 2] < top-5)]
    if len(band) < 50:
        return None
    origin = np.r_[center, (tip+top-3)/2]
    upper = points[points[:, 2] >= tip] - origin
    best = None
    for yaw in (range(0, 180, 3) if axes is None else axes):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        basis = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        local = (band-origin) @ basis
        lo, hi = np.percentile(local[:, 0], [1, 99])
        pair = [contact(local, -1, lo), contact(local, 1, hi)]
        if any(item is None for item in pair):
            continue
        (a, na, ea), (b, nb, eb) = pair
        width = b[0]-a[0]
        offset = (a[0]+b[0])/2
        if not 10 < width < OPEN-8 or abs(offset) > 6 or -na @ nb < .85:
            continue
        if np.max(np.abs(upper @ basis[:, 0]-offset)) > OPEN/2-3:
            continue
        target = origin + basis[:, 0]*offset
        clearance = min(30., sweep_clearance_mm(others, [*target[:2], tip], yaw))
        if clearance < MIN_NEIGHBOR_MM:
            continue
        floor_gap = floor_gap_mm([*target[:2], tip], yaw, plane)
        if floor_gap < MIN_FLOOR_GAP_MM:
            continue
        score = (40*(-na @ nb) + 20*(nb[0]-na[0])/2 + 15*(1-abs(offset)/6)
                 + 10*clearance/30 + 10*(1-width/OPEN) + 5*(1-(ea+eb)/10))
        if best is None or score > best['score']:
            best = dict(score=float(score), closing_yaw_deg=yaw, width_mm=float(width),
                        top_center_mm=[*center, top], tip_center_mm=[*target[:2], tip],
                        contacts_mm=([a, b] @ basis.T + origin).tolist(),
                        floor_gap_mm=float(floor_gap), neighbor_clearance_capped_mm=float(clearance))
    return best


def plan(folder, clouds, config):
    arrays = [np.asarray(cloud.points)*1000 for cloud in clouds]
    objects = []
    with np.load(folder/'top.npz') as top_view:
        top_args = tuple(top_view[key] for key in ('bgr', 'k', 'd', 'base_T_optical'))
    top_args[-1][:3, 3] += json.loads((folder/"reconstruction.json").read_text())["views"]["top"]["translation_m"]
    for i, points in enumerate(arrays):
        others = np.vstack([np.empty((0, 3)), *arrays[:i], *arrays[i+1:]])
        top = np.percentile(points[:, 2], 97)
        face = points[np.abs(points[:, 2]-top) < 5]
        axes = lying_hex_axes(points, np.asarray(config["plane"]))
        if axes is not None:
            if axes:
                print(f'물체 {i+1} | 누운 육각기둥 추정, 양 끝면 닫힘축 {axes[2]}° ±2°')
            else:
                print(f'물체 {i+1} | 육각 단면 추정, 끝면 방향 불확실로 보류')
        elif len(face) >= 30:
            center = cv2.minAreaRect(face[:, :2].astype('f'))[0]
            axes = hex_axes(*top_args, np.r_[center, top])
            if axes is not None:
                print(f'물체 {i+1} | 육각 윤곽 대향면 닫힘축 후보 {axes}°')
        for depth in (30, 25, 20):
            grasp = candidate(points, others, np.asarray(config["plane"]), depth, axes)
            if grasp:
                break
        objects.append(dict(id=i+1, grasp=grasp))
    objects.sort(key=lambda item: (item['grasp'] or {'score': -1})['score'], reverse=True)
    for item in objects:
        g = item['grasp']
        if g is None:
            print(f"물체 {item['id']} | 양쪽 접촉 또는 여유 공간 부족으로 보류")
        else:
            print(f"물체 {item['id']} | 점수 {g['score']:.1f} | 손끝 중심 mm {np.round(g['tip_center_mm'], 1)}"
                  f" | 닫힘축 {g['closing_yaw_deg']}° | 폭 {g['width_mm']:.1f} mm | 바닥 여유 {g['floor_gap_mm']:.1f} mm")
    data = dict(frame='base_link', preview_only=True, objects=objects)
    (folder/'grasp_points.json').write_text(json.dumps(data, indent=2, allow_nan=False))
    return objects


def object_id(number, anchor):
    # Open3D legacy viewer has no labels. Draw digits in the XY plane.
    segments = [[0, 1], [1, 3], [3, 5], [4, 5], [2, 4], [0, 2], [2, 3]]
    digits = ("012345", "12", "01643", "01623", "5612", "05623", "056432", "012", "0123456", "012356")
    for i, digit in enumerate(str(number)):
        coords = [[row*.009, col*.012+i*.018, 0] for row in range(3) for col in range(2)]
        lines = [segments[int(k)] for k in digits[int(digit)]]
        yield o3d.geometry.LineSet(o3d.utility.Vector3dVector(anchor+coords),
                                   o3d.utility.Vector2iVector(lines)).paint_uniform_color([1, 1, 1])


def markers(objects):
    mesh = o3d.geometry.TriangleMesh
    for item in objects:
        g = item['grasp']
        if not g:
            continue
        tip = np.array(g['tip_center_mm'])/1000
        top = np.array(g['top_center_mm'])/1000
        yield from object_id(item["id"], top+[.009, .012, .055])
        rot = mesh.get_rotation_matrix_from_xyz([0, 0, np.radians(g['closing_yaw_deg'])])
        for pos, color in [(top, [1, .75, 0]), (tip, [1, .1, .4])]:
            yield mesh.create_sphere(.004).translate(pos).paint_uniform_color(color)
        for sign, point in zip((-1, 1), g['contacts_mm']):
            pos = np.array(point)/1000
            yield mesh.create_sphere(.005).translate(pos).paint_uniform_color([.1, 1, .25])
            ctr = tip + sign*rot[:, 0]*(OPEN+THICK)/2000 + [0, 0, .022]
            box = o3d.geometry.OrientedBoundingBox(ctr, rot, np.array([THICK, SPAN, 44])/1000)
            box.color = [0, .9, 1]
            yield o3d.geometry.LineSet.create_from_oriented_bounding_box(box)
        arrow = mesh.create_arrow(.0018, .005, .035, .012)
        arrow.rotate(mesh.get_rotation_matrix_from_xyz([np.pi, 0, 0]), center=np.zeros(3))
        yield arrow.translate(top+[0, 0, .055]).paint_uniform_color([1, .75, 0])
