"""Offline parallel-jaw candidates for scanned objects. Geometry in mm, base_link."""
import json
from functools import lru_cache

from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import cv2
import numpy as np
import open3d as o3d

from tilt_geometry import MARGIN, candidates, pad_profile, parts, preview_shift, section

OPEN = 95.
GRASP_DEPTHS_MM = (30, 25, 20)
# Below 20 mm the contact band loses 7 mm to the top and tip margins.
# Keep at least 11 mm of band for an 8 mm measured patch on each side.
SHALLOW_DEPTHS_MM = (19, 18)
# Below 44.4 mm even an 18 mm descent leaves less than about 10 mm
# after full extension. Try smaller descents only for these low objects.
LOW_HEIGHT_MM = 44.4
# At 80 mm opening the AG95 pads have advanced 6.4 mm from fully open.
# Use only 6 mm, and only if all measured points fit within +/-40 mm.
LOW_HALF_WIDTH_MM = 40.
LOW_EXTENSION_MM = 6.
LOW_DEPTHS_MM = tuple(range(17, 9, -1))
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


@lru_cache(maxsize=1)
def closure_vertices():
    # Match tilt_rviz.check_closure. The minimum distance to a plane
    # always occurs at a hull vertex, so reuse this envelope across yaws.
    xyz = np.vstack([part for q in np.linspace(0., .93, 95) for part in parts(q)])
    return xyz[ConvexHull(xyz).vertices]


def closure_floor_mm(tip, yaw, plane):
    rotation = Rotation.from_euler('xyz', [np.pi, 0, np.radians(yaw)]).as_matrix()
    normal = np.r_[-plane[:2], 1.]
    flange = np.asarray(tip) + [0, 0, OPEN_TIP_M*1000]
    lowest = (closure_vertices() @ (rotation.T @ normal)).min()
    return float((lowest + flange @ normal - 1000*plane[2])/np.linalg.norm(normal))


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


def inferred_box_contact(local, pair, width):
    """Infer only a sparse opposite wall. Never add points to the scene."""
    if sum(c is None for c in pair) != 1:
        return None
    missing = pair.index(None)
    sign = (-1, 1)[missing]
    point, normal, noise = pair[1-missing]
    if abs(normal[0]) < .95 or noise > 3:
        return None
    # A populated but inconsistent patch is not an occlusion.
    strip = local[np.abs(local[:,1]) < SPAN/2]
    if np.count_nonzero(sign*strip[:,0] > width/2-7) >= 15:
        return None
    wall = strip[-sign*strip[:,0] > width/2-7]
    if len(wall) < 15:
        return None
    observed = np.median(wall[:,0])
    if abs(observed+sign*width/2) > 4 or abs(point[0]-observed) > 5:
        return None
    x = observed+sign*width
    # Project the observed contact onto the median wall to avoid a single
    # noisy return biasing the centre. Keep inferred points out of the cloud.
    pair[1-missing] = (np.r_[observed,point[1:]], normal, noise)
    pair[missing] = (np.array([x,0.,0.]), np.array([sign,0.,0.]), noise)
    return missing


def candidate(points, others, plane, depth, axes=None, *, fixed_xy=None, box_width=None):
    top = np.percentile(points[:, 2], 97)
    face = points[np.abs(points[:, 2]-top) < 5]
    if len(face) < 30:
        return None
    center = np.array(cv2.minAreaRect(face[:, :2].astype('f'))[0])
    top = np.median(face[:, 2])
    floor = center @ plane[:2] + plane[2]*1000
    tip = top-depth
    if depth < LOW_DEPTHS_MM[-1] or tip-floor < MIN_FLOOR_GAP_MM:
        return None
    if depth < min(GRASP_DEPTHS_MM) and box_width is not None:
        return None
    low = depth < min(SHALLOW_DEPTHS_MM)
    if low and (depth not in LOW_DEPTHS_MM or top-floor >= LOW_HEIGHT_MM):
        return None
    lower = tip+2 - (LOW_EXTENSION_MM if low else 0)
    band = points[(points[:, 2] > lower) & (points[:, 2] < top-5)]
    if len(band) < 50:
        return None
    xy = center if fixed_xy is None else np.asarray(fixed_xy)
    if np.linalg.norm(xy-center) > 6:
        return None
    origin = np.r_[xy, (lower+top-5)/2]
    upper = (points if low else points[points[:, 2] >= tip]) - origin
    best = None
    for yaw in (range(0, 180, 3) if axes is None else axes):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        basis = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        local = (band-origin) @ basis
        lo, hi = np.percentile(local[:, 0], [1, 99])
        if box_width is not None:
            # With an entirely missing wall both percentiles can land on
            # the same side. Never count that patch as two contacts.
            lo, hi = min(lo,-box_width/2), max(hi,box_width/2)
        if low:
            # Restrict measured support to the 21 mm pad face.
            local = local[np.abs(local[:, 1]) < 10.5]
        pair = [contact(local, -1, lo), contact(local, 1, hi)]
        if box_width is not None:
            missing = inferred_box_contact(local, pair, box_width)
            if missing is None:
                continue
        if any(item is None for item in pair):
            continue
        (a, na, ea), (b, nb, eb) = pair
        width = b[0]-a[0]
        offset = (a[0]+b[0])/2
        if not 10 < width < OPEN-8 or abs(offset) > 6 or -na @ nb < .85:
            continue
        if fixed_xy is not None:
            # A small lateral correction must still seat both opposing faces.
            if abs(offset) > 2 or not a[0] < 0 < b[0]:
                continue
            offset = 0.
        limit = LOW_HALF_WIDTH_MM if low else OPEN/2-3
        if np.max(np.abs(upper @ basis[:, 0]-offset)) > limit:
            continue
        target = origin + basis[:, 0]*offset
        clearance = min(30., sweep_clearance_mm(others, [*target[:2], tip], yaw))
        if clearance < MIN_NEIGHBOR_MM:
            continue
        floor_gap = floor_gap_mm([*target[:2], tip], yaw, plane)
        if floor_gap < MIN_FLOOR_GAP_MM:
            continue
        if depth < min(GRASP_DEPTHS_MM) and closure_floor_mm([*target[:2], tip], yaw, plane) < MARGIN:
            continue
        score = (40*(-na @ nb) + 20*(nb[0]-na[0])/2 + 15*(1-abs(offset)/6)
                 + 10*clearance/30 + 10*(1-width/OPEN) + 5*(1-(ea+eb)/10))
        if best is None or score > best['score']:
            best = dict(score=float(score), closing_yaw_deg=yaw, width_mm=float(width),
                        top_center_mm=[*center, top], tip_center_mm=[*target[:2], tip],
                        contacts_mm=([a, b] @ basis.T + origin).tolist(),
                        floor_gap_mm=float(floor_gap), neighbor_clearance_capped_mm=float(clearance))
            if box_width is not None:
                best.update(inferred_contact=missing, method='box_single_wall')
    return best


def occluded_box_grasp(spec, points, others, plane):
    """Require a measured box or confident legacy match and a full rectangular top face."""
    from packing import orientations, has_geometry, rotation
    if (not has_geometry(spec) or not spec['shape'].startswith('B')
            or (spec['shape']!='BOX' and not (spec.get('separation',0) >= .7 and spec.get('error',np.inf) <= 11))):
        return None
    w,d,h = orientations(spec)[spec['pose']]
    face = points[np.abs(points[:,2]-np.percentile(points[:,2],97)) < 5]
    if len(face) < 120:
        return None
    center, sides, _ = cv2.minAreaRect(face[:,:2].astype('f'))
    top = np.median(face[:,2])
    if (np.linalg.norm(np.subtract(center,spec['center'])) > 5
            or abs(top-np.dot(center,plane[:2])-plane[2]*1000-h) > 5
            or max(abs(np.sort(sides)-[w,d])) > 5):
        return None
    uv = (face[:,:2]-center) @ rotation(spec['yaw']).T
    if np.max(abs(np.ptp(uv,axis=0)-[w,d])) > 6:
        return None
    # Require observed roof points near all four predicted corners.
    for x in (-w/2,w/2):
        for y in (-d/2,d/2):
            if np.count_nonzero(np.linalg.norm(uv-[x,y],axis=1)<10) < 3:
                return None
    # Look for two measured patches along the same face before inferring one.
    for axis,width,span in ((spec['yaw'],w,d),(spec['yaw']+90,d,w)):
        if width > OPEN-8:
            continue
        tangent = rotation(axis)[1]
        for depth in GRASP_DEPTHS_MM:
            for shift in (1,-1,2,-2,3,-3,4,-4,5,-5):
                if abs(shift)+SPAN/2+MIN_NEIGHBOR_MM > span/2:
                    continue
                g = candidate(points,others,plane,depth,[float(axis%180)],
                              fixed_xy=np.asarray(center)+shift*tangent)
                if g and abs(g['width_mm']-width) <= 5:
                    return dict(g,method='box_measured_shift',shift_mm=shift)
    for depth in GRASP_DEPTHS_MM:
        for axis,width in ((spec['yaw'],w),(spec['yaw']+90,d)):
            if width > OPEN-8:
                continue
            g = candidate(points,others,plane,depth,[float(axis%180)],box_width=width)
            if g and abs(g['width_mm']-width) <= 5:
                return g
    return None


def alternatives(saved, points, others, plane):
    """Ordered vertical alternatives. Refit both contacts for every proposal."""
    yaw = saved['closing_yaw_deg']
    tip = np.asarray(saved['tip_center_mm'])
    saved_depth = round(saved['top_center_mm'][2]-tip[2])
    # Reconstruction already skipped deeper unsupported bands. Never deepen
    # a saved pick. Refit contacts and width before checking full jaw travel.
    depths = [d for d in GRASP_DEPTHS_MM if d <= saved_depth]
    for depth in depths:
        if depth == saved_depth:
            continue
        grasp = candidate(points, others, plane, depth, [yaw])
        if grasp:
            yield '파지 깊이 변경', grasp

    for depth in depths:
        yield from lateral_alternatives(points, others, plane, depth, yaw, tip)

    fallback = LOW_DEPTHS_MM if saved_depth in LOW_DEPTHS_MM else SHALLOW_DEPTHS_MM
    for depth in fallback:
        if depth > saved_depth:
            continue
        if depth < saved_depth:
            grasp = candidate(points, others, plane, depth, [yaw])
            if grasp:
                yield '파지 깊이 변경', grasp
        yield from lateral_alternatives(points, others, plane, depth, yaw, tip)


def lateral_alternatives(points, others, plane, depth, yaw, tip):
    for angle in (5, -5):
        g = candidate(points, others, plane, depth, [(yaw+angle) % 180], fixed_xy=tip[:2])
        if g:
            yield f'닫힘축 {angle:+d}°', g
    # Shift along the pad face, perpendicular to the closing direction.
    a = np.radians(yaw)
    tangent = np.array([-np.sin(a), np.cos(a)])
    for shift in (2, -2):
        g = candidate(points, others, plane, depth, [yaw], fixed_xy=tip[:2]+shift*tangent)
        if g:
            yield f'중심 {shift:+d} mm', g
    # Keep the best supported alternative in each distinct orientation sector.
    options = []
    for sector in range(0, 180, 30):
        axes = [x for x in range(sector, sector+30, 3) if abs((x-yaw+90)%180-90) >= 9]
        g = candidate(points, others, plane, depth, axes)
        if g:
            options.append(g)
    for g in sorted(options, key=lambda item: item['score'], reverse=True):
        yield '다른 접촉면', g


def face_grasps(spec,points,others,plane,max_depth, *, depths=GRASP_DEPTHS_MM):
    """Refit contacts on measured face normals before considering oblique grips."""
    from packing import dimensions, has_geometry, orientations
    if not has_geometry(spec) or spec['shape'].startswith('C'):
        return
    key,pose,yaw = spec['shape'],spec['pose'],spec['yaw']
    w,d,_ = orientations(spec)[pose]
    if key.startswith('B'):
        axes = [(yaw,w),(yaw+90,d)]
    elif pose:
        axes = [(yaw,w)]  # end faces, after inclined candidates
    else:
        axes = [(yaw+a,dimensions(spec)[0]) for a in (30,90,150)]
    for depth in depths:
        if depth > max_depth:
            continue
        valid = []
        for axis,width in axes:
            if width>OPEN-8:
                continue
            grasp = candidate(points,others,plane,depth,[float(axis%180)])
            if grasp and abs(grasp['width_mm']-width)<=10:
                valid.append(grasp)
        yield from sorted(valid,key=lambda g:-g['score'])


def plan(folder, clouds, config, *, extra=()):
    arrays = [np.asarray(cloud.points)*1000 for cloud in clouds]
    objects = []
    with np.load(folder/'top.npz') as top_view:
        top_args = tuple(top_view[key] for key in ('bgr', 'k', 'd', 'base_T_optical'))
    report = json.loads((folder/"reconstruction.json").read_text())
    specs = {r['id']:r.get('spec') for r in report['objects']}
    top_args[-1][:3, 3] += report["views"]["top"]["translation_m"]
    for i, points in enumerate(arrays):
        others = np.vstack([np.asarray(extra).reshape(-1, 3), *arrays[:i], *arrays[i+1:]])
        top = np.percentile(points[:, 2], 97)
        face = points[np.abs(points[:, 2]-top) < 5]
        axes = None
        if len(face) >= 30:
            center = cv2.minAreaRect(face[:, :2].astype('f'))[0]
            axes = hex_axes(*top_args, np.r_[center, top])
            if axes is not None:
                print(f'물체 {i+1} | 육각 윤곽 대향면 닫힘축 후보 {axes}°')
        plane = np.asarray(config["plane"])
        grasp = next(face_grasps(specs.get(i+1),points,others,plane,max(GRASP_DEPTHS_MM)),None)
        if not grasp:
            for depth in GRASP_DEPTHS_MM:
                grasp = candidate(points, others, plane, depth, axes)
                if grasp:
                    break
        if not grasp:
            grasp = occluded_box_grasp(specs.get(i+1),points,others,plane)
            if grasp and grasp['method']=='box_measured_shift':
                print(f"물체 {i+1} | 측면을 따라 {grasp['shift_mm']:+} mm 이동해 양쪽 접촉점 확인")
            elif grasp:
                print(f'물체 {i+1} | 직육면체 윗면·한쪽 측면·측정 폭으로 반대쪽 접촉점 추정')
        if not grasp:
            for depth in SHALLOW_DEPTHS_MM + LOW_DEPTHS_MM:
                grasp = next(face_grasps(specs.get(i+1), points, others, plane, depth,
                                         depths=(depth,)), None)
                if not grasp:
                    grasp = candidate(points, others, plane, depth, axes)
                if grasp:
                    print(f"물체 {i+1} | 양쪽 접촉 확인 · 파지 깊이 {depth} mm")
                    break
        objects.append(dict(id=i+1, grasp=grasp, spec=specs.get(i+1)))
    objects.sort(key=lambda item: (item['grasp'] or {'score': -1})['score'], reverse=True)
    for item in objects:
        g = item['grasp']
        if g is None:
            print(f"물체 {item['id']} | 수직 파지 후보 없음")
        else:
            print(f"물체 {item['id']} | 수직 후보 점수 {g['score']:.1f} | 손끝 중심 mm {np.round(g['tip_center_mm'], 1)}"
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


def tilted_markers(number, data, choice, profile):
    """Show the closed AG95 pads and nominal contact patches in base_link metres."""
    mesh = o3d.geometry.TriangleMesh
    _, _, _, goal, q, _ = choice
    rot, origin = goal[:3, :3], goal[:3, 3]
    approach = rot[:, 2]
    pads = list(parts(q))[2:4]
    height = data[1]
    # Project the overlap of the shifted pad and the hex face onto the tool axis.
    shift = preview_shift(height, profile)
    half_face = height/(2*np.sqrt(3))
    pad_z = (pads[0][:, 2].min()+pads[0][:, 2].max())/2
    for pad in pads:
        lo, hi = pad.min(0), pad.max(0)
        center = (lo+hi)/2
        box = o3d.geometry.OrientedBoundingBox(origin+rot@center/1000, rot, (hi-lo)/1000)
        box.color = [0, .9, 1]
        yield o3d.geometry.LineSet.create_from_oriented_bounding_box(box)
        face_z = center[2]+shift
        contact_z = (max(lo[2], face_z-half_face)+min(hi[2], face_z+half_face))/2
        inner = lo[0] if center[0] > 0 else hi[0]
        contact = origin + rot@np.array([inner, 0., contact_z])/1000
        yield mesh.create_sphere(.005).translate(contact).paint_uniform_color([.1, 1, .25])
    midpoint = origin+approach*pad_z/1000
    yield mesh.create_sphere(.004).translate(midpoint).paint_uniform_color([1, .1, .4])
    start = midpoint-.095*approach
    arrow = mesh.create_arrow(.0018, .005, .035, .012)
    arrow.rotate(rot, center=np.zeros(3))
    yield arrow.translate(start).paint_uniform_color([1, .75, 0])
    yield from object_id(number, start+[.009, .012, .005])


def markers(objects, clouds, plane, *, extra=()):
    mesh = o3d.geometry.TriangleMesh
    arrays = [np.asarray(cloud.points)*1000 for cloud in clouds]
    profile = pad_profile()
    for item in objects:
        number = item['id']
        i = number-1  # Objects are score-sorted, clouds are in scan ID order.
        data = section(arrays[i], plane, spec=item.get("spec"))
        if data is not None:
            others = np.vstack([np.asarray(extra).reshape(-1, 3), *arrays[:i], *arrays[i+1:]])
            choices = candidates(data, plane, others, profile)
            if choices:
                choice = choices[0]
                print(f'물체 {number} | 4 Grasp | {choice[1]*30:+d}° 경사 후보 | 대향면 폭 {data[1]:.1f} mm')
                yield from tilted_markers(number, data, choice, profile)
                continue
        g = item['grasp']
        if not g:
            print(f'물체 {number} | 4 Grasp | 표시할 파지 후보 없음')
            continue
        print(f'물체 {number} | 4 Grasp | 수직 후보')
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


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pick_targets(item, config, objects, clouds, flange):
    i, g = item['id']-1, item['grasp']
    top = np.array(g['top_center_mm'])/1000
    tip = np.array(g['tip_center_mm'])/1000
    width = g['width_mm']
    require(0 <= i < len(objects) and np.linalg.norm(objects[i].center-top) < .008
            and np.linalg.norm(tip[:2]-top[:2]) <= .0061 and (LOW_DEPTHS_MM[-1]-1e-6 <= (top[2]-tip[2])*1000 <= 30.1)
            and 12 <= width <= 85 and 0 <= g['closing_yaw_deg'] < 180, '파지 후보와 스캔 불일치')
    plane = np.array(config['plane'])
    depth = (top[2]-tip[2])*1000
    if depth < min(GRASP_DEPTHS_MM)-1e-6:
        require(any(abs(depth-d) < 1e-6 for d in SHALLOW_DEPTHS_MM + LOW_DEPTHS_MM)
                and 'inferred_contact' not in g, '얕은 파지 깊이 또는 접촉점 오류')
        require(closure_floor_mm(g['tip_center_mm'], g['closing_yaw_deg'], plane) >= MARGIN,
                '얕은 파지 개폐 중 바닥 여유 부족')
    if depth < min(SHALLOW_DEPTHS_MM)-1e-6:
        # Refit both measured walls before accepting a saved low-object pick.
        fit = candidate(clouds[i]*1000, np.empty((0, 3)), plane, round(depth),
                        [g['closing_yaw_deg']], fixed_xy=tip[:2]*1000)
        require(fit is not None and abs(fit['width_mm']-width) <= 2
                and np.linalg.norm(np.asarray(fit['tip_center_mm'])-tip*1000) < .01,
                '낮은 물체 양쪽 실측 접촉 재검증 실패')
    # The AG95 four-bar linkage extends by up to 16.4 mm on closure.
    gap = floor_gap_mm(g['tip_center_mm'], g['closing_yaw_deg'], plane)
    require(gap >= MIN_FLOOR_GAP_MM,
            f'물체 {i+1} 바닥 여유 {gap:.1f} mm, 최소 {MIN_FLOOR_GAP_MM:g} mm 필요. '
            'reconstruction.py --no-view로 파지점을 다시 계산하세요.')
    neighbors = np.vstack([np.empty((0, 3)), *clouds[:i], *clouds[i+1:]])
    gap = sweep_clearance_mm(neighbors*1000, g['tip_center_mm'], g['closing_yaw_deg'])
    require(gap >= MIN_NEIGHBOR_MM,
            f'물체 {i+1} 그리퍼 주변 여유 {gap:.1f} mm, 최소 {MIN_NEIGHBOR_MM:g} mm 필요')
    if np.isfinite(gap):
        print(f'물체 {i+1} | 관측 점군 기준 그리퍼 주변 여유 {gap:.1f} mm')
    yaw = np.radians(g['closing_yaw_deg'])
    start = np.arctan2(flange[1, 0], flange[0, 0])
    yaw = start + (yaw-start+np.pi/2) % np.pi - np.pi/2
    target = np.eye(4)
    target[:3, :3] = Rotation.from_euler('xyz', [np.pi, 0, yaw]).as_matrix()
    # Fully open AG95 pad extremity from the local visual STL and linkage.
    target[:3, 3] = tip + [0, 0, OPEN_TIP_M]
    above = target.copy()
    above[2, 3] = max(target[2, 3]+.09, max(p[:, 2].max() for p in clouds)+.26)
    require(above[2, 3] <= flange[2, 3] and target[2, 3] > .18, '접근 높이 범위 초과')
    lift = target.copy()
    lift[2, 3] += .05
    print(f'물체 {i+1} | 손끝 mm {np.round(tip*1000, 1)} | 예상 폭 {width:.1f} mm')
    return width, [above, target, lift, target, above]
