"""Pose estimates and geometric checks for START. Distances in mm, yaw in degrees."""
import cv2
import numpy as np
from scipy.spatial import ConvexHull

from packing import (BOX, dimensions, area, boundary, footprint, orientations,
                     outline, overlap, rotation, checked_stack)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def angle_difference(angle, reference, period):
    return (angle-reference+period/2) % period - period/2


def grasp_alignment(item, grasp):
    """Flange X is the closing axis. Estimate yaw only for opposing flat faces."""
    key, pose, yaw = item['shape'], item['pose'], item['yaw']
    axis = grasp[:2,0]
    closing = float(np.degrees(np.arctan2(axis[1],axis[0])))
    width, depth, _ = orientations(item)[pose]
    change = 0.
    if key.startswith('C'):
        # The cylinder's plan view is invariant to yaw.
        return 0.,width
    if key.startswith('B'):
        change = angle_difference(closing,yaw,90)
        if abs(angle_difference(closing,yaw,180)) > 45:
            width = depth
    elif key.startswith('HEX'):
        if not pose:
            # Upright vertices lie at multiples of 60 degrees.
            change = angle_difference(closing,yaw+30,60)
            width = dimensions(item)[0]
        elif abs(grasp[2,0]) > .35:
            # Inclined grip on a pair of sloping faces.
            change = angle_difference(closing,yaw+90,180)
            width = dimensions(item)[0]
        elif abs(angle_difference(closing,yaw,180)) < 45:
            change = angle_difference(closing,yaw,180)
        else:
            # Vertex contact cannot be assumed to self-align.
            width = None
    # At a symmetry midpoint two different face pairs are equally plausible.
    period = 60 if key.startswith('HEX') and not pose else 90
    # Scan orientations are quantized in 3 degree steps. Do not snap a
    # corner grip to a face when half a step could change the chosen pair.
    if abs(change)>=period/2-1.5:
        return 0.,None
    return (0. if abs(change)<1e-8 else float(change)),width


def carried(item, grasp, points):
    """Plan the yaw correction before pickup. Cover both no slip and full alignment."""
    turn,width = grasp_alignment(item,grasp)
    center = np.asarray(item['center'])
    matrix = np.eye(4)
    matrix[:2,:2] = rotation(turn).T
    matrix[:2,3] = (center-matrix[:2,:2]@center)/1000
    cargo = dict(item,yaw=item['yaw']+turn)
    envelope = points
    if turn:
        # Include intermediate angles at the outline, not only the end poses.
        vertices = points[ConvexHull(points[:,:2]).vertices]
        copies = []
        for delta in np.linspace(0,turn,1+int(np.ceil(abs(turn)/2)))[1:]:
            v = vertices.copy()
            v[:,:2] = (v[:,:2]-center)@rotation(delta)+center
            copies.append(v)
        envelope = np.vstack([points,*copies])
    closing = float(np.degrees(np.arctan2(grasp[1,0],grasp[0,0])))
    info = dict(turn=turn,expected_mm=width,scan_yaw_deg=float(item['yaw']),
                grasp_axis_deg=closing,relative_yaw_deg=angle_difference(cargo['yaw'],closing,180))
    return cargo,envelope,matrix,info


def confirm_carry(row, held, measured, expected):
    from pick_one import pose_check
    pose_check(measured,expected)
    data = row['alignment']
    width = data['expected_mm']
    actual = float(np.degrees(np.arctan2(measured[1,0],measured[0,0])))
    nominal = float(np.degrees(np.arctan2(expected[1,0],expected[0,0])))
    estimate = data['turn']+angle_difference(actual,nominal,360)
    data.update(opening_pct=held, measured_axis_deg=actual, estimated_turn_deg=estimate)
    if width is not None and not row['shape'].startswith('C'):
        data['estimated_yaw_deg'] = (actual + data['relative_yaw_deg']) % 180
        if 'grasp' in row:
            release = np.asarray(row['grasp'])
            release_axis = float(np.degrees(np.arctan2(release[1,0],release[0,0])))
            data['release_yaw_deg'] = (release_axis + data['relative_yaw_deg']) % 180
            require(abs(angle_difference(data['release_yaw_deg'],row['yaw'],180))<.01,
                    '파지면과 배치 목표 방향 불일치')
    elif width is None:
        print('모서리 접촉 가능 | 면 정렬을 가정하지 않고 스캔 방향 유지',flush=True)
    print(f"물체 #{row['id']} {row['shape']} | 개도 {held}% · 추정 회전 {estimate:+.1f}° "
          f"· 손목 보정 {-data['turn']:+.1f}°",flush=True)


def height(points, plane):
    return points[:,2] - points[:,:2]@plane[:2] - plane[2]*1000


def mask(points, polygon, margin=0):
    faces = ConvexHull(polygon).equations
    return np.all(points[:,:2]@faces[:,:2].T+faces[:,2] <= margin,axis=1)


def top_pose(item, samples):
    """Fit the known contact polygon to trimmed directional extents of the top."""
    xy = samples[:,:2]
    key, pose = item['shape'], item['pose']
    local = footprint(item,pose,True)
    angles = np.deg2rad(np.arange(0,180,10))
    axes = np.array([np.cos(angles),np.sin(angles)])
    lo,hi = np.percentile(xy@axes,[1,99],axis=0)
    # Opposing extents share a midpoint for all supported geometries.
    center = np.linalg.lstsq(axes.T,(lo+hi)/2,rcond=None)[0]
    span = hi-lo
    def loss(delta):
        expected = np.ptp(local@rotation(item['yaw']+delta)@axes,axis=0)
        residual = span-expected
        # Edge erosion can reduce the apparent size in every direction.
        return np.mean(abs(residual-np.median(residual)))+.25*np.mean(abs(residual))
    changes = [0] if key.startswith('C') else range(-30,31)
    best = min(changes,key=lambda a:loss(a)+.01*abs(a))
    require(abs(best)<30,'배치 방향 추정 범위 초과')
    return dict(item,center=center.tolist(),yaw=float(item['yaw']+best))


class RoofObservationError(ValueError):
    """Only a new depth observation can resolve this failure."""


class PartialRoof(ValueError):
    """A fitted roof with insufficient observed area for confirming the support surface."""

    def __init__(self, coverage, samples, estimate):
        super().__init__(f'적재 윗면 위치·면적 불일치 | 확인 {coverage:.1%}, 기준 60%')
        self.samples = samples
        self.estimate = estimate


def observe_item(item, points, plane, existing=(), *, check_coverage=True):
    poly = outline(item,True)
    delta = height(points,plane)-item['top']
    high = mask(points,poly,-3) & (delta>10)
    if np.count_nonzero(high) >= 10:
        raise RoofObservationError(f'예상 높이 위에 물체 감지 | {high.sum()}점 · 최대 +{delta[high].max():.1f} mm')
    # Exclude known adjacent objects, then check the fitted solid against them.
    # On a horizontal hex prism the shoulders widen away from the roof.
    # Use a thinner top slice so their sloped returns do not bias the fit.
    band = 4 if item['shape'].startswith('HEX') and item['pose'] else 7
    nearby = mask(points,poly,25)
    # Keep the original height gate for identifying the roof. Use its interior
    # to avoid bias from vertical faces, then resample the original cloud.
    loading = item.get('zone') == BOX
    for previous in existing:
        if previous['top'] >= item['top']-(2*band if loading else 7):
            nearby &= ~mask(points,outline(previous),2)
    candidates = nearby & (abs(delta)<band)
    if loading:
        core = candidates & mask(points,poly,-3)
        if np.count_nonzero(core) >= 30:
            offset = float(np.median(delta[core]))
            candidates = nearby & (abs(delta-offset)<band) & (delta<=10)
    samples = points[candidates]
    if len(samples)<30:
        raise RoofObservationError('적재 윗면 깊이 부족')
    measured = top_pose(item,samples)
    poly = outline(measured,True)
    require(np.mean(mask(samples,poly,5))>=.94,'배치 대상 분리 실패')
    samples = samples[mask(samples,poly,5)]
    if len(samples)<30:
        raise RoofObservationError('적재 윗면 깊이 부족')
    actual = height(samples,plane)
    if loading:
        require(abs(np.median(actual)-item['top'])<band,'적재 윗면 실측 높이 범위 초과')
    else:
        slope = np.linalg.lstsq(samples[:,:2]-samples[:,:2].mean(0),actual-actual.mean(),rcond=None)[0]
        require(np.linalg.norm(slope)<.10,'배치 기울기 초과')
    shift = float(np.linalg.norm(np.subtract(measured['center'],item['center'])))
    require(shift<=25,'배치 대상 식별 범위 초과')
    result = dict(measured, top=float(np.median(actual)), shift_mm=shift,
                  turn_deg=measured['yaw']-item['yaw'])
    if check_coverage:
        hull = cv2.convexHull(np.float32(samples[:,:2]))
        coverage = cv2.intersectConvexConvex(hull,poly)[0] / area(poly)
        if coverage < .6:
            raise PartialRoof(coverage, samples, result)
    return result


def validate_placement(row, existing, config, *, post_release=False):
    poly = outline(row)
    region = boundary(config)
    z = row['z']
    require(not z or not row['code'].startswith('H'),'중량물 바닥 배치 위반')
    for old in existing:
        if old['top']>z+1:
            require(overlap(poly,outline(old))<=0,'실측 물체 간섭')
        if old['code'].startswith('F'):
            require(overlap(poly,outline(old))<=0,'취급주의 위 적재 금지')
    state = checked_stack([*existing,row],region,post_release=post_release)[-1]
    print(f"적재함 #{row['id']} | 접촉 비율 {state['fraction']:.1%} · "
          f"합성 중심 검사 여유 {state['margin']:.1f} mm",flush=True)
    return state['column_margin']
