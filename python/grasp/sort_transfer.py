"""Preplan label-dependent transfers in base_link. Scene coordinates in mm."""
from copy import deepcopy
from dataclasses import dataclass
import json
import time

import cv2
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

import bottom_label
from camera import DEPTH_FRAMES, median_depth
from pick_one import (JAW, JOINTS, check_held, grip, gripper_state, opening,
                      plan_leg, pose_check, require, wait_arrival)
from tilt_geometry import MARGIN, clearance, parts
from tilt_rviz import animate_jaw, check_closure, flange

BUFFER = '버퍼'
BOX = '적재함'
ORIGINAL = '원래 자리'


def destination(code):
    if code in ('unknown', 'conflict'):
        return ORIGINAL
    require(isinstance(code, str) and len(code) == 2 and code[0] in 'FNH'
            and code[1] in '12345', f'지원하지 않는 라벨 {code}')
    return BUFFER if code[0] == 'F' else BOX


def labels(folder, order):
    rows = json.loads((folder/'labels.json').read_text())['objects']
    require(sorted(r['id'] for r in rows) == sorted(order), '스캔과 라벨 물체 번호 불일치')
    from scan_labels import SINGLE_VIEW_MIN
    codes = {}
    for row in rows:
        code = row['code']
        if destination(code) != ORIGINAL:
            # Older scans may have accepted a single weak template match.
            hits = row.get('hits', [])
            if not hits or any(h['code'] != code for h in hits) or not any(
                    h['similarity'] >= SINGLE_VIEW_MIN or
                    (h['view'] == 'worktable' and h.get('detected_frames', 1) >= 2)
                    for h in hits):
                raise ValueError(f"물체 {row['id']} 라벨 근거 부족 | 다시 스캔하세요.")
        codes[row['id']] = code
    return sorted(order, key=lambda i: destination(codes[i]) != ORIGINAL), codes


def options(code):
    return (BUFFER, BOX) if destination(code) == ORIGINAL else (destination(code),)


def recover_floor(camera, depth, config, *, stacked=False, repick=False):
    """Keep raised points, missing depths and occluded floor cells unavailable."""
    require(config['camera'] == camera.signature, '목적지 카메라 보정 변경 | 영역 재등록 필요')
    plane = np.array(config['plane'])
    mask = cv2.fillConvexPoly(np.zeros(depth.shape, np.uint8), np.int32(config['corners']), 1).astype(bool)
    rays = camera.rays[mask]
    normal = np.r_[-plane[:2], 1.]
    expected = (plane[2]-camera.origin@normal)/(rays@normal)
    floor = camera.origin + rays*expected[:, None]
    pts = camera.origin + rays*depth[mask][:, None]
    delta = pts@normal-plane[2]
    clear = (depth[mask] > 0) & (abs(delta) < .010)
    if stacked:
        require(np.mean(depth[mask]>0)>.55, '적재함 유효 깊이 부족')
    else:
        require(clear.mean() > .30 and abs(np.median(delta[clear])) < .005,
            '목적지 바닥 확인 실패 또는 잔여 공간 부족')
    blocked = ~clear
    # Ignore only isolated invalid pixels surrounded by observed floor.
    image = np.zeros(depth.shape, np.uint8)
    image[mask] = blocked
    _, ids, stats, _ = cv2.connectedComponentsWithStats(image)
    blocked &= (stats[ids[mask], cv2.CC_STAT_AREA] >= 6) | ((depth[mask] > 0) & (delta > .010))
    if repick:
        # A measured elevated return is retained at its actual XYZ. Its ray's
        # intersection with the floor is not a second obstacle during pickup.
        # Unknown depths remain blocked, as do all shadows for placement.
        blocked &= ~((depth[mask] > 0) & (delta > .010))
    # A tall object can project outside the taped polygon even while its
    # footprint is inside it. Include elevated returns around the boundary.
    world = camera.origin + camera.rays*depth[..., None]
    elevated = world[(depth > 0) & (world@normal-plane[2] > .010)]
    limits = ConvexHull(np.asarray(config['vertices_m'])[:, :2]).equations
    nearby = np.all(elevated[:, :2] @ limits[:, :2].T + limits[:, 2] <= .04, axis=1)
    return np.vstack((floor[blocked], elevated[nearby]))*1000


def observe(camera, config, motion, wrist=False, *, stacked=False, frames=None):
    from buffer_area import check_pose, viewpoint
    clock = motion.node.get_clock()
    after = clock.now().nanoseconds
    deadline = time.monotonic()+6
    depths = []
    while len(depths) < DEPTH_FRAMES:
        require(not motion.stop.is_set() and time.monotonic() < deadline, '목적지 깊이 수집 중단')
        pair = camera.read(after_ns=after)
        if pair is None:
            time.sleep(.01)
            continue
        if frames is not None and pair[0] is not None:
            frames.append(pair)
        depths.append(pair[1])
        after = camera.stamp_ns+1
    require(abs(clock.now().nanoseconds-after) < 500_000_000, '목적지 깊이 지연')
    if wrist:
        check_pose(viewpoint(), motion.feedback.at_rest(camera.stamp_ns))
    return recover_floor(camera, median_depth(depths), config, stacked=stacked, repick=frames is not None)


@dataclass
class Area:
    config: dict
    obstacles: np.ndarray

    @property
    def plane(self):
        return np.array(self.config['plane'])

    @property
    def corners(self):
        return np.array(self.config['vertices_m'])*1000


def height(plane, xy):
    return xy @ plane[:2] + plane[2]*1000


def placements(payload, plane, area, *, loading=False, cargo=None):
    """Try well separated positions, retaining the original support face."""
    contact = None
    if loading and (cargo is not None or len(payload) >= 80):
        from packing import fit, outline, support_ok, SIZES
        spec = cargo if cargo is not None else fit(payload, plane)
        if spec['shape'] in SIZES:
            contact = outline(spec, True)
    points = area.corners[:, :2]
    sides = ConvexHull(points).equations
    lo, hi = points.min(0), points.max(0)
    grid = np.mgrid[lo[0]:hi[0]:15., lo[1]:hi[1]:15.].reshape(2, -1).T
    center = (np.asarray(cargo['center']) if cargo is not None else
              (payload[:, :2].min(0)+payload[:, :2].max(0))/2)
    aligned = cargo is not None and not cargo['shape'].startswith('C')
    if aligned:
        edge_angle = cv2.minAreaRect(np.float32(points))[2]
        period = 60 if cargo['shape'].startswith('HEX') and not cargo['pose'] else 90
    base = bottom_label.support(payload, plane)
    origin = np.r_[center, height(plane, center)]
    hull = payload[ConvexHull(payload[:, :2]).vertices]
    tree = cKDTree(area.obstacles[:, :2]) if len(area.obstacles) else None
    axis = np.linalg.svd(points-points.mean(0), full_matrices=False)[2][0]
    ranked = []
    for xy in grid:
        if np.max(sides[:, :2]@xy+sides[:, 2]) > -20:
            continue
        yaw = np.arctan2(*xy[::-1])-np.arctan2(*center[::-1])
        if aligned:
            # Choose the sector nearest the radial transfer to limit wrist travel.
            offset = edge_angle-cargo['yaw']
            yaw = np.deg2rad(offset + period*round((np.rad2deg(yaw)-offset)/period))
        rot = Rotation.from_euler('z', yaw).as_matrix()
        move = np.eye(4)
        move[:3, :3] = rot
        move[:3, 3] = np.r_[xy, height(area.plane, xy)]-rot@origin
        foot = base @ rot.T + move[:3, 3]
        # Keep the lowest support vertex just above the destination plane.
        move[2, 3] += 1.5 + np.max(height(area.plane, foot[:, :2])-foot[:, 2])
        footprint = (hull @ rot.T + move[:3, 3])[:, :2]
        edge = -np.max(footprint @ sides[:, :2].T + sides[:, 2])
        if edge < 12 and (contact is None or not support_ok(
                contact @ rot[:2,:2].T + move[:2,3], [points])):
            continue
        radius = np.linalg.norm(footprint-xy, axis=1).max()
        gap = tree.query(xy)[0]-radius if tree else 200.
        if gap < 20:
            continue
        # Prefer an end of the long axis, leaving room for subsequent objects.
        offset = abs((xy-points.mean(0))@axis)
        score = min(edge, 23.)+min(gap, 60.)+.06*offset-.015*np.linalg.norm(xy)
        move[:3, 3] /= 1000
        ranked.append((score, move))
    ranked.sort(key=lambda x: -x[0])
    tried = []
    for _, move in ranked:
        xy = (move[:3,:3]@origin + move[:3,3]*1000)[:2]
        if all(np.linalg.norm(xy-p) > 25 for p in tried):
            tried.append(xy)
            yield move


def endpoint(leg):
    jt = leg[3].joint_trajectory
    return np.array(jt.points[-1].positions)[[jt.joint_names.index(j) for j in JOINTS]]


def shifted(pose, dz):
    out = pose.copy()
    out[2, 3] += dz
    return out


def poses_for(move, legs, target_z, source_z, front):
    _, grasp, _, _ = legs[1]
    drop = move @ grasp
    high = shifted(grasp, target_z-source_z)
    upper = shifted(drop, high[2,3]-drop[2,3])
    # Follow the same tool axis as the validated grasp while opening and exiting.
    retreat = move @ legs[0][1]
    middle = Rotation.from_matrix(move[:3,:3]).as_rotvec()/2
    midway = high.copy()
    midway[:3,:3] = Rotation.from_rotvec(middle).as_matrix() @ high[:3,:3]
    xy = high[:2,3]+upper[:2,3]
    midway[:2,3] = xy/np.linalg.norm(xy)*.58
    return [('이송 높이 상승', high), ('이송 경유', midway), ('배치 상공', upper),
            ('배치 하강', drop), ('개방 후 후퇴', retreat),
            ('후퇴 상승', shifted(retreat, high[2,3]-retreat[2,3])),
            ('빈 그리퍼 경유', midway), ('정면 복귀', front)]


@dataclass
class Route:
    name: str
    legs: list
    display: object
    obstacles: np.ndarray
    plane: np.ndarray
    placed: np.ndarray
    release: int = 3


def corridor_height(obstacles, waypoints, radius):
    """Estimate cruise height along the nominal flange path, all inputs in mm."""
    highest = 0.
    for a,b in zip(waypoints,waypoints[1:]):
        delta = b-a
        offset = obstacles[:,:2]-a
        fraction = np.clip(offset @ delta / max(delta @ delta, 1e-12), 0., 1.)
        near = np.linalg.norm(offset-fraction[:,None]*delta,axis=1) <= radius+MARGIN
        if near.any():
            highest = max(highest, obstacles[near,2].max())
    return highest


def local_height(obstacles, footprint, floor_z):
    """Conservative XY bounds of the current tool or load, including clearance."""
    lo = footprint[:,:2].min(0)-MARGIN
    hi = footprint[:,:2].max(0)+MARGIN
    xy = obstacles[:,:2]
    near = (xy[:,0]>=lo[0]) & (xy[:,0]<=hi[0]) & (xy[:,1]>=lo[1]) & (xy[:,1]<=hi[1])
    return max(floor_z, obstacles[near,2].max()) if near.any() else floor_z


def verify_transfer(leg, idx, start, support, source, dest, obstacles, floor_z, load):
    label, goal, angle, tr = leg
    jt = tr.joint_trajectory
    order = [jt.joint_names.index(j) for j in JOINTS]
    pieces = list(parts(angle))
    tool = np.vstack(pieces)
    plane = source if idx == 0 else dest
    # Test the full footprint throughout ascent, transit and descent.
    path = np.array([point.positions for point in jt.points])[:, order]
    samples = [path[0]]
    for a, b in zip(path, path[1:]):
        steps = max(1, int(np.ceil(np.max(abs(b-a))/.01)))
        samples.extend(np.linspace(a, b, steps+1)[1:])
    for joints in samples:
        pose = flange(joints)
        floor, gap = clearance(pose, plane, obstacles, pieces)
        require(min(floor, gap) >= MARGIN, f'{label} 그리퍼 간섭')
        if idx <= 3:
            base = bottom_label.transform(support, start, pose)
            if idx in (0, 3):
                intended = bottom_label.transform(support, start, goal)
                require(np.linalg.norm(base[:, :2]-intended[:, :2], axis=1).max() <= 3,
                        f'{label} 수직 이탈')
                require(np.min(base[:, 2]-height(plane, base[:, :2])) >= -.5, f'{label} 바닥 간섭')
            else:
                cargo = bottom_label.transform(load, start, pose)
                highest = local_height(obstacles, cargo, floor_z)
                require(cargo[:,2].min() >= highest+MARGIN, '이송 중 물체 높이 부족')
        elif idx >= 5:
            world = tool @ pose[:3,:3].T + pose[:3,3]*1000
            lowest = world[:,2].min()
            highest = local_height(obstacles, world, floor_z)
            require(lowest >= highest+MARGIN,
                    f'{label} 후퇴 여유 부족 | 그리퍼 Z {lowest:.1f} mm, 경로 내 필요 Z {highest+MARGIN:.1f} mm')


def build_route(planner, name, area, plane, payload, others, start, front, display, legs, extra, move):
    grasp = legs[1][1]
    support = bottom_label.support(payload, plane)
    src_z = np.min(support[:,2])/1000
    placed = payload @ move[:3,:3].T + move[:3,3]*1000
    obstacles = np.vstack((others, area.obstacles))
    floor_z = max(area.corners[:,2].max(), 0.)
    # Keep the full load envelope, including its hidden underside and tilted sides.
    load = np.vstack((payload,support))
    load = load[ConvexHull(load).vertices]
    prefix = bottom_label.transfer_prefix(extra) if extra else []
    source = prefix[-1] if prefix else legs[2]
    joints, prev = endpoint(source), source[1]
    restored_z = prev[2, 3] - grasp[2, 3] + src_z
    # XY waypoints are independent of cruise height. Use the corridor only
    # for planning. Verification below always sees the complete scene.
    trial = poses_for(move, legs, restored_z, src_z, front)
    waypoints = [trial[i][1][:2,3]*1000 for i in (0,1,2,5,6,7)]
    tool = np.vstack(list(parts(0))) @ grasp[:3,:3].T
    radius = max(np.linalg.norm(tool[:,:2],axis=1).max(),
                 np.linalg.norm(load[:,:2]-waypoints[0],axis=1).max())
    highest = max(floor_z, placed[:,2].max(), corridor_height(obstacles, waypoints, radius))
    transit_z = max(.17, (highest+50)/1000, restored_z)
    route = poses_for(move, legs, transit_z, src_z, front)
    check_closure(route[3][1], area.plane, obstacles)
    # Keep canonical stage indices for clearance checks, even without the ascent.
    first = 1 if prefix and transit_z == restored_z else 0
    preview = deepcopy(display)
    del preview.trajectory[3+len(prefix):]
    transfers = []
    after_release = np.vstack((obstacles, placed))
    for index, (label, goal) in enumerate(route[first:], start=first):
        angle = legs[2][2] if index <= 3 else 0.
        tr, joints = plan_leg(planner, planner.cart, planner.fk, joints, goal, angle,
                              np.linalg.norm(prev[:3,3]-goal[:3,3]), transit=index in (1, 2) or index >= 5)
        pose_check(flange(joints), goal)
        leg = (label, goal, angle, tr)
        # The initial retreat follows the original approach in reverse.
        scene = after_release if index >= 5 else obstacles
        verify_transfer(leg, index, grasp, support, plane, area.plane, scene, floor_z, load)
        transfers.append(leg)
        copy = deepcopy(tr)
        jt = copy.joint_trajectory
        jt.joint_names.append(JAW)
        for p in jt.points:
            p.positions.append(float(angle))
            for field in (p.velocities, p.accelerations, p.effort):
                if field:
                    field.append(0.)
        if index == 3:
            animate_jaw(jt, angle, 0., goal, area.plane, obstacles)
        preview.trajectory.append(copy)
        prev = goal
    require(np.max(abs(joints-start)) < .008, '이송 후 정면 관절 불일치')
    return Route(name, transfers, preview, obstacles, area.plane, placed, release=3-first)


def plan_transfer(planner, name, area, plane, payload, others, start, front, display, legs, extra, cargo=None):
    error = '경계와 기존 물체 사이에 빈 공간 부족'
    for count, move in enumerate(placements(payload, plane, area, loading=name == BOX, cargo=cargo)):
        if count >= 8:
            break
        try:
            return build_route(planner, name, area, plane, payload, others, start, front,
                               display, legs, extra, move)
        except ValueError as exc:
            error = str(exc)
            print(f'{name} 배치 후보 제외 | {error}', flush=True)
    raise ValueError(f'{name} 배치 불가 | {error}')


def deliver(route, motion, send, held):
    """Follow the selected preview only. Never release on an unverified arrival."""
    for idx, (label, goal, _, trajectory) in enumerate(route.legs):
        def guard():
            require(not motion.stop.is_set(), '중단 요청')
            if idx <= route.release:
                check_held(send, held)
            else:
                require(opening(send) >= 98 and gripper_state(send) == 1, '배치 후 개방 확인 실패')
        guard()
        print(f'{route.name} | {label}', flush=True)
        motion.execute_checked(trajectory)
        time.sleep(.4)
        wait_arrival(motion, goal, guard)
        guard()
        if idx == route.release:
            measured, _ = motion.feedback.at_rest(motion.node.get_clock().now().nanoseconds)
            pose_check(measured, goal)
            check_closure(measured, route.plane, route.obstacles)
            guard()
            grip(send)


def survey(motion, pub, confirm, send, fixed, config, wrist, start, front, *, frames=None):
    """Preview the empty-gripper round trip before taking the wrist depth sample."""
    from buffer_area import viewpoint, CONFIG
    from front_return import plan_home
    from scanning import DisplayTrajectory
    goal, q = viewpoint()
    saved = json.loads(CONFIG.read_text())
    display = DisplayTrajectory()
    display.trajectory_start.joint_state.name = JOINTS
    display.trajectory_start.joint_state.position = start.tolist()
    checks = []
    error = None
    for a, b in ((start, q), (q, start)):
        tr, check = plan_home(motion, fixed, None, config, a, b, scan_speed=True)
        display.trajectory.append(tr)
        checks.append(check)
    pub.publish(display)
    approve(confirm, '빈 그리퍼로 버퍼 촬영 자세까지 이동한 뒤 정면으로 복귀합니다. 버퍼 위쪽 이동 공간을 확인하세요.')
    for idx, target in enumerate((goal, front)):
        require(np.max(abs(motion.measured()-(q if idx else start))) < .01, '버퍼 촬영 출발 자세 불일치')
        checks[idx]()
        require(fixed.signature == config['camera'], '작업대 보정 변경 | 다시 스캔하세요.')
        require(opening(send) >= 98 and gripper_state(send) == 1, 'AG95 완전 열림 필요')
        require(not motion.stop.is_set(), '중단 요청')
        motion.execute_checked(display.trajectory[idx])
        time.sleep(.5)
        wait_arrival(motion, target)
        if not idx:
            try:
                obstacles = observe(wrist, saved, motion, wrist=True, **({'frames':frames} if frames is not None else {}))
            except ValueError as exc:
                # Finish only the approved empty return when sensing fails.
                error = exc
    if error is not None:
        raise error
    return Area(saved, obstacles)


def approve(confirm, text):
    print(text, flush=True)
    answer = (confirm or input)('분류 이송 | '+text+' | RViz 경로·주변 공간·비상정지 확인 후 A, 취소 Enter: ')
    require(answer.strip().upper() == 'A', '실행 취소')


class Sorter:
    def __init__(self, node, codes, motion, config, start, front, pub, confirm, *, project=None):
        from camera import Camera
        from buffer_area import viewpoint, CONFIG
        from scanning import wrist_transform
        from workspace import LOADING_CONFIG
        self.motion, self.config = motion, config
        self.pub, self.confirm = pub, confirm
        self.start, self.front = start, front
        self.codes = codes
        needed = {name for code in codes.values() for name in options(code)}
        if project is not None:
            needed.update((BOX,BUFFER))
        self.reserved = {name: [] for name in needed}
        self.buffer = None
        if BOX in needed:
            self.box_config = json.loads(LOADING_CONFIG.read_text())
            self.box = Camera(node, 'loading_box', depth_only=True, queue_size=DEPTH_FRAMES)
        if BUFFER in needed:
            transform = viewpoint()[0] @ wrist_transform()
            require(np.allclose(transform, json.loads(CONFIG.read_text())['camera']['transform']),
                    '버퍼 자세 또는 보정 변경 | 영역 재등록 필요')
            recheck = project is not None and (
                any(destination(c)==ORIGINAL for c in codes.values()) or
                any(destination(row['code'])==ORIGINAL for row in project.in_zone(BUFFER)))
            self.wrist = Camera(node, 'wrist', transform=transform, depth_only=not recheck,
                                queue_size=DEPTH_FRAMES)
            self.fixed = Camera(node, depth_only=True, queue_size=DEPTH_FRAMES)

    def prepare(self, number, planner, send, plane, payload, others, display, legs, extra):
        code = self.codes[number]
        require(bool(extra) == (destination(code) == ORIGINAL), '라벨 검사 경로와 판정 불일치')
        needed = options(code)
        areas = {}
        if BUFFER in needed:
            if self.buffer is None:
                self.buffer = survey(self.motion, self.pub, self.confirm, send, self.fixed,
                                     self.config, self.wrist, self.start, self.front)
            areas[BUFFER] = self.buffer
        if BOX in needed:
            areas[BOX] = Area(self.box_config, observe(self.box, self.box_config, self.motion))
        # A previously placed object remains reserved even if a new view misses it.
        routes = {}
        cargo = None
        if payload is not None and len(payload)>=80:
            from packing import SIZES, fit
            from placement_pose import carried
            spec = getattr(self, "specs", {}).get(number) or fit(payload,plane)
            if spec['shape'] in SIZES:
                cargo,payload,_,estimate = carried(spec,legs[1][1],payload)
                if estimate['turn']:
                    from tilt_execute import recheck
                    nearby = np.vstack([others,*(a.obstacles for a in areas.values())])
                    recheck(legs,plane,payload,nearby)
                    if extra:
                        bottom_label.verify(extra,legs[1][1],plane,payload,nearby)
        for name, area in areas.items():
            all_points = np.vstack([others, *(a.obstacles for k, a in areas.items() if k != name),
                                    *(p for k, group in self.reserved.items() if k != name for p in group)])
            scene = Area(area.config, np.vstack([area.obstacles, *self.reserved[name]]))
            routes[name] = plan_transfer(planner, name, scene, plane, payload, all_points,
                                         self.start, self.front, display, legs, extra, cargo)
        previews = [(k, r.display) for k, r in routes.items()]
        if destination(code) == ORIGINAL:
            previews.append((ORIGINAL, display))
        for index, (name, preview) in enumerate(previews, 1):
            self.pub.publish(preview)
            prefix = '바닥면 검사 후 ' if extra else ''
            branch = {BUFFER:'취급주의', BOX:'일반·중량', ORIGINAL:'미확인·불일치'}[name]
            approve(self.confirm, f'물체 {number} ({index}/{len(previews)}) {prefix}{branch} → {name}. '
                    '모든 후보 승인 후 한 경로만 실행합니다. 남은 물체와 목적지 상태를 유지하세요.')

        def dispatch(result, held):
            label = code if result is None else result['code']
            name = destination(label)
            print(f'물체 {number} | {label} → {name}', flush=True)
            if name == ORIGINAL:
                return False
            route = routes[name]
            if cargo is not None:
                from project_run import verify_grip
                start_pose = bottom_label.transfer_prefix(extra)[-1][1] if extra else legs[2][1]
                verify_grip(dict(cargo,id=number,alignment=estimate,transfer_start=start_pose),
                            self,send,held)
            deliver(route, self.motion, send, held)
            self.reserved[name].append(route.placed)
            if name == BUFFER:
                self.buffer = None
            return True
        return dispatch

