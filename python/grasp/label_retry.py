"""Conditional wrist label views. These frames never enter geometry or grasp planning."""
import json
import time

import numpy as np

# Captured on this FR5, joint order J1..J6. Base +Y is the operator's left
# when looking from the base along +X.
POSES = {
    'label_right': [-31.367, -131.261, -48.639, -114.530, 137.266, 2.794],
    'label_left': [34.732, -142.509, -35.463, -130.909, 53.857, 2.673],
}
SIDES = {'label_right': '오른쪽', 'label_left': '왼쪽'}


def needed(rows, centers):
    requests = {}
    for row, center in zip(rows, centers, strict=True):
        if row['code'] != 'unknown':
            continue
        name = 'label_right' if center[1] < 0 else 'label_left'
        requests.setdefault(name, []).append(row['id'])
    return {name: requests[name] for name in POSES if name in requests}


def initial_labels(folder, config):
    from reconstruction import VIEWS, match, read_view
    from scan_labels import detector, earlier_colors, inspect_labels
    frames = {}
    for name in VIEWS:
        points, objects, rgb, *_ = read_view(folder, name, config)
        if name == 'worktable':
            centers = np.asarray([obj.center for obj in objects])
            if not len(centers):
                raise ValueError('재검사 기준 물체 없음')
        matched, _, _ = match(centers, objects)
        frames[name] = points, matched, rgb
    rows = inspect_labels(frames, centers, detector(), earlier_colors(folder))
    return needed(rows, centers)


def view_names(name):
    return (name, name+'_2', name+'_3')


def merge_views(folder, rows, centers, model):
    from reconstruction import match, read_view
    from scan_labels import inspect_labels, verdict
    for name, numbers in needed(rows, centers).items():
        if not (folder/f'{name}.npz').is_file():
            continue
        config = json.loads((folder/'workspace.json').read_text())
        hits = {number: [] for number in numbers}
        for view in view_names(name):
            if not (folder/f'{view}.npz').is_file():
                continue
            points, objects, rgb, *_ = read_view(folder, view, config)
            matched, _, _ = match(centers, objects)
            extra = inspect_labels({name: (points, matched, rgb)}, centers, model)
            for number in numbers:
                hits[number].extend(extra[number-1]['hits'])
        for number in numbers:
            row = rows[number-1]
            row['retry_view'] = name
            row['code'] = verdict(hits[number])
            row['hits'] = sorted(hits[number], key=lambda h: h['similarity'], reverse=True)
            print(f"물체 {number} | {SIDES[name]} 라벨 재검사 결과 {row['code']}", flush=True)


def checked_path(trajectory, start, goal, scene, stop=None):
    from scanning import JOINTS
    jt = trajectory.joint_trajectory
    if (sorted(jt.joint_names) != sorted(JOINTS) or len(jt.points) < 2
            or trajectory.multi_dof_joint_trajectory.points):
        raise ValueError('라벨 재촬영 관절 경로 오류')
    q = np.array([p.positions for p in jt.points])[:, [jt.joint_names.index(n) for n in JOINTS]]
    if (not np.isfinite(q).all() or np.max(abs(q[0]-start)) > .001
            or np.max(abs(q[-1]-goal)) > .001 or np.max(abs(np.diff(q, axis=0))) > .04
            or np.any(q < np.minimum(start, goal)-.017) or np.any(q > np.maximum(start, goal)+.017)):
        raise ValueError('라벨 재촬영 경로 이탈')
    return scene.check(q, stop)


def saved_scene(folder, config):
    from reconstruction import _read_view
    from label_clearance import LabelScene
    points, objects, *_ = _read_view(folder, 'worktable', config)
    return LabelScene(points, objects, config['plane'])


def plan_route(motion, waypoints, scene):
    from scanning import scan_request
    legs = []
    minima = np.full(3, np.inf)
    for start, goal in zip(waypoints, waypoints[1:]):
        if motion.stop.is_set():
            raise ValueError('중단 요청')
        request = scan_request(start, goal, slow=True)
        for c in request.motion_plan_request.goal_constraints[0].joint_constraints:
            c.tolerance_above = c.tolerance_below = .0002
        reply = motion.wait(motion.plan.call_async(request), 10.).motion_plan_response
        if reply.error_code.val != 1:
            raise ValueError(f'경로 계획 실패 {reply.error_code.val}')
        distances = checked_path(reply.trajectory, start, goal, scene, motion.stop)
        minima = np.minimum(minima, distances)
        legs.append((start, goal, reply.trajectory))
    return legs, minima


def candidates(motion, client, front, target, side):
    from scanning import inverse_kinematics
    from pick_one import pose_check
    from tilt_rviz import flange
    yield '지정 자세 직행', [front, target]
    raised = []
    for height in (30, 60):
        if motion.stop.is_set():
            raise ValueError('중단 요청')
        pose = flange(target).copy()
        pose[2, 3] += height/1000
        try:
            q = inverse_kinematics(motion, client, target, pose)
            pose_check(flange(q), pose)
            if np.max(abs(q-target)) > .35:
                raise ValueError('경유 자세 관절 변화 초과')
        except (ValueError, TimeoutError) as exc:
            if motion.stop.is_set():
                raise
            print(f'{side} +{height} mm 후보 제외 | {exc}', flush=True)
            continue
        raised.append((height, q))
        yield f'+{height} mm 경유 후 지정 자세', [front, q, target]
    for height, q in raised:
        yield f'+{height} mm 높여 촬영', [front, q]


def preview_routes(motion, display, front, scene, client):
    routes = {}
    for name, angles in POSES.items():
        side = SIDES[name]
        for caption, path in candidates(motion, client, front, np.deg2rad(angles), side):
            try:
                scene.check([path[-1]], motion.stop)
                outbound, out_min = plan_route(motion, path, scene)
                inbound, in_min = plan_route(motion, path[::-1], scene)
            except (ValueError, TimeoutError) as exc:
                if motion.stop.is_set():
                    raise
                print(f'{side} {caption} 제외 | {exc}', flush=True)
                continue
            _, floor, gap = np.minimum(out_min, in_min)
            display.trajectory.extend(tr for _, _, tr in outbound + inbound)
            routes[name] = path[-1], outbound, inbound
            print(f'{side} 라벨 미확인 시 추가 왕복 | {caption} | 최소 여유 '
                  f'물체 {gap:.1f} mm, 바닥 {floor:.1f} mm | RViz 경로 포함', flush=True)
            break
        else:
            print(f'{side} 라벨 추가 경로 없음 | 추가 이동 생략', flush=True)
    return routes


def follow(motion, legs, ready):
    from pick_one import pose_check
    from tilt_rviz import flange
    from scanning import stationary_pose
    for index, (_, goal, trajectory) in enumerate(legs):
        if motion.stop.is_set():
            raise ValueError('중단 요청')
        ready(motion.measured())
        motion.execute_checked(trajectory)
        time.sleep(.5)
        if index + 1 < len(legs):
            actual, joints = stationary_pose(motion)
            pose_check(actual, flange(goal))
            if not np.allclose(joints, goal, atol=.005, rtol=0):
                raise ValueError('라벨 경유 자세 도착 오차')


def capture_labels(folder, name, motion, camera, target):
    from scanning import capture, save_view, wrist_transform, CameraTimeout, ImageFeedbackTimeout
    from pick_one import pose_check
    from tilt_rviz import flange
    for index, view in enumerate(view_names(name)):
        for attempt in range(2):
            if motion.stop.is_set():
                raise ValueError('중단 요청')
            after = motion.node.get_clock().now().nanoseconds
            try:
                sample = capture(camera, motion.feedback, after, target, motion.stop, label_view=True)
            except (CameraTimeout, ImageFeedbackTimeout) as exc:
                if motion.stop.is_set():
                    raise ValueError('중단 요청') from exc
                reason = '영상·FR5 시각 일치 실패' if isinstance(exc, ImageFeedbackTimeout) else '카메라 수신 지연'
                if attempt or index:
                    status = f'{index}장 사용' if index else '라벨 미확인 유지'
                    print(f'{SIDES[name]} {reason} | {status} | 복귀 전 정지 자세 재확인 | {exc}', flush=True)
                    return
                print(f'{SIDES[name]} {reason} | 이동 없이 새 영상으로 1회 재시도', flush=True)
                continue
            pose_check(sample[2], flange(target))
            save_view(folder, view, camera, sample, sample[2] @ wrist_transform())
            break


def revisit(folder, config, motion, camera, routes, ready, realign):
    from scanning import verify_return, stationary_pose
    from pick_one import pose_check
    from tilt_rviz import flange

    print('기본 5시점 라벨 확인 중', flush=True)
    requests = initial_labels(folder, config)
    if not requests:
        print('미확인 라벨 없음 | 추가 이동 생략', flush=True)
        return
    scene = saved_scene(folder, config)
    with np.load(folder/'front.npz') as data:
        front = data['base_T_flange'], data['joints_rad']
    for name, numbers in requests.items():
        if name not in routes:
            print(f'{SIDES[name]} 물체 {numbers} 미확인 유지 | 검증된 추가 경로 없음', flush=True)
            continue
        target, outbound, inbound = routes[name]
        try:
            for start, goal, tr in outbound + inbound:
                checked_path(tr, start, goal, scene, motion.stop)
        except ValueError as exc:
            if motion.stop.is_set():
                raise
            print(f'{SIDES[name]} 재촬영 생략 | 저장된 작업대 재검사 실패 | {exc}', flush=True)
            continue
        print(f'{SIDES[name]} 미확인 물체 {numbers} | 라벨 추가 촬영', flush=True)
        if motion.stop.is_set():
            raise ValueError('중단 요청')
        stage = '출발 전 정면 확인'
        try:
            verify_return(motion, front, None)
            stage = '촬영 자세 이동'
            follow(motion, outbound, ready)
            stage = '도착 자세 확인'
            ready(motion.measured())
            pose_check(stationary_pose(motion)[0], flange(target))
            stage = '정지 촬영 및 저장'
            capture_labels(folder, name, motion, camera, target)
            stage = '복귀 전 자세 확인'
            # Image sync failure never authorizes a move. Independently measure
            # the start of the approved return path, even when no image was saved.
            pose, joints = stationary_pose(motion)
            pose_check(pose, flange(target))
            if not np.allclose(joints, target, atol=.01, rtol=0):
                raise ValueError('복귀 시작 관절 자세 불일치')
            stage = '정면 복귀'
            follow(motion, inbound, ready)
            stage = '정면 복귀 확인'
            verify_return(motion, front, realign)
        except (ValueError, TimeoutError, RuntimeError, OSError) as exc:
            raise ValueError(f'{SIDES[name]} {stage} | {exc}') from exc
