"""Shared checked front return for the scan and UI."""
import json
import time
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def open_mesh():
    """AG95 and camera surfaces in flange-local millimetres, at full opening."""
    from grasp_inspection import LINKS, model
    from tilt_geometry import parts
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    geometry = parts(0, source=lambda name: np.asarray(model(name)[0].vertices))
    for name, points in zip(LINKS, geometry, strict=True):
        scene.add_triangles(np.float32(points), np.uint32(model(name)[0].triangles))
    from loading_collision import wrist_camera
    from scipy.spatial import ConvexHull
    camera = wrist_camera()
    scene.add_triangles(np.float32(camera), np.uint32(ConvexHull(camera).simplices))
    return scene


@lru_cache(maxsize=4)
def arm_mesh(name):
    import open3d as o3d
    from tilt_geometry import DESCRIPTION

    mesh = o3d.io.read_triangle_mesh(str(DESCRIPTION/'meshes/fairino5_v6'/f'{name}_link.STL'))
    if not mesh.has_triangles():
        raise ValueError(f'정면 복귀 로봇 모델 누락 | {name}')
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(np.float32(mesh.vertices)*1000, np.uint32(mesh.triangles))
    return scene


def robot_surfaces(joints):
    from tilt_rviz import link_poses, flange
    poses = list(link_poses(joints))
    for name, pose in zip(('forearm', 'wrist1', 'wrist2', 'wrist3'), poses[2:], strict=True):
        yield pose, arm_mesh(name)
    yield flange(joints), open_mesh()


def robot_range(origin, directions, surfaces):
    """First visible robot surface along each worktable ray, in base-frame mm."""
    result = np.full(len(directions), np.inf)
    rays = np.empty((len(directions), 6), np.float32)
    for pose, scene in surfaces:
        rays[:, :3] = (origin - pose[:3, 3]*1000) @ pose[:3, :3]
        rays[:, 3:] = directions @ pose[:3, :3]
        hit = scene.cast_rays(rays)['t_hit'].numpy()
        np.minimum(result, hit, out=result)
    return result


def external_points(points, origin, surfaces):
    """Separate visible self returns even when a block shares their XY component."""
    if len(points) < 100:
        return points
    delta = points-origin
    distance = np.linalg.norm(delta, axis=1)
    predicted = robot_range(origin, delta/distance[:, None], surfaces)
    error = np.abs(predicted-distance)
    matched = error <= 6
    if matched.sum() < 100 or np.median(error[matched]) > 3:
        return points
    from scipy.spatial import cKDTree
    hits = points[matched]
    # Isolated coincidences are not sufficient evidence of robot geometry.
    matched[matched] = cKDTree(hits).query(hits, k=[5])[0][:, 0] <= 10
    if matched.sum() < 100:
        return points
    print(f'정면 복귀 | 로봇 표면 일치 {matched.sum()}점, 외부 관측 {(~matched).sum()}점', flush=True)
    return points[~matched]


def recorded_solids():
    from loading_collision import Solid
    from packing import ROOT

    path = ROOT/'result/packing.json'
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    return [Solid(row, np.asarray(data['areas'][row['zone']]['plane'])) for row in data['rows']]


def local_height_limits(groups):
    """Base-frame mm. Keep the full object footprint even when only its rim is visible."""
    return [(g[:, :2].min(0)-10, g[:, :2].max(0)+10, np.percentile(g[:, 2], 99)+45)
            for g in groups if len(g)]


def check_open_path(q, minimum_z, *, plane=None, obstacles=None, motion=None, fk=None,
                    limits=(), solids=()):
    """Check the open AG95 envelope along each segment, including both ends."""
    from pick_one import fk_pose, pose_check, require
    from tilt_geometry import clearance, parts
    from tilt_rviz import flange

    import loading_collision as collision

    pieces = list(parts(0))
    model = collision.tool_model(pieces)
    tree = collision.camera_tree(obstacles) if obstacles is not None else None
    previous = None
    vertices = np.vstack(pieces)
    # Remove only the nominal 220 mm vertical reach from the flange budget.
    # The actual downward extent comes from the rotated open gripper mesh.
    required_mm = (minimum_z - .220) * 1000
    require(np.isfinite(required_mm) and np.isfinite(q).all(), '경로 높이 입력 오류')
    lowest = np.inf
    floor_gap = obstacle_gap = np.inf
    last_fk = None
    def check_local(pose):
        if not limits:
            return
        tool = vertices @ pose[:3, :3].T + pose[:3, 3]*1000
        lo, hi = tool.min(0), tool.max(0)
        for left, right, required in limits:
            if np.all(hi[:2] >= left) and np.all(lo[:2] <= right):
                require(lo[2] >= required,
                        f'정면 복귀 경로 위 물체 | 그리퍼 Z {lo[2]:.1f} mm, 필요 {required:.1f} mm')

    for i, end in enumerate(q):
        start = q[i-1] if i else end
        steps = max(1, int(np.ceil(np.max(abs(end-start))/.01)))
        for joints in np.linspace(start, end, steps+1)[1:]:
            pose = flange(joints)
            if motion is not None:
                require(not motion.stop.is_set(), '중단 요청')
                if last_fk is None or i == len(q)-1 or np.max(abs(last_fk-joints)) >= .04:
                    measured = fk_pose(motion, fk, joints)
                    pose_check(measured, pose)
                    check_local(measured)
                    last_fk = joints
                    lowest = min(lowest, measured[2, 3]*1000 + np.min(vertices @ measured[2, :3]))
            bottom = pose[2, 3]*1000 + np.min(vertices @ pose[2, :3])
            lowest = min(lowest, bottom)
            require(np.isfinite(bottom) and lowest >= required_mm,
                    f'그리퍼 높이 부족 | 최저점 Z {lowest:.1f} mm, 필요 {required_mm:.1f} mm')
            collision.check_pose('정면 복귀', pose, solids, model, tree=tree, previous=previous)
            check_local(pose)
            previous = pose
            if plane is not None:
                floor, gap = clearance(pose, plane, obstacles, pieces)
                require(floor >= 10 and gap >= 10,
                        f'정면 복귀 여유 부족 | 바닥 {floor:.1f} mm, 주변 {gap:.1f} mm')
                floor_gap = min(floor_gap, floor)
                obstacle_gap = min(obstacle_gap, gap)
    return lowest, floor_gap, obstacle_gap


def plan_home(m, camera, pub, config, start, target, *, fine=False, scan_speed=False):
    import scanning as sc
    from pick_one import require, segment
    from tilt_rviz import flange

    fk = m.node.create_client(sc.GetPositionFK, '/compute_fk')
    require(all(c.wait_for_service(timeout_sec=4.) for c in (m.plan, fk)), 'MoveIt 서비스 없음')
    req = sc.scan_request(start, target, slow=fine or not scan_speed)
    for c in req.motion_plan_request.goal_constraints[0].joint_constraints:
        c.tolerance_above = c.tolerance_below = .0002
    res = m.wait(m.plan.call_async(req), 10.).motion_plan_response
    require(res.error_code.val == 1, '정면 경로 계획 실패')
    jt = res.trajectory.joint_trajectory
    require(sorted(jt.joint_names) == sorted(sc.JOINTS) and len(jt.points) >= 2
            and not res.trajectory.multi_dof_joint_trajectory.points, '관절 경로 오류')
    q = np.array([p.positions for p in jt.points])[:, [jt.joint_names.index(n) for n in sc.JOINTS]]
    require(np.max(abs(q[-1]-target)) < .001 and np.max(abs(q[0]-start)) < .001
            and np.all(q >= np.minimum(start, target)-.017)
            and np.all(q <= np.maximum(start, target)+.017)
            and np.max(abs(np.diff(q, axis=0))) < .04, '정면 경로 이탈')
    if fine:
        require(np.max(abs(q-start)) <= .01 and np.max(abs(q[-1]-target)) < .0005,
                '정면 미세 조정 경로 이탈')
        require(all(np.linalg.norm(flange(row)[:3, 3]-flange(start)[:3, 3]) <= .008
                    for row in q), '정면 미세 조정 이동 범위 초과')

    surfaces = tuple(robot_surfaces(start))

    def verify():
        frames = []
        clock = m.node.get_clock()
        stamp = clock.now().nanoseconds
        limit = time.monotonic()+5
        while len(frames) < sc.DEPTH_FRAMES:
            require(time.monotonic() < limit and not m.stop.is_set(), '작업대 깊이 수집 중단')
            pair = camera.read()
            if pair is None or camera.stamp_ns <= stamp:
                time.sleep(.01)
                continue
            stamp = camera.stamp_ns
            frames.append(pair[1])
        require(abs(clock.now().nanoseconds-stamp) < 500000000, '작업대 깊이 수신 지연')
        depth = sc.median_depth(frames)
        require(np.count_nonzero(depth) >= depth.size*.1, '작업대 유효 깊이 부족')
        pts, objs = segment(camera, depth, config)
        groups = [external_points(pts[o.pixels]*1000, camera.origin*1000, surfaces) for o in objs]
        for i, group in enumerate(groups):
            if len(group):
                print(f'정면 복귀 | 관측 {i+1} | {len(group)}점, 상단 Z '
                      f'{np.percentile(group[:, 2], 99):.1f} mm', flush=True)
        obs = np.vstack([np.empty((0, 3)), *groups])
        # Keep the original 105 mm minimum tip Z. Apply the additional
        # 45 mm overflight requirement only above nearby worktable objects.
        try:
            lowest, floor, gap = check_open_path(
                q, .325, plane=np.array(config['plane']), obstacles=obs, motion=m, fk=fk,
                limits=local_height_limits(groups), solids=recorded_solids())
        except ValueError as exc:
            from packing import ROOT
            path = ROOT/'result/last_home_blocked.npz'
            try:
                path.parent.mkdir(exist_ok=True)
                np.savez_compressed(path, depth_m=depth, start_rad=start, path_rad=q,
                                    stamp_ns=stamp, origin_m=camera.origin, rays=camera.rays,
                                    plane=config['plane'], vertices_m=config['vertices_m'],
                                    obstacles_mm=obs, reason=str(exc))
                print(f'정면 복귀 중단 자료 저장 | {path}', flush=True)
            except OSError as err:
                print(f'정면 복귀 자료 저장 실패 | {err}', flush=True)
            raise
        print(f'정면 경로 | 그리퍼 최저점 Z {lowest:.1f} mm, 바닥 여유 {floor:.1f} mm, '
              f'주변 여유 {gap:.1f} mm (최대 표시 100 mm)', flush=True)

    verify()
    display = sc.DisplayTrajectory()
    display.trajectory_start.joint_state.name = sc.JOINTS
    display.trajectory_start.joint_state.position = start.tolist()
    display.trajectory.append(res.trajectory)
    if pub is not None:
        pub.publish(display)
    return res.trajectory, verify
