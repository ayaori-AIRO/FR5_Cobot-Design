"""Shared checked front return for the scan and UI."""
import time
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def open_mesh():
    """AG95 triangle surfaces in flange-local millimetres, at full opening."""
    from grasp_inspection import LINKS, model
    from tilt_geometry import parts
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    geometry = parts(0, source=lambda name: np.asarray(model(name)[0].vertices))
    for name, points in zip(LINKS, geometry, strict=True):
        scene.add_triangles(np.float32(points), np.uint32(model(name)[0].triangles))
    return scene


def external_points(points, pose):
    """Only remove a separated upper layer supported by the open tool mesh."""
    from tilt_geometry import parts
    if len(points) < 100:
        return points
    bottom = pose[2, 3]*1000 + min(np.min(p @ pose[2, :3]) for p in parts(0))
    upper = points[:, 2] >= bottom-10
    below = points[~upper]
    if upper.sum() < 100 or not len(below) or bottom-below[:, 2].max() < 45:
        return points
    local = (points[upper]-pose[:3, 3]*1000) @ pose[:3, :3]
    distances = open_mesh().compute_distance(np.float32(local)).numpy()
    # Never discard an isolated nearby point or a layer with unexplained geometry.
    if not (np.max(distances) <= 10 and np.percentile(distances, 95) <= 6
            and np.median(distances) <= 3):
        return points
    print(f'정면 복귀 | 열린 AG95 표면 일치 {len(local)}점, 외부 관측 {len(below)}점', flush=True)
    return below


def check_open_path(q, minimum_z, *, plane=None, obstacles=None, motion=None, fk=None):
    """Check the open AG95 envelope along each segment, including both ends."""
    from pick_one import fk_pose, pose_check, require
    from tilt_geometry import clearance, parts
    from tilt_rviz import flange

    pieces = list(parts(0))
    vertices = np.vstack(pieces)
    # Remove only the nominal 220 mm vertical reach from the flange budget.
    # The actual downward extent comes from the rotated open gripper mesh.
    required_mm = (minimum_z - .220) * 1000
    require(np.isfinite(required_mm) and np.isfinite(q).all(), '경로 높이 입력 오류')
    lowest = np.inf
    floor_gap = obstacle_gap = np.inf
    last_fk = None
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
                    last_fk = joints
                    lowest = min(lowest, measured[2, 3]*1000 + np.min(vertices @ measured[2, :3]))
            bottom = pose[2, 3]*1000 + np.min(vertices @ pose[2, :3])
            lowest = min(lowest, bottom)
            require(np.isfinite(bottom) and lowest >= required_mm,
                    f'그리퍼 높이 부족 | 최저점 Z {lowest:.1f} mm, 필요 {required_mm:.1f} mm')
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
        groups = [external_points(pts[o.pixels]*1000, flange(start)) for o in objs]
        obs = np.vstack([np.empty((0, 3)), *groups])
        highest = max((np.percentile(group[:, 2], 99) for group in groups), default=0.)
        minimum = max(.32, highest/1000+.26)+.005
        lowest, floor, gap = check_open_path(q, minimum, plane=np.array(config['plane']),
                                             obstacles=obs, motion=m, fk=fk)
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
