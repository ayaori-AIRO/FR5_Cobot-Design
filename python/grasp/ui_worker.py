"""Isolated Qt worker. Only a matching response to a pending request permits motion."""
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
from threading import Event, Thread
import time


def event(kind, value):
    print('@FR5 ' + json.dumps([kind, str(value)], ensure_ascii=False), flush=True)


class Control:
    def __init__(self):
        self.stop = Event()
        self.approved = Event()
        self.token = None

    def listen(self):
        with os.fdopen(os.dup(0), 'r') as pipe:
            for line in pipe:
                if self.token and line.strip() == self.token:
                    self.approved.set()
                else:
                    break
        self.stop.set()

    def confirm(self, prompt):
        self.approved.clear()
        self.token = secrets.token_hex(16)
        event('confirm', self.token)
        while not self.stop.is_set():
            if self.approved.wait(.1):
                self.token = None
                return 'A'
        raise ValueError('작업 취소')


def save_scene(items, path, bounds=None):
    """Pack real vertex data for Qt without loading Open3D or ROS in its event loop."""
    import numpy as np
    import open3d as o3d
    from collections import defaultdict

    arrays = defaultdict(list)
    offset = 0
    for item in items:
        if isinstance(item, o3d.geometry.TriangleMesh):
            if not item.has_vertex_normals():
                item.compute_vertex_normals()
            xyz = np.asarray(item.vertices)
            arrays['mesh'].append(xyz)
            arrays['mesh_rgb'].append(np.asarray(item.vertex_colors))
            arrays['normals'].append(np.asarray(item.vertex_normals))
            arrays['indices'].append(np.asarray(item.triangles).reshape(-1)+offset)
            offset += len(xyz)
        elif isinstance(item, o3d.geometry.LineSet):
            ends = np.asarray(item.lines).reshape(-1)
            arrays['lines'].append(np.asarray(item.points)[ends])
            colors = (np.repeat(np.asarray(item.colors), 2, axis=0) if item.has_colors()
                      else np.tile([.35, .92, 1.], (len(ends), 1)))
            arrays['lines_rgb'].append(colors)
        elif isinstance(item, o3d.geometry.PointCloud):
            arrays['points'].append(np.asarray(item.points))
            arrays['points_rgb'].append(np.asarray(item.colors))
    packed = {key: np.concatenate(values).astype(np.uint32 if key == 'indices' else np.float32)
              for key, values in arrays.items()}
    if bounds is None:
        points = np.vstack([packed[k] for k in ('points', 'mesh', 'lines') if k in packed])
        bounds = points.min(axis=0), points.max(axis=0)
    center = (bounds[0]+bounds[1])/2
    radius = max(.001, np.linalg.norm(bounds[1]-center))
    np.savez(path, center=center, radius=radius, **packed)


def render(folder, output):
    import numpy as np
    import open3d as o3d
    import reconstruction as rec
    from grasp_inspection import Inspector

    event('stage', 2)
    groups = rec.reconstruct(folder, on_planning=lambda: event('stage', 3))
    if len(groups) != 4:
        raise ValueError('촬영 미완료. 5개 시점이 필요합니다.')
    groups[2][0].paint_uniform_color([.64, .77, .85])
    layers = [item for group in groups for item in group]
    bounds = (np.min([item.get_min_bound() for item in layers], axis=0),
              np.max([item.get_max_bound() for item in layers], axis=0))

    def pages():
        yield from groups
        shapes = rec.load_shapes(folder)
        try:
            inspector = Inspector(folder, shapes)
        except ValueError as exc:
            print(exc)
            return
        for number in inspector.options:
            inspector.select(number, 0)
            event('object', f'{number} · {inspector.title}')
            yield inspector.render()

    viewer = o3d.visualization.Visualizer()
    if not viewer.create_window('FR5', 1440, 900, visible=False):
        raise RuntimeError('Open3D 렌더링 실패. 그래픽 세션을 확인하세요.')
    try:
        opt = viewer.get_render_option()
        opt.background_color = np.array([.10, .12, .15])
        opt.mesh_show_back_face = True
        opt.point_size = 4
        for index, group in enumerate(pages()):
            group = list(group)
            save_scene(group, output / f'{index}.npz', bounds if index < 4 else None)
            viewer.clear_geometries()
            for item in group:
                if not viewer.add_geometry(item):
                    raise ValueError('3D 형상을 표시할 수 없습니다.')
            control = viewer.get_view_control()
            control.set_front([1., -.25, .65])
            control.set_up([0., 0., 1.])
            control.set_zoom(.48 if index < 4 else .68)
            viewer.poll_events()
            viewer.update_renderer()
            path = output / f'{index}.png'
            viewer.capture_screen_image(str(path), do_render=True)
            if not path.is_file():
                raise RuntimeError('결과 이미지 저장 실패')
            event('image', index)
    finally:
        viewer.destroy_window()


def plan_home(m, camera, pub, config, start, target):
    import numpy as np
    import scanning as sc
    from pick_one import require, segment
    from tilt_geometry import clearance, parts
    from tilt_rviz import flange

    fk = m.node.create_client(sc.GetPositionFK, '/compute_fk')
    require(all(c.wait_for_service(timeout_sec=4.) for c in (m.plan, fk)), 'MoveIt 서비스 없음')
    req = sc.scan_request(start, target, slow=True)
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
    pieces = list(parts(0))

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
        pts, objs = segment(camera, sc.median_depth(frames), config)
        obs = np.vstack([np.empty((0, 3)), *(pts[o.pixels] for o in objs)])*1000
        minimum = max(.32, max([0]+[np.percentile(pts[o.pixels][:, 2], 99) for o in objs])+.26)+.005
        sc.check_height(m, fk, q, minimum)
        gaps = [clearance(flange(row), np.array(config['plane']), obs, pieces) for row in q]
        require(np.min(gaps) >= 10, '정면 복귀 여유 부족')

    verify()
    display = sc.DisplayTrajectory()
    display.trajectory_start.joint_state.name = sc.JOINTS
    display.trajectory_start.joint_state.position = start.tolist()
    display.trajectory.append(res.trajectory)
    pub.publish(display)
    return res.trajectory, verify


def return_home(control):
    import numpy as np
    import scanning as sc
    from pick_one import (RemoteCmdInterface, command, opening, gripper_state,
                          pose_check, wait_arrival, require)
    from tilt_rviz import flange

    sc.rclpy.init(args=[])
    node = sc.rclpy.create_node('fr5_ui_motion')
    fb = sc.FlangeFeedback(node.get_clock(), use_rpc=True)
    motion = sc.ScanReplay(node, fb)
    motion.stop = control.stop
    fixed = sc.Camera(node, depth_only=True, queue_size=sc.DEPTH_FRAMES)
    pub = node.create_publisher(sc.DisplayTrajectory, '/display_planned_path', 1)
    client = node.create_client(RemoteCmdInterface, '/fairino_remote_command_service')
    worker = Thread(target=sc.rclpy.spin, args=(node,), daemon=True)
    worker.start()
    try:
        ref = json.loads(sc.REFERENCE.read_text())
        target = np.array(ref['joints_rad'])
        front = np.array(ref['base_T_flange'])
        limit = time.monotonic()+8
        while fixed.signature is None:
            require(time.monotonic() < limit and not motion.stop.is_set(), '카메라 정렬 깊이 입력을 확인하세요.')
            fixed.read(latest=True)
            time.sleep(.04)
        config = sc.workspace.load(fixed)
        require(config, 'main.py에서 작업 영역을 등록하세요.')
        require(client.wait_for_service(timeout_sec=4.), '그리퍼 서비스 없음')
        start = motion.measured()

        def ready():
            def send(txt):
                return command(motion, client, txt)
            require(opening(send) >= 98 and gripper_state(send) == 1, 'AG95 완전 열림 필요')
            require(np.max(abs(motion.measured()-start)) < .001, '시작 자세 변경')
            pose_check(fb.at_rest(node.get_clock().now().nanoseconds)[0], flange(start))
            require(pub.get_subscription_count() > 0, 'RViz 경로 표시를 켜주세요.')

        ready()
        if np.max(abs(start-target)) < .0005:
            print('이미 정면 자세입니다.')
            return
        trajectory, verify = plan_home(motion, fixed, pub, config, start, target)
        require(control.confirm('home') == 'A', '정면 복귀 취소')
        verify()
        ready()
        require(not motion.stop.is_set(), '중단 요청')
        motion.execute_checked(trajectory)
        time.sleep(.8)
        wait_arrival(motion, front)
        require(np.max(abs(motion.measured()-target)) < .005, '정면 도착 오차 확인 필요')
    finally:
        motion.stop.set()
        fb.stop.set()
        sc.rclpy.try_shutdown()
        worker.join(timeout=2)
        node.destroy_node()


def run_scan(control):
    import scanning as sc
    sc.rclpy.init(args=[])
    node = sc.rclpy.create_node('worktable_scan')
    feedback = sc.FlangeFeedback(node.get_clock(), use_rpc=True)
    try:
        return sc.run(node, feedback, control=control)
    finally:
        feedback.stop.set()
        node.destroy_node()
        sc.rclpy.try_shutdown()


def review_copy(folder, output):
    import reconstruction as rec
    event('review_folder', folder)
    with tempfile.TemporaryDirectory() as temp:
        for filename in ['workspace.json', *(name+'.npz' for name in rec.VIEWS)]:
            shutil.copyfile(folder/filename, Path(temp)/filename)
        render(Path(temp), output)


def main(action, output, source):
    import reconstruction as rec
    if action == 'review':
        review_copy(Path(source) if source else rec.latest(), output)
        return
    control = Control()
    Thread(target=control.listen, daemon=True).start()
    if action == 'execute':
        import pick_one
        pick_one.main(['--all', '--execute'], expected_folder=Path(source),
                      confirm=control.confirm, stop=control.stop)
    elif action == 'home':
        return_home(control)
    elif action == 'scan':
        from scanning import ReturnUnverified
        try:
            folder = run_scan(control)
        except ReturnUnverified as exc:
            if rec.missing_views(exc.folder):
                raise
            event('review_only', str(exc))
            review_copy(exc.folder, output)
            return
        event('folder', folder)
        render(folder, output)
    else:
        raise ValueError('지원하지 않는 작업')


if __name__ == '__main__':
    try:
        main(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
    except Exception as exc:
        event('error', str(exc))
        sys.exit(1)
