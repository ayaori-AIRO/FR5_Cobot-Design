"""Descend vertically to a nominal 30 mm fingertip clearance over a bare FR5 worktable."""
import argparse
import json
import time
from tempfile import NamedTemporaryFile
from pathlib import Path
from threading import Thread

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import CollisionObject, DisplayTrajectory, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath, GetPositionFK
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rclpy.signals import SignalHandlerOptions
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points
from shape_msgs.msg import SolidPrimitive
from tf2_ros import Buffer, TransformListener

from calibration.eye_in_hand.handeye_motion import JOINTS, Replay
from calibration.eye_in_hand.wrist_handeye import FlangeFeedback

BASE = 'base_link'
FLANGE = 'fairino_flange'
TIP_LINK = 'wrist3_link'
JAW = 'ag95_left_outer_knuckle_joint'
CLEARANCE = .030
TABLETOP_Z = -.015  # base_link is on the 15 mm mounting plate
CALIBRATION = Path(__file__).parent / 'calibration/eye_in_hand/result/result.json'


def matrix(buffer, parent, child, stamp):
    tf = buffer.lookup_transform(parent, child, stamp, Duration(seconds=.6)).transform
    p, q = tf.translation, tf.rotation
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    m[:3, 3] = [p.x, p.y, p.z]
    return m


def apply(m, points):
    return points @ m[:3, :3].T + m[:3, 3]


def finger_vertices():
    folder = Path(get_package_share_directory('fairino_description')) / 'meshes/dh_ag95/visual'
    faces = np.dtype([('normal', '<f4', 3), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    meshes = [np.fromfile(folder / name, dtype=faces, offset=84)['vertices'].reshape(-1, 3)
              for name in ('finger.stl', 'finger_pad.stl')]
    # Both visual origins in ag95.xacro are expressed relative to the finger joint.
    return np.unique(np.vstack(meshes), axis=0) * .001 + [-.091673, .00875, -.098336]


class SparseTableError(ValueError):
    """A fresh frame may have better depth coverage."""


def measure_surface(points, fingers):
    xy = fingers[:, :2]
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    region = points[np.all(np.abs(points[:, :2] - center) < .15, axis=1)]
    # Give each occupied XY cell one vote, irrespective of pixel density.
    # A broad elevated surface is measurable even when the CAD datum differs.
    cells = np.floor((region[:, :2] - center) / .02).astype(int)
    _, labels, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    ordered = region[np.argsort(labels)]
    starts = np.cumsum(counts) - counts
    patches = np.array([np.median(ordered[start:start+count], axis=0)
                        for start, count in zip(starts, counts) if count >= 3])
    if len(patches) < 24:
        raise SparseTableError(f'유효 깊이점 {len(points)}, 손끝 주변 {len(region)}, '
                               f'유효 격자 {len(patches)}/24. 손끝 양쪽의 빈 상판 시야를 확인하세요.')
    median = np.median(patches[:, 2])
    support = np.abs(patches[:, 2] - median) < .006
    if np.mean(support) < .65:
        raise SparseTableError('여러 높이가 섞여 있습니다. 손끝 주변에서 빈 상판이 넓게 보이는지 확인하세요.')
    patches = patches[support]
    if len(patches) < 24 or np.linalg.matrix_rank(patches[:, :2] - center) < 2:
        raise ValueError('상판을 여러 방향에서 확인할 수 없습니다.')
    hull = ConvexHull(patches[:, :2]).equations
    if np.max(xy @ hull[:, :2].T + hull[:, 2]) > -.002:
        raise ValueError('손끝 바로 아래가 상판 측정 영역 밖입니다.')
    X = np.column_stack([patches[:, :2] - center, np.ones(len(patches))])
    coeff = np.linalg.lstsq(X, patches[:, 2], rcond=None)[0]
    if (np.linalg.norm(coeff[:2]) > np.tan(np.deg2rad(2))
            or np.std(X @ coeff - patches[:, 2]) > .003):
        raise ValueError('실측 평면이 수평에서 2도 이상 기울었거나 깊이 편차가 큽니다.')
    surface = (xy - center) @ coeff[:2] + coeff[2]
    gap = float(np.min(fingers[:, 2] - surface))
    under = region[np.all(np.abs(region[:, :2] - center) < np.ptp(xy, axis=0)/2 + .025, axis=1)]
    above = under[:, 2] - ((under[:, :2] - center) @ coeff[:2] + coeff[2])
    if np.any((above > .012) & (under[:, 2] < fingers[:, 2].min() - .008)):
        raise ValueError('손끝 아래 하강 공간에서 상판보다 높은 점을 발견했습니다.')
    return gap, center, coeff


def finger_cloud(buffer, stamp, verts):
    return np.vstack([apply(matrix(buffer, FLANGE, 'ag95_' + side + '_finger', stamp), verts)
                      for side in ('left', 'right')])


def stationary_contact_sample(node, motion, latest):
    deadline = time.monotonic() + 10
    reason = 'AG95 또는 FR5 관절 피드백이 없습니다.'
    previous_ns = None
    while time.monotonic() < deadline:
        jaw = latest.get('jaw')
        if jaw is None or motion.last_state is None:
            time.sleep(.03)
            continue
        stamp, opening = jaw
        if not 0 <= opening <= .93:
            raise ValueError('AG95 개도 값이 유효하지 않습니다.')
        if abs((node.get_clock().now() - stamp).nanoseconds) > 500_000_000:
            reason = 'AG95 피드백이 오래되었습니다.'
            time.sleep(.03)
            continue
        if stamp.nanoseconds == previous_ns:
            time.sleep(.03)
            continue
        previous_ns = stamp.nanoseconds
        try:
            flange, joints = motion.feedback.at_rest(stamp.nanoseconds)
        except ValueError as exc:
            if str(exc) == 'Incomplete FR5 feedback around image':
                reason = 'FR5 자세 샘플이 정지 확인 구간에 연속으로 들어오지 않았습니다.'
            elif str(exc).startswith('No FR5 feedback near image:'):
                reason = 'FR5 자세 수신 실패: ' + str(exc).partition(': ')[2]
            else:
                raise
            continue
        ros_stamp, ros_joints = motion.last_state
        if abs(node.get_clock().now().nanoseconds * 1e-9 - ros_stamp) > .5:
            reason = 'ROS 팔 관절 피드백이 오래되었습니다.'
            continue
        if not np.isfinite(ros_joints).all() or np.max(np.abs(ros_joints - joints)) > .01:
            raise ValueError('ROS 관절값과 실측 FR5 관절값이 맞지 않습니다.')
        if abs(latest['jaw'][1] - opening) > .005:
            raise ValueError('측정 중 그리퍼 개도가 변경되었습니다.')
        return stamp, opening, flange, joints
    raise ValueError('접촉 자세 수신 시간 초과: ' + reason)


def record_contact(node, motion, buffer, latest):
    """Record an operator-established contact. This path only reads robot state."""
    verts = finger_vertices()
    input('낮은 손끝이 맨 상판에 가볍게 닿고 로봇과 그리퍼가 정지하면 Enter: ')
    stamp, opening, flange, joints = stationary_contact_sample(node, motion, latest)
    fingers = apply(flange, finger_cloud(buffer, stamp, verts))
    low = fingers[np.argmin(fingers[:, 2])]
    _, final_opening, _, final_joints = stationary_contact_sample(node, motion, latest)
    if np.max(np.abs(final_joints - joints)) > .005 or abs(final_opening - opening) > .005:
        raise ValueError('측정 중 자세 또는 개도가 변경됐습니다. 정지 후 다시 기록하세요.')
    record = dict(frame=BASE, stamp_ns=stamp.nanoseconds, physical_gap_mm=0,
                  base_T_flange=flange.tolist(), joints_rad=joints.tolist(), jaw_rad=opening,
                  modeled_lowest_fingertip_m=low.tolist(),
                  same_orientation_flange_z_for_30mm_m=float(flange[2, 3] + CLEARANCE))
    folder = Path(__file__).resolve().parent / 'calibration/table_contact/result'
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', prefix='contact_', suffix='.tmp', dir=folder, delete=False) as out:
        json.dump(record, out, indent=2, allow_nan=False)
    path = Path(out.name).with_suffix('.json')
    Path(out.name).replace(path)
    print(f'실제 손끝 간격 0 mm로 기록. 모델 손끝 Z={low[2]*1000:+.1f} mm, '
          f'플랜지 Z={flange[2, 3]*1000:.1f} mm')
    print(f'같은 위치·방향·개도에서 30 mm 위 플랜지 Z={(flange[2, 3]+CLEARANCE)*1000:.1f} mm')
    print(f'접촉 기준 저장: {path}')


def contact_distance(record, flange, opening, *, xy_limit_mm=5.):
    ref = np.asarray(record['base_T_flange'], dtype=float)
    if (record['frame'] != BASE or record['physical_gap_mm'] != 0 or ref.shape != (4, 4)
            or not np.isfinite(ref).all() or not 0 <= record['jaw_rad'] <= .93):
        raise ValueError('FR5 손끝 접촉 기준 파일을 확인하세요.')
    xy_mm = np.linalg.norm(flange[:2, 3] - ref[:2, 3]) * 1000
    angle = np.rad2deg(Rotation.from_matrix(ref[:3, :3].T @ flange[:3, :3]).magnitude())
    if xy_mm > xy_limit_mm or angle > .5 or abs(record['jaw_rad'] - opening) > .005:
        raise ValueError(f'접촉 자세와 XY·방향·개도가 달라 높이를 비교할 수 없습니다 '
                         f'(XY 차이 {xy_mm:.1f} mm / 허용 {xy_limit_mm:g} mm, 방향 차이 {angle:.2f}도, '
                         f'개도 차이 {abs(record["jaw_rad"]-opening):.3f} rad).')
    return float((flange[2, 3] - ref[2, 3]) * 1000)


def service(node, motion, kind, name, req):
    client = node.create_client(kind, name)
    if not client.wait_for_service(timeout_sec=3):
        raise ValueError(name + ' 서비스가 없습니다.')
    return motion.wait(client.call_async(req), 10)



def preview_descent(node, motion, flange, joints, opening, drop):
    target = flange.copy()
    target[2, 3] -= drop
    return preview_flange_path(node, motion, flange, joints, opening, [target])


def preview_flange_path(node, motion, flange, joints, opening, targets):
    # Use the planner's loaded robot model at the measured joint state.
    fk = GetPositionFK.Request(fk_link_names=[FLANGE, TIP_LINK])
    fk.header.frame_id = BASE
    fk.robot_state.is_diff = True
    fk.robot_state.joint_state.name = JOINTS + [JAW]
    fk.robot_state.joint_state.position = [*joints.tolist(), opening]
    response = service(node, motion, GetPositionFK, '/compute_fk', fk)
    poses = dict(zip(response.fk_link_names, response.pose_stamped))
    if response.error_code.val != 1 or any(
            link not in poses or poses[link].header.frame_id != BASE for link in fk.fk_link_names):
        raise ValueError('MoveIt 모델의 fairino_flange 및 wrist3_link를 확인하세요. '
                         '현재 FR5 작업공간의 demo.launch.py가 필요합니다.')
    ref = poses[FLANGE].pose
    xyz, q = ref.position, ref.orientation
    model_rot = Rotation.from_quat([q.x, q.y, q.z, q.w])
    delta_rot = Rotation.from_matrix(flange[:3, :3]).inv() * model_rot
    if (np.linalg.norm(flange[:3, 3] - [xyz.x, xyz.y, xyz.z]) > .003
            or delta_rot.magnitude() > .015):
        raise ValueError('MoveIt 모델의 플랜지 자세가 실측 FR5 자세와 일치하지 않습니다.')
    tip_pose = poses[TIP_LINK].pose
    v, q = tip_pose.position, tip_pose.orientation
    base_tip = np.eye(4)
    base_tip[:3, 3] = [v.x, v.y, v.z]
    base_tip[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    flange_tip = np.linalg.inv(flange) @ base_tip
    waypoints = []
    for target in targets:
        tip = target @ flange_tip
        goal = Pose()
        goal.position.x, goal.position.y, goal.position.z = tip[:3, 3].tolist()
        q = Rotation.from_matrix(tip[:3, :3]).as_quat().tolist()
        goal.orientation.x, goal.orientation.y, goal.orientation.z, goal.orientation.w = q
        waypoints.append(goal)
    req = GetCartesianPath.Request(group_name='fairino5_v6_group', link_name=TIP_LINK, waypoints=waypoints,
                                   max_step=.003, avoid_collisions=True, jump_threshold=3.,
                                   max_velocity_scaling_factor=.03, max_acceleration_scaling_factor=.03)
    req.header.frame_id = BASE
    req.start_state.is_diff = True
    req.start_state.joint_state.name = JOINTS + [JAW]
    req.start_state.joint_state.position = [*joints.tolist(), opening]
    plan = service(node, motion, GetCartesianPath, '/compute_cartesian_path', req)
    jt = plan.solution.joint_trajectory
    if plan.error_code.val != 1 or plan.fraction < .999999 or len(jt.points) < 2 or set(jt.joint_names) != set(JOINTS):
        raise ValueError(f'전체 수직 경로를 생성하지 못했습니다 (fraction={plan.fraction:.3f}).')
    idx = [jt.joint_names.index(name) for name in JOINTS]
    path = np.asarray([p.positions for p in jt.points])[:, idx]
    if (not np.isfinite(path).all() or np.max(np.abs(path[0] - joints)) > .005
            or np.max(np.abs(np.diff(path, axis=0))) > .09):
        raise ValueError('계획의 시작 자세 또는 관절 변화량을 확인하세요.')
    fk.robot_state.joint_state.position = [*path[-1].tolist(), opening]
    end_fk = service(node, motion, GetPositionFK, '/compute_fk', fk)
    ends = dict(zip(end_fk.fk_link_names, end_fk.pose_stamped))
    if end_fk.error_code.val != 1 or FLANGE not in ends or ends[FLANGE].header.frame_id != BASE:
        raise ValueError('경로 끝의 플랜지 위치를 검증할 수 없습니다.')
    end = ends[FLANGE].pose
    pos, rot = end.position, end.orientation
    endpoint_error = np.linalg.norm(np.array([pos.x, pos.y, pos.z]) - targets[-1][:3, 3])
    turn = Rotation.from_matrix(targets[-1][:3, :3]).inv() * Rotation.from_quat([rot.x, rot.y, rot.z, rot.w])
    if not np.isfinite(endpoint_error) or endpoint_error > .003 or turn.magnitude() > .01:
        raise ValueError('계획된 끝 자세가 수직 하강 목표와 다릅니다.')
    # Bound speed even on MoveIt versions that ignore Cartesian scaling factors.
    times = np.array([p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in jt.points])
    dt = np.diff(times)
    if np.any(dt <= 0) or times[0] < 0:
        raise ValueError('궤적 시간 정보가 올바르지 않습니다.')
    distance = sum(np.linalg.norm(b[:3, 3]-a[:3, 3]) for a,b in zip([flange, *targets[:-1]], targets))
    scale = max(1., float(np.max(np.abs(np.diff(path, axis=0)) / dt[:, None])) / .10,
                distance / ((times[-1] - times[0]) * .02))
    for p, t in zip(jt.points, times):
        sec, ns = divmod(round(t * scale * 1e9), 1_000_000_000)
        p.time_from_start.sec, p.time_from_start.nanosec = sec, ns
        p.velocities = [v / scale for v in p.velocities]
        p.accelerations = [a / scale**2 for a in p.accelerations]
    pub = node.create_publisher(DisplayTrajectory, '/display_planned_path', 1)
    time.sleep(.3)
    pub.publish(DisplayTrajectory(trajectory_start=plan.start_state, trajectory=[plan.solution]))
    time.sleep(.2)
    return plan


def register_table_patch(node, motion, object_id, center, top_z):
    slab = CollisionObject(id=object_id, operation=CollisionObject.ADD)
    slab.header.frame_id = BASE
    slab.pose.orientation.w = 1.
    slab.pose.position.x, slab.pose.position.y = map(float, center)
    slab.pose.position.z = float(top_z - .025)
    slab.primitives = [SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[.30, .30, .05])]
    slab.primitive_poses = [Pose()]
    slab.primitive_poses[0].orientation.w = 1.
    scene = PlanningScene(is_diff=True)
    scene.robot_state.is_diff = True
    scene.world.collision_objects = [slab]
    if not service(node, motion, ApplyPlanningScene, '/apply_planning_scene', ApplyPlanningScene.Request(scene=scene)).success:
        raise ValueError('MoveIt 상판 등록 실패')


def execute_descent(motion, plan, verify_start):
    jt = plan.solution.joint_trajectory
    if not motion.execute.wait_for_server(timeout_sec=3):
        raise ValueError('MoveIt 실행 서버가 없습니다.')
    verify_start()
    handle = motion.wait(motion.execute.send_goal_async(ExecuteTrajectory.Goal(trajectory=plan.solution)), 5.)
    if not handle.accepted:
        raise ValueError('MoveIt 실행 요청이 거부되었습니다.')
    try:
        t = jt.points[-1].time_from_start
        result = motion.wait(handle.get_result_async(), t.sec + t.nanosec*1e-9 + 10.)
        if result.result.error_code.val != 1:
            raise ValueError(f'MoveIt 실행 실패 {result.result.error_code.val}')
    except BaseException:
        if rclpy.ok():
            motion.wait(handle.cancel_goal_async(), 2.)
        raise
    time.sleep(.4)


def check_contact(node, motion, latest, path, preview=False, execute=False):
    record = json.loads(path.read_text())
    stamp, opening, flange, joints = stationary_contact_sample(node, motion, latest)
    gap = contact_distance(record, flange, opening)
    print(f'접촉 기준 손끝 간격 {gap:.1f} mm, 목표 30 mm, 현재 플랜지 Z={flange[2,3]*1000:.1f} mm')
    if preview or execute:
        drop = gap * .001 - CLEARANCE
        if drop <= .001:
            print('이미 목표 간격 이내입니다.')
            return
        print(f'접촉 기준 하강량 {drop*1000:.1f} mm, 목표 플랜지 Z={(flange[2,3]-drop)*1000:.1f} mm', flush=True)
        tip = np.asarray(record['modeled_lowest_fingertip_m'], dtype=float)
        if tip.shape != (3,) or not np.isfinite(tip).all():
            raise ValueError('접촉 손끝 위치 기록을 확인하세요.')
        register_table_patch(node, motion, 'ag95_contact_table_patch', tip[:2], max(TABLETOP_Z, tip[2]))
        plan = preview_descent(node, motion, flange, joints, opening, drop)
        if execute:
            def verify_start():
                _, jaw, current, axes = stationary_contact_sample(node, motion, latest)
                if (abs(contact_distance(record, current, jaw) - gap) > 1.
                        or np.max(np.abs(axes - joints)) > .005 or abs(jaw - opening) > .005):
                    raise ValueError('계획 이후 로봇 또는 그리퍼 자세가 변경됐습니다.')
            execute_descent(motion, plan, verify_start)
            _, jaw, current, _ = stationary_contact_sample(node, motion, latest)
            final_mm = contact_distance(record, current, jaw)
            print(f'도착 후 접촉 기준 손끝 간격 {final_mm:.1f} mm')
            if abs(final_mm - CLEARANCE * 1000) > 3.:
                raise ValueError('도착 후 손끝 간격이 목표 허용차 3 mm를 벗어났습니다.')
            return
        print('RViz 접촉 기준 하강 경로 미리보기 완료.')
    print('읽기 전용 확인 완료.')


def run(node, motion, buffer, latest, execute, table_height_mm):
    calib = json.loads(CALIBRATION.read_text())
    if (calib['parent'], calib['child'], calib['units']) != (FLANGE, 'wrist_color_optical_frame', 'm'):
        raise ValueError('손목 보정 결과의 좌표계를 확인하세요.')
    verts = finger_vertices()
    def jaw():
        stamp, angle = latest['jaw']
        if abs((node.get_clock().now() - stamp).nanoseconds) > 500_000_000 or not 0 <= angle <= .93:
            raise ValueError('AG95 실시간 피드백을 확인하세요.')
        return angle

    until = time.monotonic() + 10
    while 'cloud' not in latest or 'jaw' not in latest or motion.last_state is None:
        if time.monotonic() > until:
            raise ValueError('손목 포인트 클라우드, FR5 및 AG95 /joint_states 입력을 확인하세요.')
        time.sleep(.05)
    time.sleep(.5)  # Allow TF and physical feedback history to accumulate.
    opening = jaw()
    initial_joints = motion.measured()

    def sample(msg):
        stamp = Time.from_msg(msg.header.stamp)
        if (abs((node.get_clock().now() - stamp).nanoseconds) > 500_000_000
                or not msg.header.frame_id.startswith('wrist_')):
            raise ValueError('최신 손목 카메라 프레임이 필요합니다.')
        flange, joints = motion.feedback.at_rest(stamp.nanoseconds)
        model_flange = matrix(buffer, BASE, FLANGE, stamp)
        rotation_error = Rotation.from_matrix(model_flange[:3, :3].T @ flange[:3, :3]).magnitude()
        if np.linalg.norm(model_flange[:3, 3] - flange[:3, 3]) > .003 or rotation_error > .015:
            raise ValueError('MoveIt 플랜지와 실측 플랜지 자세가 일치하지 않습니다.')
        camera = flange @ np.array(calib['parent_T_child']) @ matrix(buffer, calib['child'], msg.header.frame_id, stamp)
        cloud = read_points(msg, field_names=['x', 'y', 'z']).reshape(-1)
        xyz = np.column_stack([cloud[n] for n in ('x', 'y', 'z')])
        points = apply(camera, xyz[np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)])
        local = finger_cloud(buffer, stamp, verts)
        fingers = apply(flange, local)
        return flange, joints, local, measure_surface(points, fingers)

    previous_stamp_ns = None
    deadline = time.monotonic() + 8
    last_error = None
    while time.monotonic() < deadline:
        msg = latest['cloud']
        stamp = Time.from_msg(msg.header.stamp)
        if stamp.nanoseconds == previous_stamp_ns:
            time.sleep(.025)
            continue
        previous_stamp_ns = stamp.nanoseconds
        try:
            flange, joints, local, (gap, center, coeff) = sample(msg)
            break
        except SparseTableError as exc:
            if last_error is None:
                print(f'상판 재측정 중: {exc}', flush=True)
            last_error = exc
    else:
        raise ValueError(f'상판 측정 시간 초과: {last_error or "새 깊이 프레임이 없습니다."}')
    if np.max(np.abs(initial_joints - joints)) > .005:
        raise ValueError('상판 측정 중 시작 자세가 변경되었습니다.')
    def check_start():
        if np.max(np.abs(motion.measured() - joints)) > .005 or abs(jaw() - opening) > .005:
            raise ValueError('측정 이후 로봇 또는 그리퍼가 움직였습니다.')
    check_start()
    height_mm = float(coeff[2] * 1000)
    print(f'손끝 주변에서 관측한 평면 높이: base_link Z={height_mm:+.1f} mm', flush=True)
    expected_mm = TABLETOP_Z * 1000 if table_height_mm is None else table_height_mm
    height_mismatch = abs(height_mm - expected_mm) > 10.
    if height_mismatch:
        model_gap_mm = apply(flange, local)[:, 2].min() * 1000 - expected_mm
        message = (f'기준 상판 Z={expected_mm:+.1f} mm와 불일치. '
                   f'기준면 기준 손끝 간격 {model_gap_mm:.1f} mm, '
                   f'카메라 평면 기준 {gap*1000:.1f} mm. '
                   '장착판 바깥 작업대의 실제 손끝 간격과 대조하세요.')
        if execute:
            raise ValueError(message)
        print('미리보기: ' + message, flush=True)
    drop = gap - CLEARANCE
    print(f'손끝 간격 {gap*1000:.1f} mm, 목표 30 mm, 하강량 {drop*1000:.1f} mm', flush=True)
    if drop <= .001:
        print('이미 목표 높이 이내입니다. 하강을 종료합니다.')
        return
    # A local collision slab covers the observed approach patch; include
    # the highest corner to conservatively bound the slightly inclined plane.
    register_table_patch(node, motion, 'ag95_approach_table_patch', center,
                         coeff[2] + .15 * np.abs(coeff[:2]).sum())
    plan = preview_descent(node, motion, flange, joints, opening, drop)
    jt = plan.solution.joint_trajectory
    if not execute:
        if height_mismatch:
            print('관측 평면 기준 진단용 미리보기 완료. 상판 높이 불일치로 실물 하강이 차단됩니다.')
        else:
            print('RViz 경로 미리보기 완료. 실제 이동은 --execute 옵션으로 실행하세요.')
        return
    execute_descent(motion, plan, check_start)
    end, _ = motion.feedback.at_rest(node.get_clock().now().nanoseconds)
    if abs(jaw() - opening) > .005:
        raise ValueError('그리퍼 개도가 변경되어 최종 간격을 검증할 수 없습니다.')
    final = apply(end, local)
    actual = np.min(final[:, 2] - ((final[:, :2]-center) @ coeff[:2] + coeff[2]))
    print(f'도착 후 플랜지 피드백과 측정 평면 기준 손끝 간격 {actual*1000:.1f} mm')
    if abs(actual - CLEARANCE) > .003:
        raise ValueError('도착 후 추정 간격이 목표 허용차 3 mm를 벗어났습니다.')


DEPTH_REFERENCE = Path(__file__).resolve().parent / 'calibration/table_contact/result/wrist_depth_reference.json'


def top_face_raw_spread(xy, residual):
    """Exclude only downward returns in narrow, laterally supported slot bands."""
    spread = np.percentile(np.abs(residual), 95)
    if spread <= .006:
        return spread
    # In base coordinates the observed slots run along X. 2 mm strips
    # distinguish them from broad steps and spatially scattered depth noise.
    strips = np.floor(xy[:, 1] / .002).astype(int)
    candidates = []
    for strip in np.unique(strips):
        mask = strips == strip
        recessed = mask & (residual < -.004)
        if (recessed.sum() > mask.sum() / 2
                and np.ptp(xy[recessed, 0]) >= .055):
            candidates.append(strip)
    if not candidates:
        return spread
    bands = np.split(candidates, np.flatnonzero(np.diff(candidates) > 1) + 1)
    remove = np.zeros(len(residual), dtype=bool)
    for band in bands:
        if len(band) <= 5:  # at most 10 mm wide
            remove |= np.isin(strips, band) & (residual < -.004)
    if remove.mean() > .25:
        return spread
    return np.percentile(np.abs(residual[~remove]), 95)


def vertical_depth(msg, rotation, footprint_plane=None):
    """Vertical distance from depth optical origin to the central bare tabletop."""
    if msg.header.frame_id != 'wrist_depth_optical_frame':
        raise ValueError('손목 깊이 광학 프레임을 확인하세요.')
    cloud = read_points(msg, field_names=['x', 'y', 'z']).reshape(-1)
    xyz = np.column_stack([cloud[n] for n in ('x', 'y', 'z')])
    xyz = xyz[np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 0)]
    # Evaluate the plane directly under the camera. Its translation in the
    # robot model cancels when compared with the taught reference distance.
    points = xyz @ rotation.T
    patch = points[np.max(np.abs(points[:, :2]), axis=1) < .055]
    if len(patch) < 200:
        raise ValueError('손목 카메라 바로 아래에서 빈 상판 깊이가 부족합니다.')
    xy, z = patch[:, :2], patch[:, 2]
    cells = np.floor(xy/.01).astype(int)
    _, inv, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    ordered = patch[np.argsort(inv)]
    bins = np.array([np.median(ordered[i:i+n], axis=0)
                     for i, n in zip(np.cumsum(counts)-counts, counts) if n >= 3])
    if len(bins) < 45 or any(np.count_nonzero((bins[:, 0]*x > 0) & (bins[:, 1]*y > 0)) < 5
                             for x in (-1, 1) for y in (-1, 1)):
        raise ValueError('카메라 중심 주변에 고르게 보이는 상판이 필요합니다.')
    design = np.column_stack((bins[:, :2], np.ones(len(bins))))
    plane = np.linalg.lstsq(design, bins[:, 2], rcond=None)[0]
    residual = z - xy @ plane[:2] - plane[2]
    cell_errors = bins[:, 2] - design @ plane
    spread = np.percentile(np.abs(cell_errors), 95)
    raw_spread = np.percentile(np.abs(residual), 95)
    protrusions = np.count_nonzero(residual > .012)
    # T-slots appear as narrow negative bands. Fit the supported top face
    # only when recessed cells explain the excess; keep all raised cells.
    if spread > .004 and np.percentile(cell_errors, 95) <= .004:
        top = cell_errors >= -.0035
        supported = bins[top]
        if (top.mean() >= .70 and len(supported) >= 45
                and all(np.count_nonzero((supported[:, 0]*x > 0) &
                                         (supported[:, 1]*y > 0)) >= 5
                        for x in (-1, 1) for y in (-1, 1))):
            plane = np.linalg.lstsq(design[top], supported[:, 2], rcond=None)[0]
            spread = np.percentile(np.abs(supported[:, 2] - design[top] @ plane), 95)
            top_residual = z - xy @ plane[:2] - plane[2]
            protrusions = max(protrusions, np.count_nonzero(top_residual > .012))
    raw_top_spread = top_face_raw_spread(xy, z - xy @ plane[:2] - plane[2])
    tilt = np.rad2deg(np.arctan(np.linalg.norm(plane[:2])))
    detail = (f'기울기 {tilt:.1f}도, 격자 잔차 {spread*1000:.1f} mm, '
              f'전체 원시 잔차 {raw_spread*1000:.1f} mm, 윗면 원시 잔차 {raw_top_spread*1000:.1f} mm, 돌출 점 {protrusions}개')
    if tilt > 2 and footprint_plane is not None:
        # Compare both independent fits over the full central 110 mm patch.
        # The footprint fit has already passed the 2-degree and hull checks.
        slopes, origin_z = footprint_plane
        max_disagreement = abs(plane[2] - origin_z) + .055 * np.abs(plane[:2] - slopes).sum()
        if max_disagreement <= .003:
            tilt = np.rad2deg(np.arctan(np.linalg.norm(slopes)))
    if tilt > 2 or plane[2] >= 0 or protrusions >= 5:
        raise ValueError('상판 측정 거부: ' + detail)
    if spread > .004 or raw_top_spread > .006:
        raise SparseTableError('상판 깊이 산포 초과: ' + detail)
    return -float(plane[2])


def depth_approach(node, motion, buffer, latest, teach, execute):
    ref = {} if teach else json.loads(DEPTH_REFERENCE.read_text())
    contact = json.loads(teach.read_text()) if teach else ref['contact']
    flange_camera = np.array(json.loads(CALIBRATION.read_text())['parent_T_child'])
    recorded = np.array(contact['base_T_flange'])
    tip = np.array(contact['modeled_lowest_fingertip_m'])
    verts = finger_vertices()

    def measure(check_footprint=False):
        stamp, opening, flange, joints = stationary_contact_sample(node, motion, latest)
        if teach:
            physical = contact_distance(contact, flange, opening) * .001
        else:
            angle = Rotation.from_matrix(recorded[:3,:3].T @ flange[:3,:3]).magnitude()
            if angle > np.deg2rad(2) or abs(opening-contact['jaw_rad']) > .005:
                raise ValueError('기록 자세 대비 손목 방향 또는 그리퍼 개도 차이가 큽니다.')
            local = finger_cloud(buffer, stamp, verts)
            fingers = apply(flange, local)
            physical = fingers[:, 2].min() - tip[2]
        correction = 0.
        start = node.get_clock().now().nanoseconds
        deadline = time.monotonic() + 8
        depths = []
        last_issue = None
        while len(depths) < 5:
            if time.monotonic() > deadline:
                raise ValueError('연속 5장의 유효 깊이 측정 시간 초과: ' + (last_issue or '손목 깊이 입력을 확인하세요.'))
            msg = latest.get('cloud')
            if msg is None or Time.from_msg(msg.header.stamp).nanoseconds <= start:
                time.sleep(.02)
                continue
            stamp = Time.from_msg(msg.header.stamp)
            start = stamp.nanoseconds
            if abs(node.get_clock().now().nanoseconds-start) > 500_000_000:
                continue
            color_depth = matrix(buffer, 'wrist_color_optical_frame', msg.header.frame_id, stamp)
            try:
                mount = flange_camera @ color_depth
                camera = flange @ mount
                footprint_plane = None
                if not teach:
                    # Transfer the taught camera-to-fingertip vertical offset to
                    # the current attitude. Translation along the table cancels.
                    ref_camera_z = (recorded @ mount)[2, 3] + ref['gap_m']
                    reference_lever = tip[2] + ref['gap_m'] - ref_camera_z
                    correction = fingers[:, 2].min() - camera[2, 3] - reference_lever
                    if check_footprint:
                        cloud = read_points(msg, field_names=['x', 'y', 'z']).reshape(-1)
                        xyz = np.column_stack([cloud[n] for n in ('x', 'y', 'z')])
                        points = apply(camera, xyz[np.isfinite(xyz).all(axis=1) & (xyz[:,2] > 0)])
                        points[:, 2] += tip[2] - (ref_camera_z - ref['depth_m'])
                        local_gap, center, coeff = measure_surface(points, fingers)
                        origin_height = coeff[2] + (camera[:2, 3] - center) @ coeff[:2]
                        corrected_camera_z = camera[2, 3] + tip[2] - (ref_camera_z - ref['depth_m'])
                        footprint_plane = coeff[:2], origin_height - corrected_camera_z
                        if abs(local_gap - physical) > .005:
                            raise ValueError('손끝 아래 실측 평면과 기록한 작업대 높이가 다릅니다.')
                distance = vertical_depth(msg, camera[:3,:3], footprint_plane)
                depths.append(distance + correction)
            except SparseTableError as exc:
                depths.clear()
                last_issue = str(exc)
        _, jaw, end, axes = stationary_contact_sample(node, motion, latest)
        if (np.linalg.norm(flange[:3,3] - end[:3,3]) > .001 or abs(jaw-opening) > .005
                or np.max(np.abs(joints-axes)) > .005 or np.ptp(depths) > .003):
            raise ValueError('측정 중 자세 또는 깊이가 변했습니다.')
        return float(np.median(depths)), physical, opening, flange, joints

    depth, physical, opening, flange, joints = measure(check_footprint=not teach)
    if teach:
        if abs(physical - CLEARANCE) > .002:
            raise ValueError('깊이 기준은 접촉 기준 간격 30±2 mm에서 기록하세요.')
        data = dict(contact=contact, depth_m=depth, gap_m=physical)
        with NamedTemporaryFile(mode='w', dir=DEPTH_REFERENCE.parent, delete=False) as out:
            json.dump(data, out, indent=2, allow_nan=False)
        Path(out.name).replace(DEPTH_REFERENCE)
        print(f'손목 깊이 기준 저장: 깊이 {depth*1000:.1f} mm, 손끝 {physical*1000:.1f} mm')
        return
    gap = depth - ref['depth_m'] + ref['gap_m']
    if not np.isfinite(gap) or abs(gap-physical) > .005:
        raise ValueError(f'깊이 간격 {gap*1000:.1f} mm와 접촉 기준 {physical*1000:.1f} mm가 불일치합니다.')
    print(f'손목 깊이 {depth*1000:.1f} mm, 추정 손끝 간격 {gap*1000:.1f} mm', flush=True)
    remaining = gap-CLEARANCE
    if abs(remaining) <= .002 and abs(physical-CLEARANCE) <= .003:
        print('손목 깊이 기준 30 mm 목표 범위 도달.')
        return
    if min(remaining, physical-CLEARANCE) <= 0:
        raise ValueError('하강 여유가 없습니다. 현재 간격을 확인하세요.')
    local = finger_cloud(buffer, Time(), verts)
    xy = apply(flange, local)[:, :2]
    center = (xy.max(axis=0) + xy.min(axis=0)) / 2
    register_table_patch(node, motion, 'ag95_contact_table_patch', center, max(TABLETOP_Z, tip[2]))
    drop = min(remaining, physical-CLEARANCE)
    print(f'단일 수직 경로: 하강량 {drop*1000:.1f} mm', flush=True)
    plan = preview_descent(node, motion, flange, joints, opening, drop)
    if not execute:
        print('깊이 기준 RViz 미리보기 완료.')
        return
    def verify_start():
        new_depth, new_gap, _, _, axes = measure(check_footprint=True)
        if (abs(new_depth-depth) > .002 or abs(new_gap-physical) > .001
                or np.max(np.abs(joints-axes)) > .005):
            raise ValueError('계획 이후 시작 자세가 변경되었습니다.')
    execute_descent(motion, plan, verify_start)
    final_depth, final_physical, _, _, _ = measure()
    final_gap = final_depth - ref['depth_m'] + ref['gap_m']
    print(f'도착 후 손끝 간격: 깊이 {final_gap*1000:.1f} mm, 접촉 기준 {final_physical*1000:.1f} mm')
    if not (abs(final_gap - CLEARANCE) <= .002 and abs(final_physical - CLEARANCE) <= .003):
        raise ValueError('단일 하강 종료 후 목표 범위를 확인하지 못했습니다.')
    print('손목 깊이 기준 30 mm 목표 범위 도달.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--teach-depth', type=Path, metavar='접촉기록.json', help='30 mm에서 손목 깊이 기준 저장')
    mode.add_argument('--depth-preview', action='store_true', help='깊이 기준 간격 확인과 경로 미리보기')
    mode.add_argument('--depth-execute', action='store_true', help='손목 깊이로 목표까지 한 번에 수직 하강한 뒤 간격 확인')
    mode.add_argument('--record-contact', action='store_true', help='손끝이 상판에 닿은 정지 자세 기록')
    mode.add_argument('--check-contact', type=Path, metavar='접촉기록.json',
                      help='현재 자세에서 접촉 기록 대비 손끝 간격만 확인')
    mode.add_argument('--preview-contact', type=Path, metavar='접촉기록.json',
                      help='접촉 기준 손끝 30 mm까지의 경로를 RViz에서 미리보기')
    mode.add_argument('--execute-contact', type=Path, metavar='접촉기록.json',
                      help='접촉 기준으로 경로를 다시 계획하고 실제 FR5를 이동')
    mode.add_argument('--execute', action='store_true', help='완전한 경로를 계획한 뒤 실제 FR5를 이동')
    parser.add_argument('--table-height-mm', type=float, metavar='MM',
                        help='베이스 장착면 대비 독립적으로 실측한 상판 높이(mm), 기본 -15')
    args = parser.parse_args()
    if args.table_height_mm is not None and not np.isfinite(args.table_height_mm):
        parser.error('--table-height-mm 값은 유한한 수여야 합니다.')
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('ag95_table_approach')
    feedback = FlangeFeedback(node.get_clock(), use_rpc=True)
    motion = Replay(node, feedback)
    buffer = Buffer()
    listener = TransformListener(buffer, node)
    latest = {}
    def on_state(msg):
        if JAW in msg.name:
            latest['jaw'] = (Time.from_msg(msg.header.stamp), msg.position[msg.name.index(JAW)])
    node.create_subscription(JointState, '/joint_states', on_state, qos_profile_sensor_data)
    if not (args.record_contact or args.check_contact or args.preview_contact or args.execute_contact):
        node.create_subscription(PointCloud2, '/camera/wrist/depth/color/points',
                             lambda msg: latest.update(cloud=msg), qos_profile_sensor_data)
    worker = Thread(target=rclpy.spin, args=(node,), daemon=True)
    worker.start()
    try:
        if args.teach_depth or args.depth_preview or args.depth_execute:
            depth_approach(node, motion, buffer, latest, args.teach_depth, args.depth_execute)
        elif args.record_contact:
            record_contact(node, motion, buffer, latest)
        elif args.execute_contact:
            check_contact(node, motion, latest, args.execute_contact, execute=True)
        elif args.preview_contact:
            check_contact(node, motion, latest, args.preview_contact, preview=True)
        elif args.check_contact:
            check_contact(node, motion, latest, args.check_contact)
        else:
            run(node, motion, buffer, latest, args.execute, args.table_height_mm)
    finally:
        feedback.stop.set()
        rclpy.try_shutdown()
        worker.join(timeout=2)
        node.destroy_node()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, TimeoutError, RuntimeError) as exc:
        raise SystemExit(str(exc))
