"""Plan from saved scan joints and publish a display trajectory only."""
from copy import deepcopy
from functools import lru_cache
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from rviz_preview import RvizPreview
from moveit_msgs.msg import DisplayTrajectory
from moveit_msgs.srv import GetCartesianPath, GetPositionFK
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from trajectory_msgs.msg import JointTrajectoryPoint

from pick_one import JOINTS, JAW, fk_pose, plan_leg, pose_check, require
from tilt_geometry import DESCRIPTION, MARGIN, clearance, parts


class Planner:
    def __init__(self, node):
        self.node = node
        self.cart = node.create_client(GetCartesianPath, '/compute_cartesian_path')
        self.fk = node.create_client(GetPositionFK, '/compute_fk')
        for client in (self.cart, self.fk):
            require(client.wait_for_service(timeout_sec=4.), f'{client.srv_name} 서비스 없음')

    def wait(self, future, timeout):
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=timeout)
        if not future.done():
            future.cancel()
            raise TimeoutError(f'MoveIt 응답 시간 초과 ({timeout:g}초)')
        return future.result()


@lru_cache(None)
def chain():
    root = ET.parse(DESCRIPTION/'urdf/fairino5_v6.urdf')
    result = []
    for name in JOINTS:
        joint = root.find(f"./joint[@name='{name}']")
        origin = joint.find('origin')
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_matrix()
        transform[:3, 3] = np.fromstring(origin.get('xyz'), sep=' ')
        result.append((transform, np.fromstring(joint.find('axis').get('xyz'), sep=' ')))
    return result


def link_poses(joints):
    pose = np.eye(4)
    for (origin, axis), q in zip(chain(), joints):
        pose = pose @ origin
        pose[:3, :3] = pose[:3, :3] @ Rotation.from_rotvec(q*axis).as_matrix()
        yield pose


def flange(joints):
    pose = list(link_poses(joints))[-1]
    pose[:3, 3] += .1*pose[:3, 2]
    return pose


def cycle(front, above, target, angle):
    lift = target.copy()
    lift[2, 3] += .050  # vertical in base_link, not along the inclined tool
    return (
        ('상공 접근', above, 0., None),
        ('경사 접근', target, 0., angle),
        ('수직 50 mm 상승', lift, angle, None),
        ('제자리 복귀', target, angle, 0.),
        ('경사 후퇴', above, 0., None),
        ('정면 복귀', front, 0., None),
    )


def animate_jaw(jt, angle, finish, pose, plane, others):
    end = jt.points[-1]
    ns = end.time_from_start.sec*10**9+end.time_from_start.nanosec
    for i in range(1, 21):
        q = float(angle+(finish-angle)*i/20)
        require(min(clearance(pose, plane, others, parts(q))) >= MARGIN, '패드 개폐 중 간섭')
        p = JointTrajectoryPoint()
        p.positions = list(end.positions[:-1])+[q]
        p.time_from_start.sec, p.time_from_start.nanosec = divmod(ns+i*50_000_000, 10**9)
        jt.points.append(p)


def path(planner, start, front, above, target, angle, plane, others, payload, *,
         entry=None, return_front=True):
    joints, prev = entry if entry is not None else (start, front)
    display = DisplayTrajectory()
    display.trajectory_start.joint_state.name = JOINTS+[JAW]
    display.trajectory_start.joint_state.position = [*joints.tolist(), 0.]
    legs = []
    # Conservatively check the carried footprint over the entire vertical lift.
    bounds = ConvexHull(payload[:, :2]).equations
    faces = bounds[:, :2]
    payload_local = (payload-target[:3, 3]*1000) @ target[:3, :3]
    stages = cycle(front, above, target, angle)
    if not return_front:
        stages = stages[:-1]
    # During transit the gripper must clear even the object it is about to pick.
    scene = np.vstack((others, payload))
    for index, (label, goal, jaw, finish) in enumerate(stages):
        if index == 0 and entry is not None:
            label = '다음 물체 상공 이동'
        obstacles = scene if index in (0, 5) else others
        if abs(target[2, 2]+1) < 1e-4:
            label = label.replace('경사', '수직')
        print(label, '계획 중', flush=True)
        distance = np.linalg.norm(goal[:3, 3]-prev[:3, 3])
        tr, joints = plan_leg(planner, planner.cart, planner.fk, joints, goal, jaw, distance,
                              transit=index in (0, 5))
        pose_check(flange(joints), goal)
        # Keep the controller trajectory untouched. Only its display copy gets a jaw.
        legs.append((label, goal, jaw, tr))
        tr = deepcopy(tr)
        jt = tr.joint_trajectory
        order = [jt.joint_names.index(name) for name in JOINTS]
        pieces = list(parts(jaw))
        for point in jt.points:
            pose = flange(np.asarray(point.positions)[order])
            require(min(clearance(pose, plane, obstacles, pieces)) >= MARGIN, '팔 경로 중 그리퍼 간섭')
            if jaw:
                carried = payload_local @ pose[:3, :3].T + pose[:3, 3]*1000
                drift = np.linalg.norm(carried[:, :2]-payload[:, :2], axis=1).max()
                require(drift <= 3., '상승 또는 복귀 중 물체 수평 이탈')
                require(not np.any(np.all(others[:, :2] @ faces.T + bounds[:, 2] < MARGIN+drift, axis=1)),
                        '상승 물체와 이웃 점군 간섭')
            point.positions.append(float(jaw))
            for field in (point.velocities, point.accelerations, point.effort):
                if field:
                    field.append(0.)
        jt.joint_names.append(JAW)
        if finish is not None:
            animate_jaw(jt, jaw, finish, pose, plane, others)
        display.trajectory.append(tr)
        prev = goal
    if return_front:
        require(np.max(abs(joints-start)) < .008, '정면 복귀 관절 불일치')
    return display, legs


def check_closure(pose, plane, others):
    # The controller requests full closure, even if contact occurs much earlier.
    from tilt_geometry import local_obstacles
    local = local_obstacles(pose, others)
    gaps = [clearance(pose, plane, others, parts(q), local=local) for q in np.linspace(0., .93, 95)]
    floor, gap = np.min(gaps, axis=0)
    require(min(floor, gap) >= MARGIN,
            f'전체 개폐 범위 간섭 | 바닥 {floor:.1f} mm, 주변 {gap:.1f} mm')


class NoApproach(ValueError):
    """Every candidate was rejected before execution."""


def plan_cycle(node, start, front, choices, plane, payload, *, planner=None,
               entry=None, return_front=True, inspect_path=None):
    require(choices, '검사 통과 후보 없음')
    if planner is None:
        planner = Planner(node)
    joints, prev = entry if entry is not None else (start, front)
    pose_check(fk_pose(planner, planner.fk, joints), prev)
    pose_check(flange(joints), prev)
    inspected = set()
    for (_, sign, above, target, angle, others), width in choices:
        if inspect_path and sign in inspected:
            continue
        mode = f'{sign*30:+d}° 경사' if sign else '복원 파지점'
        for flip in ((1, -1) if sign else (1,)):
            roll = np.diag([flip, flip, 1, 1])
            try:
                check_closure(target@roll, plane, others)
                display, legs = path(planner, start, front, above@roll, target@roll, angle, plane, others, payload,
                                     entry=entry, return_front=return_front)
                if inspect_path:
                    inspected.add(sign)
                    inspect_path(planner, display, legs)
            except ValueError as exc:
                if str(exc) in ('중단 요청', 'Stopped by operator'):
                    raise
                print(f'{mode} | 손목 반전 {flip < 0} | {exc}')
                continue
            print(f'{mode} 선택 | 예상 폭 {width:.1f} mm')
            return display, legs, width, sign
    raise NoApproach('검증된 접근 경로 없음')


def publish_paths(pub, displays):
    combined = DisplayTrajectory()
    combined.trajectory_start = displays[0].trajectory_start
    for display in displays:
        combined.trajectory.extend(display.trajectory)
    pub.publish(combined)
    time.sleep(.5)
    print('저장 자세 기준 50 mm 상승·제자리 놓기·정면 복귀 미리보기 전송 완료')


def plan_and_display(node, pub, start, front, choices, plane, payload):
    display, legs, width, sign = plan_cycle(node, start, front, choices, plane, payload)
    publish_paths(pub, [display])
    return legs, width, sign


def preview(folder, choices, plane, payload):
    require(choices, '검사 통과 후보 없음')
    with np.load(folder/'front.npz') as scan:
        start = scan['joints_rad']
        front = scan['base_T_flange']
    rclpy.init()
    node = rclpy.create_node('hex_tilt_display_only')
    try:
        pub = RvizPreview(node)
        plan_and_display(node, pub, start, front, choices, plane, payload)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
