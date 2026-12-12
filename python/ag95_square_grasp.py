"""Locate one Square block with both RGB-D cameras and grip it from above."""
import argparse
from collections import Counter, deque
from pathlib import Path
from threading import Thread
import time

import cv2
import message_filters
import numpy as np
import rclpy
from fairino_msgs.srv import RemoteCmdInterface
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image, JointState
from rclpy.qos import qos_profile_sensor_data as QOS
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener
from ultralytics import YOLO

import ag95_table_approach as arm

MODEL = Path(__file__).resolve().parents[1] / 'models/best.pt'
CAMERAS = ('worktable', 'wrist')


class Cameras:
    def __init__(self, node):
        self.node = node
        self.info = {}
        self.frames = {name: deque(maxlen=8) for name in CAMERAS}
        self.streams = []
        for name in CAMERAS:
            prefix = '/camera/' + name
            node.create_subscription(CameraInfo, prefix + '/color/camera_info',
                                     lambda m, n=name: self.info.update({n: m}), QOS)
            subs = [message_filters.Subscriber(node, Image, prefix + topic, qos_profile=QOS)
                    for topic in ('/color/image_raw', '/aligned_depth_to_color/image_raw')]
            sync = message_filters.ApproximateTimeSynchronizer(subs, 8, .05)
            sync.registerCallback(lambda rgb, depth, n=name: self.frames[n].append((rgb, depth)))
            self.streams.append((subs, sync))

    def pair(self):
        start = self.node.get_clock().now().nanoseconds
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            fixed, wrist = (self.frames[n].copy() for n in CAMERAS)
            for a in reversed(fixed):
                for b in reversed(wrist):
                    stamps = [Time.from_msg(m.header.stamp).nanoseconds for m in (*a, *b)]
                    if min(stamps) >= start and max(stamps)-min(stamps) <= 100_000_000 and len(self.info)==2:
                        return a, b
            time.sleep(.02)
        raise ValueError('두 카메라의 최신 RGB 및 컬러 정렬 깊이가 필요합니다. align_depth.enable 설정을 확인하세요.')


def support_height(points, inside):
    obj = points[inside]
    surround = points[~inside]
    if len(obj) < 100 or len(surround) < 100:
        raise ValueError('블록 또는 주위 받침면의 깊이 부족')
    # Dominant horizontal surface outside the mask, in the local crop.
    bins, counts = np.unique(np.floor(surround[:, 2]/.005), return_counts=True)
    level = (bins[np.argmax(counts)] + .5)*.005
    support = surround[np.abs(surround[:, 2]-level)<.006]
    if len(support) < .35*len(surround):
        raise ValueError('주변 받침면이 불분명합니다.')
    floor = float(np.median(support[:, 2]))
    return floor


def square_geometry(points, inside):
    floor = support_height(points, inside)
    obj, surround = points[inside], points[~inside]
    high = np.percentile(obj[:, 2], 95)
    face = obj[np.abs(obj[:, 2]-high)<.004]
    if len(face)<60 or high-floor < .045:
        raise ValueError('30 mm 삽입 후 하부 여유 또는 윗면 깊이가 부족합니다.')
    # Keep the connected top surface. Isolated background returns inside a
    # segmentation mask would otherwise set the bounding rectangle corners.
    cells=np.floor((face[:,:2]-face[:,:2].min(axis=0))/.003).astype(int)
    if np.any(cells.max(axis=0)>300):
        raise ValueError('단일 블록 깊이 분포가 지나치게 넓습니다.')
    occupied=np.zeros(tuple(cells.max(axis=0)+1),np.uint8)
    occupied[cells[:,0],cells[:,1]]=1
    _,labels,stats,_=cv2.connectedComponentsWithStats(occupied)
    main_label=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
    face=face[labels[cells[:,0],cells[:,1]]==main_label]
    if len(face)<60:
        raise ValueError('연속된 윗면 점 부족')
    xy = face[:, :2]
    center, sides, angle = cv2.minAreaRect(xy.astype(np.float32))
    if min(sides)<.015 or max(sides)>.087 or min(sides)/max(sides)<.78:
        raise ValueError(f'검출된 윗면 {sides[0]*1000:.0f} × {sides[1]*1000:.0f} mm. 정사각형 형상과 파지 폭을 확인하세요.')
    x = np.column_stack([xy-np.array(center), np.ones(len(xy))])
    coeff = np.linalg.lstsq(x,face[:,2],rcond=None)[0]
    if np.linalg.norm(coeff[:2]) > np.tan(np.deg2rad(6)):
        raise ValueError('윗면이 수평이 아닙니다.')
    hull = cv2.convexHull(xy.astype(np.float32))
    if cv2.contourArea(hull)<.78*np.prod(sides):
        raise ValueError('윗면 네 모서리가 충분히 관측되지 않았습니다.')
    near = np.linalg.norm(surround[:,:2]-center,axis=1)<max(sides)/2+.035
    # Ignore target sidewall returns just outside the RGB mask, but only
    # inside its fitted footprint and at or below the measured top.
    axes=Rotation.from_euler('z',angle,degrees=True).as_matrix()[:2,:2]
    in_block=np.all(np.abs((surround[:,:2]-center)@axes)<np.asarray(sides)/2+.004,axis=1)
    target_surface=in_block & (surround[:,2]<coeff[2]+.004)
    if np.count_nonzero(near & ~target_surface & (surround[:,2]>floor+.012))>12:
        raise ValueError('그리퍼 접근 영역에 다른 높은 점이 있습니다.')
    return np.array([*center,coeff[2]]), np.deg2rad(angle), max(sides), floor


def observe(name, pair, info, model, square_id, buffer):
    rgb, depth = pair
    frame = name+'_color_optical_frame'
    if any(m.header.frame_id != frame or (m.width,m.height)!=(rgb.width,rgb.height)
           for m in (rgb,depth,info)) or info.distortion_model!='plumb_bob':
        raise ValueError(f'{name}: 컬러와 정렬 깊이의 크기·좌표계·내부 보정을 확인하세요.')
    if rgb.encoding not in ('rgb8','bgr8') or depth.encoding not in ('16UC1','32FC1'):
        raise ValueError(f'{name}: 지원하지 않는 영상 형식')
    image = np.ndarray((rgb.height,rgb.width,3),np.uint8,rgb.data,strides=(rgb.step,3,1))
    if rgb.encoding=='rgb8':
        image=cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
    pred=model.predict(image,classes=[square_id],conf=.60,verbose=False)[0]
    if pred.masks is None or len(pred.boxes)!=1:
        raise ValueError(f'{name}: Square 한 개가 보여야 합니다. 검출 {len(pred.boxes)}개')
    mask=np.zeros(image.shape[:2],np.uint8)
    cv2.fillPoly(mask,[pred.masks.xy[0].round().astype(np.int32)],1)
    x,y,w,h=cv2.boundingRect(mask)
    if x<=1 or y<=1 or x+w>=rgb.width-1 or y+h>=rgb.height-1:
        raise ValueError(f'{name}: 블록이 영상 가장자리에 걸렸습니다.')
    pad=max(15,round(max(w,h)*.4))
    y0,y1=max(0,y-pad),min(rgb.height,y+h+pad)
    x0,x1=max(0,x-pad),min(rgb.width,x+w+pad)
    dtype=np.dtype(('>' if depth.is_bigendian else '<')+('u2' if depth.encoding=='16UC1' else 'f4'))
    z=np.ndarray((depth.height,depth.width),dtype,depth.data,strides=(depth.step,dtype.itemsize))[y0:y1,x0:x1].astype(float)
    if depth.encoding=='16UC1':
        z *= .001
    v,u=np.where(np.isfinite(z)&(z>.08)&(z<3))
    pixels=np.column_stack((u+x0,v+y0)).astype(float)
    rays=cv2.undistortPoints(pixels.reshape(-1,1,2),np.reshape(info.k,(3,3)),np.asarray(info.d)) if len(u) else None
    if rays is None:
        raise ValueError(f'{name}: 유효 깊이가 없습니다.')
    xyz=np.column_stack((rays.reshape(-1,2),np.ones(len(u))))*z[v,u,None]
    tf=arm.matrix(buffer,arm.BASE,frame,Time.from_msg(depth.header.stamp))
    return arm.apply(tf,xyz), mask[v+y0,u+x0].astype(bool)


def locate(cameras, model, square_id, buffer):
    pairs=cameras.pair()
    fixed, wrist = [observe(n, p, cameras.info[n], model, square_id, buffer)
                    for n, p in zip(CAMERAS, pairs)]
    try:
        target = square_geometry(*wrist)
    except ValueError as exc:
        raise ValueError(f'wrist: {exc}') from exc
    return confirm_worktable(target, *fixed)


def confirm_worktable(target, points, inside):
    # The oblique camera sees the sidewall and may only see part of the top.
    # Verify independent depth support in the wrist-fitted square in base_link.
    center, yaw, width, wrist_floor = target
    floor = support_height(points, inside)
    if abs(floor - wrist_floor) > .010:
        raise ValueError('두 카메라의 받침면 높이가 일치하지 않습니다.')
    axes = Rotation.from_euler('z', yaw).as_matrix()[:2, :2]
    uv = (points[:, :2] - center[:2]) @ axes
    z = points[:, 2]
    top = inside & (np.abs(z-center[2]) <= .006)
    if top.sum() < 60:
        raise ValueError('worktable: 손목이 측정한 높이에서 윗면 깊이점이 부족합니다.')
    radius = np.abs(uv).max(axis=1)
    if np.mean(radius[top] <= width/2+.006) < .90:
        raise ValueError('worktable: 윗면 위치가 손목 검출과 일치하지 않습니다.')
    supported = uv[top & (radius <= width/2+.006)]
    if any(np.count_nonzero((supported[:, 0]*x > width*.08) &
                            (supported[:, 1]*y > width*.08)) < 5
           for x in (-1, 1) for y in (-1, 1)):
        raise ValueError('worktable: 같은 블록의 윗면 네 영역을 확인할 수 없습니다.')
    extent = np.percentile(supported, [3, 97], axis=0)
    if np.any(extent[1]-extent[0] < .55*width):
        raise ValueError('worktable: 윗면 깊이점이 좁은 영역에 집중되었습니다.')
    nearby = np.linalg.norm(uv, axis=1) < width/2+.035
    # Inspect both masked and unmasked returns down to 10 mm below the
    # intended finger depth, including obstructions above the target itself.
    obstruction = (z > center[2]+.010) | ((radius > width/2+.005) &
                                          (z > center[2]-.030-.010))
    if np.count_nonzero(nearby & obstruction) > 12:
        raise ValueError('worktable: 파지 높이의 접근 영역에 다른 높은 점이 있습니다.')
    return center, yaw, width, max(floor, wrist_floor)


def stable_target(cameras, model, square_id, buffer):
    previous = None
    reasons = Counter()
    valid = 0
    attempts = 0
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        attempts += 1
        try:
            current = locate(cameras, model, square_id, buffer)
        except ValueError as exc:
            previous = None
            reasons[str(exc)] += 1
            continue

        valid += 1
        if previous is not None:
            angle = abs((current[1]-previous[1]+np.pi/4) % (np.pi/2)-np.pi/4)
            center_mm = 1000*np.linalg.norm(current[0]-previous[0])
            width_mm = 1000*abs(current[2]-previous[2])
            floor_mm = 1000*abs(current[3]-previous[3])
            if center_mm <= 4 and angle <= np.deg2rad(5) and width_mm <= 4 and floor_mm <= 4:
                return current
            reasons[f'중심 {center_mm:.1f} mm, 방향 {np.rad2deg(angle):.1f}도, '
                    f'폭 {width_mm:.1f} mm, 받침면 {floor_mm:.1f} mm 차이'] += 1
        previous = current
    details = ' / '.join(f'{reason} ({n}회)' for reason,n in reasons.most_common(3))
    raise ValueError(f'연속 유효 관측 2회 확보 실패: {attempts}회 중 유효 {valid}회. {details}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true',help='실제 접근 후 그리퍼 닫기')
    args=parser.parse_args()
    model=YOLO(str(MODEL))
    square_id=next(i for i,n in model.names.items() if n=='Square')
    rclpy.init()
    node=rclpy.create_node('ag95_square_grasp')
    feedback=arm.FlangeFeedback(node.get_clock(),use_rpc=True)
    motion=arm.Replay(node,feedback)
    buffer=Buffer()
    listener=TransformListener(buffer,node)
    cameras=Cameras(node)
    latest={}
    def jaw(msg):
        if arm.JAW in msg.name:
            latest['jaw']=(Time.from_msg(msg.header.stamp),msg.position[msg.name.index(arm.JAW)])
    node.create_subscription(JointState,'/joint_states',jaw,QOS)
    worker=Thread(target=rclpy.spin,args=(node,),daemon=True)
    worker.start()
    try:
        stamp,opening,flange,joints=arm.stationary_contact_sample(node,motion,latest)
        if opening>.05 or flange[2,2]>-np.cos(np.deg2rad(10)):
            raise ValueError('시작 자세는 AG95 완전 열림, 플랜지 아래 방향(10도 이내)이어야 합니다.')
        local=arm.finger_cloud(buffer,stamp,arm.finger_vertices())
        tip=(local.min(axis=0)+local.max(axis=0))/2
        tip[2]=local[:,2].max()
        center,yaw,width,floor=stable_target(cameras,model,square_id,buffer)
        lower = local[local[:,2] >= tip[2]-.034]
        left = lower[lower[:,0]>tip[0],0].min()
        right = lower[lower[:,0]<tip[0],0].max()
        if width+.008 > 2*min(left-tip[0],tip[0]-right):
            raise ValueError('블록 폭 대비 열린 손가락 사이 여유가 부족합니다.')
        start_yaw=np.arctan2(flange[1,0],flange[0,0])
        yaw=start_yaw+(yaw-start_yaw+np.pi/4)%(np.pi/2)-np.pi/4
        target=np.eye(4)
        target[:3,:3]=Rotation.from_euler('xyz',[np.pi,0,yaw]).as_matrix()
        target[:3,3]=center-[0,0,.030]-target[:3,:3]@tip
        approach=target.copy()
        approach[2,3]+=.090
        if arm.apply(flange,local)[:,2].min()<center[2]+.060:
            raise ValueError('시작 시 손끝을 블록 윗면보다 60 mm 이상 높게 두세요.')
        arm.register_table_patch(node,motion,'square_grasp_support',center[:2],floor)
        print('윗면 중심 XYZ (mm)',np.round(center*1000,1),'윗면 폭 (mm)',round(width*1000,1),
              '목표 손끝 Z (mm)',round((center[2]-.03)*1000,1),flush=True)
        plan=arm.preview_flange_path(node,motion,flange,joints,opening,[approach,target])
        if not args.execute:
            print('RViz 접근 경로 미리보기 완료.')
            return
        def verify():
            new,angle,size,surface=stable_target(cameras,model,square_id,buffer)
            _,jaw_now,_,axes=arm.stationary_contact_sample(node,motion,latest)
            if (np.linalg.norm(new-center)>.004 or abs(size-width)>.004 or abs(surface-floor)>.004
                    or abs((angle-yaw+np.pi/4)%(np.pi/2)-np.pi/4)>np.deg2rad(5)
                    or abs(jaw_now-opening)>.005 or np.max(abs(axes-joints))>.005):
                raise ValueError('계획 후 블록 또는 로봇 자세가 달라졌습니다.')
        arm.execute_descent(motion,plan,verify)
        _,jaw_now,end,_=arm.stationary_contact_sample(node,motion,latest)
        if (np.linalg.norm(end[:3,3]-target[:3,3])>.003 or abs(jaw_now-opening)>.005 or
                Rotation.from_matrix(end[:3,:3].T@target[:3,:3]).magnitude()>.015):
            raise ValueError('목표 자세 확인 실패. 닫기를 중지합니다.')
        req=RemoteCmdInterface.Request(cmd_str='MoveGripper(1,100,20,20)')
        reply=arm.service(node,motion,RemoteCmdInterface,'/fairino_remote_command_service',req)
        if reply.cmd_res!='0':
            raise ValueError('AG95 닫기 실패: '+reply.cmd_res)
        deadline=time.monotonic()+5
        while time.monotonic()<deadline:
            done=arm.service(node,motion,RemoteCmdInterface,'/fairino_remote_command_service',
                             RemoteCmdInterface.Request(cmd_str='GetGripperMotionDone()')).cmd_res
            if done=='0,0,1':
                break
            if done!='0,0,0':
                raise ValueError('AG95 피드백 오류: '+done)
            time.sleep(.15)
        else:
            raise ValueError('AG95 닫힘 완료 시간 초과')
        _,actual,_,_=arm.stationary_contact_sample(node,motion,latest)
        if actual<.05 or actual>.91:
            raise ValueError('AG95가 끝 위치에 있습니다. 블록 파지를 확인하지 못했습니다.')
        print('닫기 동작 완료. AG95 중간 개도 확인. 현재 자세에서 유지합니다.')
    finally:
        feedback.stop.set()
        rclpy.try_shutdown()
        worker.join(timeout=2)
        node.destroy_node()


if __name__=='__main__':
    try:
        main()
    except (ValueError,RuntimeError,TimeoutError) as exc:
        raise SystemExit(str(exc))
