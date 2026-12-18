"""Physical batch bookkeeping. A move is counted only after placement."""
import json
from pathlib import Path
import cv2
import numpy as np

from packing import (BOX, BUFFER, ROOT, SIZES, batch, boundary, choices,
                     outline, priority, rotation, contacts, checked_stack, LEVEL_TOL)
from pick_one import require
from placement_pose import (carried, confirm_carry, height, mask, observe_item,
                            validate_placement)


RELEASE_GAP_MM = 1.5


def measured_support(existing, candidate, region, points, levels):
    """Limit each planned patch to the observed roof before testing all layers."""
    rows = [*existing,candidate]
    measured,heights = {},[]
    count = 0
    for j,part in contacts(rows,len(existing),region).items():
        keep = mask(points,part) & (abs(levels-existing[j]['top'])<5)
        count += keep.sum()
        if keep.sum()<12:
            return False
        hull = cv2.convexHull(np.float32(points[keep,:2])).reshape(-1,2)
        if cv2.contourArea(hull)<=0:
            return False
        measured[j] = hull
        heights.append(np.median(levels[keep]))
    if count<40 or not heights or np.ptp(heights)>LEVEL_TOL or abs(max(heights)-candidate['z'])>LEVEL_TOL:
        return False
    try:
        checked_stack(rows,region,measured)
    except ValueError:
        return False
    return True


def verify_grip(row, sorter, send, held):
    from pick_one import check_held
    motion = sorter.motion
    require(not motion.stop.is_set(),'중단 요청')
    check_held(send,held)
    measured, _ = motion.feedback.at_rest(motion.node.get_clock().now().nanoseconds)
    confirm_carry(row,held,measured,np.array(row['transfer_start']))
    check_held(send,held)


def rigid(item, candidate, source, dest, payload):
    """Preserve the grasped pose, rotating only around base Z."""
    from bottom_label import support
    move = np.eye(4)
    yaw = candidate['yaw']-item['yaw']
    R = rotation(yaw)
    move[:2,:2] = R.T
    move[:2,3] = (np.array(candidate['center'])-item['center']@R)/1000
    feet = support(payload,source)
    transformed = feet@move[:3,:3].T+move[:3,3]*1000
    move[2,3] = (candidate['z']+RELEASE_GAP_MM-height(transformed,dest).min())/1000
    return move


def annotated(row, config):
    p = outline(row)
    plane = np.asarray(config['plane'])
    return dict(row,polygon=np.column_stack((p,p@plane[:2]+plane[2]*1000+row['top'])).tolist())


def buffer_label(row, frames, camera, plane):
    """Use only distinct, synchronized wrist views of the registered buffer slot."""
    from scan_labels import detector, wrist_hits
    if not frames or row['code']=='conflict':
        return row['code']
    model = detector()
    votes = []
    for color,depth in frames[::2]:
        frame_codes = set()
        for hit in wrist_hits(model,color):
            pixels = cv2.fillConvexPoly(np.zeros(depth.shape,np.uint8),
                                       np.rint(hit.quad).astype(np.int32),1).astype(bool)
            valid = pixels & (depth>0)
            xyz = (camera.origin+camera.rays[valid]*depth[valid,None])*1000
            h = height(xyz,plane)
            matched = mask(xyz,outline(row),2) & (h>10) & (h<=row['top']+6)
            if matched.sum()>=max(12,.8*pixels.sum()):
                frame_codes.add(hit.label_id)
        votes.extend(frame_codes)
    if len(set(votes))>1:
        return 'conflict'
    return votes[0] if len(votes)>=2 else 'unknown'


class Project:
    def __init__(self, folder, target, emit, path=None):
        self.folder = Path(folder)
        self.emit = emit
        self.path = path or ROOT/'result/packing.json'
        self.data = json.loads(self.path.read_text()) if self.path.exists() else dict(
            count=0, target=target, rows=[], scans=[])
        self.rows = self.data['rows']
        require(self.data['target']==target and not self.data.get('inflight') and not self.data.get('active_scan')
                and self.folder.name not in self.data['scans'], '이전 이송 상태 또는 스캔 중복 확인 필요')
        self.specs = {r['id']:r['spec'] for r in json.loads((self.folder/'reconstruction.json').read_text())['objects']}
        require(len(self.specs)==min(3,target-self.data['count']), '공급 수량 변경 | 다시 스캔하세요.')
        for number, spec in self.specs.items():
            if spec['shape'] not in SIZES:
                detail = f"후보 {spec['candidate']} · 오차 {spec['error']} · 점수 차이 {spec['separation']}" if 'candidate' in spec else '치수 후보 없음'
                raise ValueError(f'물체 {number} 규격 미확인 | {detail} | 다시 스캔하세요.')
        self.configs = {zone:json.loads((ROOT/'config'/f'{key}_workspace.json').read_text())
                        for zone,key in ((BOX,'loading_box'),(BUFFER,'buffer'))}
        require(self.data.get('areas',self.configs)==self.configs,'영역 설정 변경 | 기존 작업과 대조 필요')
        self.data['areas'] = self.configs

    def save(self):
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data,ensure_ascii=False,indent=2))
        tmp.replace(self.path)
        self.emit(self.data)

    def order(self, order, codes):
        base = max((r['id'] for r in self.rows), default=0)
        self.items = {i:dict(self.specs[i],code=codes[i],id=base+i,source_id=i)
                      for i in order}
        ready = [p for p in self.items.values() if priority(p) in (1,2)]
        plans,_ = batch(ready,boundary(self.configs[BOX]),self.in_zone(BOX))
        self.preferred = {p['id']:p for p in plans}
        sequence = [p['source_id'] for p in plans]
        return sorted(order,key=lambda i:(priority(self.items[i]),sequence.index(i) if i in sequence else 4))

    def in_zone(self,zone):
        return [p for p in self.rows if p['zone']==zone]

    def candidates(self, item, zone, scene, plane, payload):
        region = boundary(scene.config)
        plans = choices(item,region,self.in_zone(zone),buffer=zone==BUFFER,fixed=True,
                        gap=12 if zone==BUFFER else 6)
        preferred = self.preferred.get(item['id'])
        if preferred and zone==BOX:
            plans.sort(key=lambda p:(p['z']==0 and priority(item)==2,
                                     np.linalg.norm(np.subtract(p['center'],preferred['center']))))
        points = scene.obstacles
        levels = height(points,scene.plane)
        # Exclude missing depth, raised points and neighbouring columns.
        tried = []
        for p in plans:
            xy = np.asarray(p['center'])
            poly = outline(p)
            if any(np.linalg.norm(xy-old)<(15 if zone==BUFFER else 5) and yaw==p['yaw'] for old,yaw in tried):
                continue
            if not p['z']:
                if mask(points,poly,12).any():
                    continue
            else:
                if np.any((levels>p['z']+6) & mask(points,poly,8)):
                    continue
                if not measured_support(self.in_zone(BOX),p,region,points,levels):
                    continue
            tried.append((xy,p['yaw']))
            period = 60 if item['shape'].startswith('HEX') and not item['pose'] else 180
            angles = p['yaw']+np.arange(0,360,period)
            ideal = item['yaw']+np.degrees(np.arctan2(*xy[::-1])-np.arctan2(*item['center'][::-1]))
            if item['shape'].startswith('C'):
                angles = [ideal]
            for angle in sorted(angles,key=lambda a:abs((a-ideal+180)%360-180)):
                goal = dict(p,zone=zone,yaw=float(angle))
                move = rigid(item,goal,plane,scene.plane,payload)
                xyz = payload@move[:3,:3].T + move[:3,3]*1000
                if zone==BUFFER and not mask(xyz,region,-3).all():
                    continue
                hull = cv2.convexHull(np.float32(xyz[:,:2])).reshape(-1,2)
                if np.any(mask(points,hull,10) & ((levels>p['z']+6) if p['z'] else True)):
                    continue
                yield move,goal

    def plan(self, item, planner, zone, scene, plane, payload, others, sorter, display, legs, extra):
        from sort_transfer import build_route
        from bottom_label import transfer_prefix, verify
        from tilt_execute import recheck
        item, payload, alignment, estimate = carried(item,legs[1][1],payload)
        start_pose = transfer_prefix(extra)[-1][1] if extra else legs[2][1]
        if estimate['turn']:
            nearby = np.vstack((others,scene.obstacles))
            recheck(legs,plane,payload,nearby)
            if extra:
                verify(extra,legs[1][1],plane,payload,nearby)
        error = '빈 공간 또는 지지면 부족'
        for index,(move,goal) in enumerate(self.candidates(item,zone,scene,plane,payload)):
            require(not sorter.motion.stop.is_set(),'중단 요청')
            if index>=16:
                break
            try:
                route = build_route(planner,zone,scene,plane,payload,others,sorter.start,sorter.front,
                                    display,legs,extra,move)
                row = annotated(goal,scene.config)
                row.update(matrix=(move@alignment).tolist(),alignment=estimate,
                           transfer_start=start_pose.tolist(),grasp=route.legs[route.release][1].tolist(),
                           above=route.legs[route.release+1][1].tolist(),angle=legs[2][2],
                           scan=item.get('scan',self.folder.name))
                return route,row
            except ValueError as exc:
                error = str(exc)
        raise ValueError(f'{zone} 배치 불가 | {error}')

    def preview(self,row):
        self.emit(dict(self.data,next=[dict(row,pending=True)]))

    def begin(self, number):
        self.data['active_scan'] = self.folder.name
        self.data['inflight'] = dict(scan=self.folder.name,number=number)
        self.save()

    def commit(self, row, sorter, replacing=None):
        from sort_transfer import observe
        if row['zone']==BOX:
            config = sorter.box_config
            plane = np.asarray(config['plane'])
            previous = self.in_zone(BOX)

            def measure():
                points = observe(sorter.box,config,sorter.motion,stacked=True)
                found = observe_item(row,points,plane,previous)
                print(f"적재함 #{row['id']} 실측 | 중심 차이 {found['shift_mm']:.1f} mm "
                      f"· 회전 차이 {found['turn_deg']:+.1f}° · XY {np.round(found['center'],1)}",flush=True)
                validate_placement(found,previous,config)
                return found

            actual = measure()
            if actual['shift_mm']>5 or abs(actual['turn_deg'])>5:
                second = measure()
                require(np.linalg.norm(np.subtract(actual['center'],second['center']))<=3
                        and abs(actual['top']-second['top'])<=3
                        and abs(actual['yaw']-second['yaw'])<=5,'적재함 연속 실측 불일치')
                actual = second
            row = annotated(actual,config)
        if replacing is not None:
            self.rows.remove(replacing)
        else:
            self.data['count'] += 1
        self.rows.append(row)
        self.data.pop('inflight')
        self.save()

    def finish(self):
        self.data.pop('active_scan', None)
        self.data['scans'].append(self.folder.name)
        self.save()


    def prepare(self, sorter, number, planner, send, plane, payload, others, display, legs, extra, width):
        from sort_transfer import Area, observe, survey, deliver, approve
        item = self.items[number]
        require(bool(extra)==(priority(item)==0), '검사 경로와 라벨 불일치')
        branches = ['H','N','F'] if extra else [item['code'][0]]
        if sorter.buffer is None:
            sorter.buffer = survey(sorter.motion,sorter.pub,sorter.confirm,send,sorter.fixed,
                                   sorter.config,sorter.wrist,sorter.start,sorter.front)
        box = Area(sorter.box_config,observe(sorter.box,sorter.box_config,sorter.motion,stacked=True))
        zones = {BOX:box,BUFFER:sorter.buffer}
        for zone,scene in zones.items():
            self.verify_scene(zone,scene)
        from tilt_execute import recheck
        scene_points = np.vstack((others, box.obstacles, sorter.buffer.obstacles))
        recheck(legs, plane, payload, scene_points)
        if extra:
            from bottom_label import verify
            verify(extra, legs[1][1], plane, payload, scene_points)
        routes = {}
        for kind in branches:
            if kind=='F':
                targets = [BUFFER]
            else:
                targets = [BOX,BUFFER]
            for zone in targets:
                scene = zones[zone]
                surrounding = np.vstack([others,zones[BOX if zone==BUFFER else BUFFER].obstacles])
                try:
                    if zone==BUFFER and BUFFER in routes:
                        plan = routes[BUFFER]
                    else:
                        plan = self.plan(dict(item,code=kind),planner,zone,scene,plane,payload,
                                         surrounding,sorter,display,legs,extra)
                    routes[kind] = plan
                    if zone==BUFFER:
                        routes[BUFFER] = plan
                    break
                except ValueError as exc:
                    if sorter.motion.stop.is_set() or zone==targets[-1]:
                        raise
                    print(f'적재함 보류 | {exc} | 버퍼 검토',flush=True)
        if extra:
            routes['?'] = routes[BUFFER]
        for route,row in {id(r):r for r in routes.values()}.values():
            self.preview(row if extra else dict(row,code=item['code']))
            sorter.pub.publish(route.display)
            approve(sorter.confirm,f"물체 {number} → {row['zone']} 경로 계획 완료")
        self.begin(number)

        def dispatch(result,held):
            code = item['code'] if result is None else result['code']
            branch = code[0] if code not in ('unknown','conflict') else '?'
            route,row = routes[branch]
            row = dict(row,code=code,width=width)
            self.preview(row)
            verify_grip(row,sorter,send,held)
            deliver(route,sorter.motion,send,held)
            if row['zone']==BUFFER:
                sorter.buffer = None
            self.commit(row,sorter)
            return True
        return dispatch

    def verify_scene(self,zone,scene):
        """An empty ledger must not silently adopt a previously occupied bin."""
        pts = scene.obstacles
        interior = pts[mask(pts, boundary(scene.config),-4) & (height(pts,scene.plane)>14)]
        covered = np.zeros(len(interior),bool)
        for item in self.in_zone(zone):
            area_mask = mask(interior,outline(item),10)
            require(np.count_nonzero(area_mask)>=25, f"{zone} #{item['id']} 실측 누락")
            covered |= area_mask & (height(interior,scene.plane)<=item['top']+10)
        require(np.count_nonzero(~covered)<20,f'{zone} 기록과 실측 불일치')

    def unload(self, sorter, planner, send, other_points, early=False):
        from sort_transfer import Area, observe, survey, deliver, approve
        from tilt_rviz import path, check_closure
        from tilt_execute import execute_cycle, recheck
        import open3d as o3d
        for original in sorted(self.in_zone(BUFFER),key=priority):
            if early and not original['code'].startswith('F'):
                continue
            frames = []
            needs_label = not priority(original)
            source = survey(sorter.motion,sorter.pub,sorter.confirm,send,sorter.fixed,
                            sorter.config,sorter.wrist,sorter.start,sorter.front,frames=frames)
            self.verify_scene(BUFFER,source)
            sorter.buffer = None
            if needs_label:
                original['code'] = buffer_label(original,frames,sorter.wrist,source.plane)
                self.save()
                print(f"버퍼 #{original['id']} 라벨 재확인 | {original['code']}",flush=True)
                if not priority(original):
                    continue
            box = Area(sorter.box_config,observe(sorter.box,sorter.box_config,sorter.motion,stacked=True))
            self.verify_scene(BOX,box)
            actual = observe_item(original,source.obstacles,source.plane)
            offset = np.subtract(actual['center'],original['center'])
            require(np.linalg.norm(offset)<3 and abs(actual['turn_deg'])<=5 and abs(actual['top']-original['top'])<4,'버퍼 물체 이동 | 재검사 필요')
            grasp = np.array(original['grasp'])
            above = np.array(original['above'])
            # The stored release pose is above the supporting plane.
            shift = np.r_[offset, offset @ source.plane[:2] - RELEASE_GAP_MM]
            grasp[:3,3] += shift/1000
            above[:3,3] += shift/1000
            saved = ROOT/'result'/original['scan']/'objects'/f"object_{original['source_id']:02}_shape.ply"
            points = np.asarray(o3d.io.read_point_cloud(str(saved)).points)*1000
            require(len(points)>80,'저장 점군 누락')
            matrix = np.array(original['matrix'])
            payload = points@matrix[:3,:3].T+matrix[:3,3]*1000
            payload += shift
            from scipy.spatial import cKDTree
            # The observed surface extends past the ideal catalogue boundary.
            # Classify only points matching the stored, transformed scan.
            dist = cKDTree(payload).query(source.obstacles)[0]
            elevated = height(source.obstacles,source.plane)>10
            seen = mask(source.obstacles,outline(actual),5) & elevated
            require(seen.sum()>=30 and np.percentile(dist[seen],95)<6,'버퍼 재파지 표면 불일치')
            target = (elevated & (dist<6)) | (~elevated & mask(source.obstacles,outline(actual),2))
            others = np.vstack((other_points,source.obstacles[~target]))
            scene = np.vstack((others,box.obstacles))
            try:
                check_closure(grasp,source.plane,scene)
                display,legs = path(planner,sorter.start,sorter.front,above,grasp,
                                    original['angle'],source.plane,scene,payload)
                route,row = self.plan(actual,planner,BOX,box,source.plane,payload,others,sorter,display,legs,[])
            except ValueError as exc:
                if sorter.motion.stop.is_set():
                    raise
                print(f"버퍼 #{original['id']} 적재 보류 | {exc}",flush=True)
                continue
            def validate():
                recheck(legs,source.plane,payload,scene)
                return lambda pose:check_closure(pose,source.plane,scene)
            validate()
            self.preview(row)
            sorter.pub.publish(route.display)
            approve(sorter.confirm,f"버퍼 #{row['id']} 적재 경로 확인")
            self.begin(original['id'])
            def dispatch(held):
                verify_grip(row,sorter,send,held)
                deliver(route,sorter.motion,send,held)
                return True
            execute_cycle(sorter.motion,send,legs,original['width'],sorter.start,sorter.front,
                          validate,mode='버퍼 재파지',confirmed=True,dispatch=dispatch)
            self.commit(row,sorter,replacing=original)
            if early:
                return True
        return False

