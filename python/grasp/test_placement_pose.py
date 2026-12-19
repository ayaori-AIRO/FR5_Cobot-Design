"""Offline checks. No live robot or camera."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

import numpy as np

from packing import BOX, BUFFER, rotation
from placement_pose import (carried, confirm_carry, grasp_alignment,
                            observe_item, validate_placement)
from project_run import Project, rigid, measure_box_roof, recheck_roofs, verify_grip


def item(shape='B3', **values):
    return dict(dict(shape=shape,pose=0,id=2,zone=BOX,center=[0.,0.],
                     yaw=0.,code='H3',z=0.,top=55.),**values)


def pose(angle):
    m = np.diag([1.,-1.,-1.,1.])
    m[:2,:2] = rotation(angle).T@m[:2,:2]
    return m


def cloud(x=0,y=0,yaw=0):
    xy = np.mgrid[-29:30:2,-36:37:2].reshape(2,-1).T@rotation(yaw)+[x,y]
    return np.column_stack((xy,np.full(len(xy),55.)))


CONFIG = dict(plane=[0.,0.,0.],vertices_m=[[-.1,-.1],[.1,-.1],[.1,.1],[-.1,.1]])


class TransferFeedbackTest(unittest.TestCase):
    def setUp(self):
        self.motion = Mock()
        self.motion.stop.is_set.return_value = False
        self.motion.node.get_clock.return_value.now.side_effect = [
            SimpleNamespace(nanoseconds=n) for n in range(10)]
        self.read = self.motion.feedback.at_rest
        self.gap = ValueError('Incomplete FR5 feedback around image')
        self.send = Mock(side_effect={'GetGripperMotionDone()':'0,0,2',
                                      'GetGripperCurPosition()':'0,0,70'}.__getitem__)

    def verify(self):
        row = item(transfer_start=pose(0), alignment=dict(turn=0,expected_mm=None))
        verify_grip(row, SimpleNamespace(motion=self.motion), self.send, 70)

    def test_fresh_timestamp_and_grip_checks(self):
        self.read.side_effect = [self.gap, (pose(0), None)]
        self.verify()
        self.assertEqual([c.args[0] for c in self.read.call_args_list], [0,1])
        self.assertEqual(self.send.call_count,8)
        self.motion.execute_checked.assert_not_called()

    def test_stop_or_slip_aborts_retry(self):
        self.read.side_effect = self.gap
        self.send.side_effect = ['0,0,2','0,0,70','0,0,3']
        with self.assertRaisesRegex(ValueError,'놓침'):
            self.verify()
        self.assertEqual(self.read.call_count,1)
        self.motion.stop.is_set.return_value = True
        with self.assertRaisesRegex(ValueError,'중단 요청'):
            self.verify()
        self.assertEqual(self.read.call_count,1)

    def test_motion_is_not_a_feedback_gap(self):
        self.read.side_effect = ValueError('Flange moving: wait until stationary')
        with self.assertRaisesRegex(ValueError,'moving'):
            self.verify()
        self.read.assert_called_once()

    def test_timeout_rejects_missing_or_late_feedback(self):
        for result in (self.gap, (pose(0),None)):
            self.read.side_effect = [result]
            with patch('scanning.time.monotonic',side_effect=[0.,0.,0.,8.1]):
                with self.assertRaisesRegex(ValueError,'8초 초과'):
                    self.verify()


class SceneTest(unittest.TestCase):
    def setUp(self):
        self.job = Project.__new__(Project)
        self.scene = SimpleNamespace(config=CONFIG,plane=np.zeros(3),obstacles=cloud())

    def test_extra_returns_kept_for_collision_checks(self):
        points = np.vstack((cloud(),cloud(x=60)[:50]+[35,0,-35]))
        for zone in (BOX,BUFFER):
            self.job.rows = [item(zone=zone)]
            self.scene.obstacles = points.copy()
            self.job.verify_scene(zone,self.scene)
            np.testing.assert_array_equal(self.scene.obstacles,points)

    def test_hidden_support_requires_observed_upper_item(self):
        self.job.rows = [item(),item(id=3,z=55.,top=110.,code='N1')]
        self.scene.obstacles = cloud()+[0,0,55]
        self.job.verify_scene(BOX,self.scene)
        self.scene.obstacles = cloud()
        with self.assertRaisesRegex(ValueError,'#3 실측 누락'):
            self.job.verify_scene(BOX,self.scene)

    def test_unrelated_stack_cannot_hide_missing_item(self):
        self.job.rows = [item(center=[-55.,0.]),item(id=3,center=[50.,0.],z=55.,top=110.,code='N1')]
        self.scene.obstacles = cloud(x=50)+[0,0,55]
        with self.assertRaisesRegex(ValueError,'#2 실측 누락'):
            self.job.verify_scene(BOX,self.scene)


class PlacementTest(unittest.TestCase):
    def test_wrist_preserves_pick_and_offsets_turn(self):
        original = item(yaw=81.)
        payload = cloud(yaw=81)
        cargo,envelope,align,info = carried(original,pose(72),payload)
        self.assertEqual(original['yaw'],81.)
        self.assertAlmostEqual(info['turn'],-9.)
        self.assertEqual(info['expected_mm'],58)
        self.assertGreater(len(envelope),len(payload))
        move = rigid(cargo,item(),np.zeros(3),np.zeros(3),envelope)
        np.testing.assert_allclose((move@align)[:2,:2],rotation(-81).T,atol=1e-8)
        row = item(alignment=info)
        confirm_carry(row,62,pose(72.2),pose(72))
        self.assertAlmostEqual(info['estimated_turn_deg'],-8.8)

    def test_padded_jaws_record_opening_without_size_check(self):
        _,_,_,info = carried(item('B4'),pose(0),cloud())
        self.assertEqual(info['expected_mm'],66)
        confirm_carry(item('B4',alignment=info),57,pose(0),pose(0))
        self.assertEqual(info['opening_pct'],57)

    def test_oblique_b3_pick_and_release(self):
        original = item(pose=2,yaw=9)
        cargo,_,_,info = carried(original,pose(27),cloud())
        self.assertAlmostEqual(cargo['yaw'],27)
        self.assertEqual(info['expected_mm'],55)
        row = item(pose=2,alignment=info,grasp=pose(0).tolist())
        confirm_carry(row,58,pose(27.2),pose(27))
        self.assertAlmostEqual(info['estimated_turn_deg'],18.2)
        self.assertAlmostEqual(info['release_yaw_deg'],0)
        confirm_carry(row,66,pose(27),pose(27))
        self.assertAlmostEqual(info['release_yaw_deg'],0)
        with self.assertRaisesRegex(ValueError,'배치 목표'):
            confirm_carry(dict(row,grasp=pose(18)),58,pose(27),pose(27))

    def test_shape_face_candidates(self):
        from grasp_planning import face_grasps
        for key,orientation,axes,width in [('B3',2,[9,99],55),('HEX1',0,[39,99,159],52),
                                           ('HEX1',1,[9],70),('C2',0,[],64)]:
            with patch('grasp_planning.candidate',return_value=dict(score=1,width_mm=width)) as mock:
                list(face_grasps(item(key,pose=orientation,yaw=9),None,None,None,20))
                self.assertEqual([c.args[-1][0] for c in mock.call_args_list],axes)

    def test_manual_transfer_orientation(self):
        from sort_transfer import Area, placements
        area = Area(dict(plane=[0,0,0],vertices_m=[[.4,.3,0],[.6,.3,0],[.6,.55,0],[.4,.55,0]]),
                    np.empty((0,3)))
        move = next(placements(cloud(650,0,9),np.zeros(3),area,loading=True,
                               cargo=item(center=[650,0],yaw=27)))
        rot = np.degrees(np.arctan2(move[1,0],move[0,0]))
        self.assertAlmostEqual((27+rot+45)%90,45)

    def test_axis_symmetries(self):
        for shape,orientation,angle,turn,width in [
                ('B3',0,179,-1,58),('B3',0,94,4,72),('C2',0,82,0,64),
                ('HEX1',0,88,-2,52),('HEX1',1,6,6,70),
                ('HEX1',0,49,19,52),('HEX1',1,19,19,70),('HEX1',1,90,0,None),('B3',0,44,0,None)]:
            change,w = grasp_alignment(item(shape,pose=orientation),pose(angle))
            self.assertAlmostEqual(change,turn)
            self.assertEqual(w,width)
        tilted = pose(95)
        tilted[:3,:3] = tilted[:3,:3]@np.array([[.866,0,.5],[0,1,0],[-.5,0,.866]])
        angle,w = grasp_alignment(item('HEX3',pose=1),tilted)
        self.assertAlmostEqual(angle,5)
        self.assertEqual(w,69)

    def test_box_ignores_roof_slope_but_buffer_still_checks_it(self):
        points = cloud()
        points[:,2] += .15 * points[:,0]
        measured = observe_item(item(),points,np.zeros(3))
        self.assertAlmostEqual(measured['top'],55.)
        validate_placement(measured,[],CONFIG)
        with self.assertRaisesRegex(ValueError,'배치 기울기 초과'):
            observe_item(item(zone=BUFFER),points,np.zeros(3))

    def test_roof_area_uses_measured_height(self):
        points = cloud()
        points[:,2] -= 5
        rim = (abs(points[:,0])>21) | (abs(points[:,1])>26)
        points[rim,2] -= 3
        # Only the centre is within 7 mm of plan. The rim is near the measured top.
        with self.assertRaisesRegex(ValueError,'기준 60%'):
            observe_item(item(),points[~rim],np.zeros(3))
        measured = observe_item(item(),points,np.zeros(3))
        np.testing.assert_allclose(measured['center'],[0,0],atol=.2)
        self.assertAlmostEqual(measured['top'],50.)
        with self.assertRaisesRegex(ValueError,'기준 60%'):
            observe_item(item(zone=BUFFER),points,np.zeros(3))

    def test_roof_recenter_excludes_floor_and_lower_neighbor(self):
        points = cloud()
        core = points[(abs(points[:,0])<=19) & (abs(points[:,1])<=24)] - [0,0,5]
        neighbor = item(center=[61,0],top=46)
        scene = np.vstack([core,points-[0,0,55],cloud(61)-[0,0,9]])
        with self.assertRaisesRegex(ValueError,'기준 60%'):
            observe_item(item(),scene,np.zeros(3),[neighbor])
        with self.assertRaisesRegex(ValueError,'깊이 부족'):
            observe_item(item(),points-[0,0,9],np.zeros(3))

    def test_moved_and_rotated_box(self):
        measured = observe_item(item(),cloud(9,-5,12),np.zeros(3))
        np.testing.assert_allclose(measured['center'],[9,-5],atol=.2)
        self.assertAlmostEqual(measured['yaw'],12,delta=2)
        validate_placement(measured,[],CONFIG)

    def test_hex_shoulders_excluded_from_roof(self):
        xy = np.mgrid[-35:36,-30:31].reshape(2,-1).T
        h = 52 - np.sqrt(3)*np.maximum(abs(xy[:,1])-26/np.sqrt(3),0)
        points = np.column_stack((xy@rotation(15)+[8,2],h))
        row = observe_item(item('HEX1',pose=1,top=52,yaw=7),points,np.zeros(3))
        np.testing.assert_allclose(row['center'],[8,2],atol=.2)
        self.assertAlmostEqual(row['yaw'],15,delta=2)

    def test_travel_profiles(self):
        from pick_one import TRANSIT_PROFILE
        from scanning import TRAVEL_SCALING, TRAVEL_ACCELERATION
        from front_return import plan_home
        from unittest.mock import Mock
        self.assertEqual(TRANSIT_PROFILE,(TRAVEL_SCALING,TRAVEL_ACCELERATION,.150))
        for options, speed in (({},.05),({'scan_speed':True},.12),
                               ({'scan_speed':True,'fine':True},.05)):
            motion = Mock()
            motion.wait.side_effect = TimeoutError()
            with self.assertRaises(TimeoutError):
                plan_home(motion,None,None,{},np.zeros(6),np.ones(6),**options)
            req = motion.plan.call_async.call_args.args[0].motion_plan_request
            self.assertEqual(req.max_velocity_scaling_factor,speed)
            self.assertEqual(req.max_acceleration_scaling_factor,.20 if speed==.12 else .05)

    def test_edge_candidates_only_for_loading(self):
        from packing import choices, inside, outline, support_ok
        region = np.float32(CONFIG['vertices_m'])*1000
        for buffer in (False, True):
            plans = choices(item(),region,[],fixed=True,buffer=buffer)
            self.assertTrue(plans)
            self.assertEqual(any(not inside(region,p) for r in plans for p in outline(r)),not buffer)
            self.assertTrue(all(support_ok(outline(r,True),[region]) for r in plans))

    def test_supported_overhang(self):
        validate_placement(item(center=[80,0]),[],CONFIG)
        validate_placement(item('HEX1',pose=1,center=[0,88],top=52),[],CONFIG)
        with self.assertRaises(ValueError):
            validate_placement(item('HEX1',pose=1,center=[0,92],top=52),[],CONFIG)

    def test_reject_boundary_overlap_and_unsupported_stack(self):
        for row,old in [(item(center=[91,0]),[]),(item(),[item(center=[50,0])]),
                        (item(z=55,top=110),[item()]),
                        (item(z=55,top=110,code='N1'),[item(code='F2')]),
                        (item(z=55,top=110,code='N1',center=[20,0]),[item()])]:
            with self.assertRaises(ValueError):
                validate_placement(row,old,CONFIG)
        validate_placement(item(z=55,top=110,code='N1',center=[6,0]),[item()],CONFIG)

    def partial_roofs(self):
        pts = cloud()
        center = pts[(abs(pts[:,0])<=19) & (abs(pts[:,1])<=24)]
        return (np.vstack((center, [[29,0,55],[-29,0,55]])),
                np.vstack((center, [[0,36,55],[0,-36,55]])))

    def test_commit_merges_complementary_roofs_once(self):
        job = Project.__new__(Project)
        job.rows = []
        job.data = dict(count=0,inflight={'number':2})
        sorter = SimpleNamespace(box_config=CONFIG,box=None,motion=None)
        roofs = self.partial_roofs()
        for pts in roofs:
            with self.assertRaisesRegex(ValueError,'면적 불일치'):
                observe_item(item(),pts,np.zeros(3))
        completed = []
        def save():
            if 'inflight' not in job.data:
                completed.append(job.data['count'])
        with patch.object(job,'save',side_effect=save), patch('sort_transfer.observe',side_effect=roofs) as read:
            job.commit(item(),sorter)
            self.assertEqual(read.call_count,2)
            self.assertEqual(completed,[1])
            self.assertEqual(job.data['count'],1)
            self.assertAlmostEqual(job.rows[0]['top'],55.)

    def test_stable_partial_roof_requires_fresh_support_before_stacking(self):
        a,_ = self.partial_roofs()
        plane = np.zeros(3)
        row = measure_box_roof(item(),plane,[],iter([a,a]).__next__)
        self.assertTrue(row['roof_recheck'])
        self.assertEqual(recheck_roofs([row],a,plane),set())
        self.assertEqual(recheck_roofs([row],cloud(x=7),plane),{2})
        self.assertEqual(recheck_roofs([row],cloud(),plane),set())

    def test_small_visible_roof_keeps_priority_and_requires_real_support(self):
        from sort_transfer import Area
        job = Project.__new__(Project)
        job.rows, job.preferred = [], {}
        job.data = dict(count=0,inflight={'number':2})
        sorter = SimpleNamespace(box_config=CONFIG,box=None,motion=None)
        plane = np.zeros(3)
        for half_span, can_stack in [(14,True), (8,False)]:
            job.rows.clear()
            job.data = dict(count=0,inflight={'number':2})
            pts = cloud()
            pts = pts[(np.abs(pts[:,:2]) <= half_span).all(axis=1)]
            with patch.object(job,'save'), patch('sort_transfer.observe',return_value=pts) as read:
                job.commit(item(code='N0'),sorter)
            self.assertEqual(read.call_count,2)
            self.assertTrue(job.rows[0]['roof_recheck'])
            self.assertFalse(job.rows[0].get('stack_locked'))
            plans = job.candidates(item(id=3,code='N0'), BOX, Area(CONFIG,pts), plane,
                                   cloud(), lambda *_: None)
            first = next(plans,None)
            self.assertEqual(bool(first and first[1]['z']), can_stack)

    def test_partial_roof_retry_is_bounded_and_rejects_motion(self):
        a,b = self.partial_roofs()
        for frames in ([a,b+[7,0,0]]*2, [a,b+[0,0,4]]*2):
            with self.assertRaisesRegex(ValueError,'4회 측정 후 중단'):
                measure_box_roof(item(),np.zeros(3),[],iter(frames).__next__)

    def test_partial_roof_does_not_mask_next_obstacle(self):
        a,b = self.partial_roofs()
        with self.assertRaisesRegex(ValueError,'예상 높이 위'):
            measure_box_roof(item(),np.zeros(3),[],iter([a,b+[0,0,20]]).__next__)

    def test_saved_target_survives_partial_roof_failure(self):
        job = Project.__new__(Project)
        job.rows = []
        job.data = dict(count=0,rows=job.rows,inflight={'number':2})
        job.preferred = {2:item(center=[-20.,0.])}
        job.emit = lambda data: None
        sorter = SimpleNamespace(box_config=CONFIG,box=None,motion=None)
        with tempfile.TemporaryDirectory() as td:
            job.path = Path(td)/'packing.json'
            job.record_target(item())
            saved = json.loads(job.path.read_text())['inflight']['placement']
            self.assertEqual(saved['target']['x_mm'],0.)
            self.assertEqual(saved['preferred']['x_mm'],-20.)
            a,b = self.partial_roofs()
            with patch('sort_transfer.observe',side_effect=[a,b+[7,0,0]]*2):
                with self.assertRaisesRegex(ValueError,'4회 측정'):
                    job.commit(item(),sorter)
            state = json.loads(job.path.read_text())
            self.assertEqual(state['rows'],[])
            record = state['inflight']['placement']
            self.assertNotIn('actual',record)
            self.assertEqual(len(record['measurements']),4)
            self.assertTrue(record['measurements'][-1]['partial_reason'])

    def test_low_margin_locks_column_only_after_repeat(self):
        from packing import boundary, checked_stack, choices, outline
        job = Project.__new__(Project)
        base = item(id=1)
        job.rows = [base]
        job.data = dict(count=1, inflight={'number':2})
        sorter = SimpleNamespace(box_config=CONFIG, box=None, motion=None)
        edge = float(outline(base)[:,0].max())
        target = item(z=55.,top=110.,code='N0',center=[edge-10,0.])
        reading = dict(target,center=[edge-6,0.],shift_mm=4.,turn_deg=0.)
        region = boundary(CONFIG)
        with self.assertRaises(ValueError):
            checked_stack([base,reading],region)
        for x in (edge,edge+1):
            with self.assertRaises(ValueError):
                validate_placement(dict(reading,center=[x,0.]),[base],CONFIG,post_release=True)
        with patch.object(job,'save'),patch('project_run.measure_box_roof',
                                             side_effect=[reading,reading]) as read:
            job.commit(target,sorter)
        self.assertEqual(read.call_count,2)
        rows = json.loads(json.dumps(job.rows))
        self.assertTrue(rows[-1]['stack_locked'])
        self.assertGreater(checked_stack(rows,region)[0]['center'][0],0)
        with self.assertRaisesRegex(ValueError,'추가 적재 금지'):
            checked_stack(rows+[dict(target,id=3,z=110.,top=165.)],region)
        options = choices(item(id=3,code='N0'),region,rows,fixed=True)
        self.assertTrue(options)
        self.assertTrue(all(o['z']==0 for o in options))

    def test_negative_uncertainty_margin_locks_after_repeat(self):
        from packing import boundary, checked_stack, choices
        job = Project.__new__(Project)
        job.rows = [item(id=1,center=[88.,0.])]
        job.data = dict(count=1,inflight={'number':2})
        sorter = SimpleNamespace(box_config=CONFIG,box=None,motion=None)
        target = item(z=55.,top=110.,code='N0',center=[88.,0.])
        valid = dict(target,center=[109.,0.],shift_mm=21.,turn_deg=0.)
        outside = dict(valid,center=[113.,0.],shift_mm=25.)
        region = boundary(CONFIG)
        with self.assertRaises(ValueError):
            checked_stack(job.rows+[valid],region)
        with patch.object(job,'save'),patch('project_run.measure_box_roof',
                                             return_value=outside) as read:
            with self.assertRaisesRegex(ValueError,'추정 중심'):
                job.commit(target,sorter)
            self.assertEqual(read.call_count,4)
            self.assertEqual(job.data['count'],1)
        with patch.object(job,'save'),patch('project_run.measure_box_roof',
                                             side_effect=[valid,outside,valid,valid]) as read:
            job.commit(target,sorter)
        self.assertEqual(read.call_count,4)
        self.assertTrue(job.rows[-1]['stack_locked'])
        state = checked_stack(job.rows,region)[0]
        self.assertLess(state['margin'],0)
        self.assertGreater(state['nominal_margin'],0)
        options = choices(item(id=3,code='N0'),region,job.rows,fixed=True)
        self.assertTrue(options)
        self.assertTrue(all(o['z']==0 for o in options))

    def test_hex_angle_noise_rechecks_and_commits_latest_once(self):
        job = Project.__new__(Project)
        job.rows = []
        job.data = dict(count=0, inflight={'number':2})
        sorter = SimpleNamespace(box_config=CONFIG, box=None, motion=None)
        target = item('HEX1', pose=1, yaw=30., top=52., code='N5')
        readings = [dict(target, center=[0., y], yaw=yaw, shift_mm=y, turn_deg=yaw-30)
                    for y, yaw in [(8.,23.), (10.,17.), (9.,19.)]]
        with patch.object(job, 'save'), patch('project_run.measure_box_roof',
                                               side_effect=readings) as read:
            job.commit(target, sorter)
        self.assertEqual(read.call_count, 3)
        self.assertEqual(job.data['count'], 1)
        self.assertEqual(job.rows[0]['center'], [0.,9.])
        self.assertEqual(job.rows[0]['yaw'], 19.)
        record = job.rows[0]['placement']
        self.assertEqual(record['target']['yaw_deg'], 30.)
        self.assertEqual(record['actual']['yaw_deg'], 19.)
        self.assertEqual(len(record['measurements']), 3)

    def test_commit_requires_agreement_then_records_actual(self):
        job = Project.__new__(Project)
        job.rows = []
        job.data = dict(count=0,inflight={'number':2})
        sorter = SimpleNamespace(box_config=CONFIG,box=None,motion=None)
        with patch.object(job,'save'), patch('sort_transfer.observe',side_effect=[
                cloud(9),cloud(15),cloud(9),cloud(15),cloud(9,1,10),cloud(9,2,10)]):
            with self.assertRaisesRegex(ValueError,'연속 실측'):
                job.commit(item(),sorter)
            self.assertEqual(job.data['count'],0)
            self.assertIn('inflight',job.data)
            job.commit(item(),sorter)
            self.assertEqual(job.data['count'],1)
            self.assertNotIn('inflight',job.data)
            np.testing.assert_allclose(job.rows[0]['center'],[9,2],atol=.2)
            self.assertAlmostEqual(job.rows[0]['yaw'],10,delta=2)
            record = job.rows[0]['placement']
            self.assertEqual(record['target']['y_mm'],0.)
            self.assertAlmostEqual(record['actual']['y_mm'],2.,delta=.2)
            self.assertAlmostEqual(record['measurements'][-1]['delta']['x_mm'],9.,delta=.2)
