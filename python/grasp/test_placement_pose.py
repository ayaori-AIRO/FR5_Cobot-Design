"""Offline checks. No live robot or camera."""
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

from packing import BOX, BUFFER, rotation
from placement_pose import (carried, confirm_carry, grasp_alignment,
                            observe_item, validate_placement)
from project_run import Project, rigid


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

    def test_commit_requires_agreement_then_records_actual(self):
        job = Project.__new__(Project)
        job.rows = []
        job.data = dict(count=0,inflight={'number':2})
        sorter = SimpleNamespace(box_config=CONFIG,box=None,motion=None)
        with patch.object(job,'save'), patch('sort_transfer.observe',side_effect=[
                cloud(9),cloud(15),cloud(9,1,10),cloud(9,2,10)]):
            with self.assertRaisesRegex(ValueError,'연속 실측'):
                job.commit(item(),sorter)
            self.assertEqual(job.data['count'],0)
            self.assertIn('inflight',job.data)
            job.commit(item(),sorter)
            self.assertEqual(job.data['count'],1)
            self.assertNotIn('inflight',job.data)
            np.testing.assert_allclose(job.rows[0]['center'],[9,2],atol=.2)
            self.assertAlmostEqual(job.rows[0]['yaw'],10,delta=2)
