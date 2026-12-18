"""Offline tests for EXECUTE routing. No hardware or ROS node."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import sort_transfer as s


class SortTest(unittest.TestCase):
    def test_cruise_height_uses_segment_not_entire_scene(self):
        path = np.array([[0.,0.], [0.,0.], [500.,0.]])
        points = np.array([[250.,400.,380.], [250.,49.,120.], [0.,0.,50.]])
        self.assertEqual(s.corridor_height(points,path,40.),120.)
        self.assertEqual(s.corridor_height(points[:1],path,40.),0.)
        self.assertEqual(s.corridor_height(points[:0],path,40.),0.)

    def verify_segment(self, stage, points):
        def pose(joints):
            m = np.eye(4)
            m[:3,3] = [joints[0],0.,.2]
            return m
        samples = [SimpleNamespace(positions=[x]+[0.]*(len(s.JOINTS)-1)) for x in (0.,.2)]
        tr = SimpleNamespace(joint_trajectory=SimpleNamespace(joint_names=s.JOINTS,points=samples))
        piece = np.array([[-10.,-10.,-100.],[10.,10.,0.]])
        load = np.array([[-25.,-25.,50.],[25.,25.,90.]])
        with patch.object(s,'parts',return_value=[piece]), patch.object(s,'flange',side_effect=pose):
            s.verify_transfer(('경로',pose([.2]),0.,tr),stage,pose([0.]),load,
                              np.zeros(3),np.zeros(3),np.array(points),0.,load)

    def test_high_stack_outside_path_and_obstacle_at_midpoint(self):
        for stage in (1,2,5,6,7):
            with self.subTest(stage=stage):
                self.verify_segment(stage,[[100.,400.,380.]])
                with self.assertRaisesRegex(ValueError,'높이 부족|후퇴 여유 부족'):
                    self.verify_segment(stage,[[100.,0.,380.]])

    def test_post_release_margin_and_collision(self):
        self.verify_segment(5,[[0.,0.,90.]])
        with self.assertRaisesRegex(ValueError,'그리퍼 간섭'):
            self.verify_segment(5,[[0.,0.,91.]])
        with self.assertRaisesRegex(ValueError,'높이 부족'):
            self.verify_segment(1,[[100.,30.,45.]])

    def test_order(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'labels.json'
            rows = [dict(id=i, code=c, hits=[dict(code=c, similarity=.95, view='top')]) for i, c in enumerate(('H3', 'unknown', 'F1', 'conflict'), 1)]
            path.write_text(json.dumps(dict(objects=rows)))
            order, _ = s.labels(path.parent, [3, 4, 2, 1])
            self.assertEqual(order, [4, 2, 3, 1])
            with self.assertRaises(ValueError):
                s.labels(path.parent, [1, 2])
            with self.assertRaises(ValueError):
                s.destination('X1')
            rows[0]['hits'][0]['similarity'] = .7002
            path.write_text(json.dumps(dict(objects=rows)))
            with self.assertRaisesRegex(ValueError, '라벨 근거 부족'):
                s.labels(path.parent, order)

    def test_inspection_and_continue(self):
        obj = s.Sorter.__new__(s.Sorter)
        obj.codes = {1:'unknown', 2:'conflict', 3:'unknown', 4:'H1', 5:'F4', 6:'N3'}
        obj.pub, obj.confirm = Mock(), Mock(return_value='A')
        obj.start = obj.front = obj.box_config = obj.box = obj.motion = None
        obj.fixed = obj.config = obj.wrist = obj.buffer = None
        obj.reserved = {s.BUFFER:[], s.BOX:[]}
        empty = np.empty((0, 3))
        def plan(planner, name, *args):
            return SimpleNamespace(name=name, placed=np.ones((1, 3)), display=name)
        with patch.object(s, 'observe', return_value=empty), \
                patch.object(s, 'survey', return_value=s.Area({}, empty)), \
                patch.object(s, 'plan_transfer', side_effect=plan), patch.object(s, 'deliver') as deliver:
            for i, result in enumerate(('unknown', 'conflict', 'F2', None, None, None), 1):
                dispatch = obj.prepare(i, None, None, None, None, empty, 'original', [], [1] if result else [])
                self.assertEqual(dispatch(dict(code=result) if result else None, 63), i > 2)
            self.assertEqual([c.args[0].name for c in deliver.call_args_list], [s.BUFFER, s.BOX, s.BUFFER, s.BOX])
            self.assertEqual([len(v) for v in obj.reserved.values()], [2, 2])
            self.assertEqual(obj.confirm.call_count, 12)
            obj.confirm.return_value = ''
            with self.assertRaisesRegex(ValueError, '취소'):
                obj.prepare(4, None, None, None, None, empty, None, [], [])
            self.assertEqual(deliver.call_count, 4)

    def test_occupied_area_and_height(self):
        area = s.Area(dict(plane=[0, 0, .05], vertices_m=[
            [.4, .3, .05], [.6, .3, .05], [.6, .55, .05], [.4, .55, .05]]), np.empty((0, 3)))
        payload = np.array([[650+x, y, 0] for x in (-22, 22) for y in (-22, 22)])
        move = next(s.placements(payload, np.zeros(3), area))
        placed = payload @ move[:3,:3].T + move[:3,3]*1000
        np.testing.assert_allclose(placed[:, 2], 51.5)
        area.obstacles = placed
        second = next(s.placements(payload, np.zeros(3), area))
        self.assertFalse(np.allclose(second, move))
        area.obstacles = np.mgrid[400:601:15,300:551:15,0:1].reshape(3, -1).T
        self.assertEqual(list(s.placements(payload, np.zeros(3), area)), [])

    def test_floor_detection(self):
        y, x = np.indices((32, 32))
        camera = SimpleNamespace(origin=np.array([0, 0, 1]), signature={},
                                 rays=np.dstack((x*.01, y*.01, -np.ones_like(x))))
        config = dict(camera={}, plane=[0, 0, 0],
                      vertices_m=[[0,0,0],[.31,0,0],[.31,.31,0],[0,.31,0]], corners=[[0,0],[31,0],[31,31],[0,31]])
        z = np.ones_like(x, dtype=float)
        z[10:15, 10:15] = .9
        z[20:25, 20:25] = 0
        points = s.recover_floor(camera, z, config)
        pickup = s.recover_floor(camera,z,config,repick=True)
        self.assertEqual(len(points)-len(pickup),25)
        self.assertEqual(np.count_nonzero(pickup[:,2]>90),25)
        self.assertEqual(np.count_nonzero(pickup[:,0]>=200),25)
        self.assertAlmostEqual(max(points[:, 2]), 100)
        self.assertTrue(np.any(points[:, 0] >= 200))
        with self.assertRaises(ValueError):
            s.recover_floor(camera, z*0, config)

    def test_release_only_after_verified_arrival(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        motion.feedback.at_rest.return_value = np.eye(4), None
        route = s.Route('test', [('step', np.eye(4), 0., i) for i in range(5)], None, None, None, None)
        with patch.object(s, 'wait_arrival'), patch.object(s, 'check_held'), patch('time.sleep'), \
                patch.object(s, 'grip') as release, patch.object(s, 'check_closure') as closure, \
                patch.object(s, 'opening', return_value=100), patch.object(s, 'gripper_state', return_value=1):
            closure.side_effect = ValueError('blocked')
            with self.assertRaisesRegex(ValueError, 'blocked'):
                s.deliver(route, motion, None, 75)
            release.assert_not_called()
            closure.side_effect = None
            s.deliver(route, motion, None, 75)
            release.assert_called_once_with(None)
            self.assertEqual(motion.execute_checked.call_args.args[0], 4)

