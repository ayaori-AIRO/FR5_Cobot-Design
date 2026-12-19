"""Offline checks of physical batch ordering and lateral placement clearance."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from loading_collision import Solid, SolidIndex, check_pose
from packing import BOX, LOADING_GAP_MM, choices, outline, priority, rotation
from project_run import Project, normal_columns, rank_loading


REGION = np.float32([[-100,-100],[100,-100],[100,100],[-100,100]])


def box(i, code):
    return dict(id=i,shape='B4',code=code,pose=0,yaw=0.,center=[0.,0.])


class LoadingSpacingTest(unittest.TestCase):
    def test_active_column_survives_new_heavy_and_side_fallback(self):
        region = REGION * 2
        rows = [dict(box(1,'N0'),z=0.,top=70.),
                dict(box(2,'N0'),z=70.,top=140.),
                dict(box(3,'H1'),center=[120.,100.],z=0.,top=70.)]
        def ranked():
            plans = choices(box(10,'N0'),region,rows,fixed=True,gap=LOADING_GAP_MM)
            rank_loading(plans,region,None,rows)
            phases = [p['column_phase'] for p in plans]
            self.assertEqual(phases,sorted(phases))
            return plans
        plans = ranked()
        self.assertEqual(plans[0]['z'],140.)
        adjacent = next(p for p in plans if p['column_phase'] == 3)
        self.assertAlmostEqual(max(map(abs,adjacent['center'])),68.,places=3)
        rows.append(dict(adjacent,id=4))
        self.assertEqual(normal_columns(rows,region),(1,3))
        plans = ranked()
        self.assertEqual(plans[0]['z'],140.)
        self.assertEqual(next(p for p in plans if p['column_phase'] != 1)['column_phase'],2)
        rows.extend([dict(box(5,'N0'),z=140.,top=210.),
                     dict(box(6,'N0'),z=210.,top=280.),
                     dict(box(7,'H2'),center=[-110.,0.],z=0.,top=70.)])
        self.assertEqual(normal_columns(rows,region),(2,None))
        self.assertEqual(ranked()[0]['column_id'],3)

    def test_heavy_base_counts_as_one_and_first_fallback_keeps_target(self):
        rows = [dict(box(1,'H1'),center=[100.,0.],z=0.,top=70.),
                dict(box(2,'N0'),center=[32.,0.],z=0.,top=70.)]
        self.assertEqual(normal_columns(rows,REGION*2),(0,1))
        for i in range(1,4):
            rows.append(dict(box(i+2,'N0'),center=[100.,0.],z=i*70.,top=(i+1)*70.))
        self.assertEqual(normal_columns(rows,REGION*2),(1,None))

    def test_visible_heavy_before_inspection(self):
        job = Project.__new__(Project)
        job.data, job.rows = dict(count=0), []
        job.configs = {BOX:dict(vertices_m=(REGION/1000).tolist())}
        for first in ('unknown','conflict'):
            codes = {1:first, 2:'N0', 3:'H3'}
            job.specs = {i:box(i, code) for i,code in codes.items()}
            with patch('project_run.batch',return_value=([],[])) as batch:
                self.assertEqual(job.order([1,2,3],codes),[3,1,2])
                self.assertEqual(batch.call_args.kwargs['gap'],2.)
                self.assertEqual(priority(job.items[1]),0)

    def test_four_layers_then_another_column_before_floor(self):
        from packing import checked_stack
        from project_run import rank_loading
        region = REGION * 1.6
        for base_code in ('N0', 'H1'):
            rows = [dict(box(1,base_code),center=[-65.,0.],z=0.,top=70.)]
            for n in (2,3,4):
                plans = choices(box(n,'N0'),region,rows,fixed=True,gap=LOADING_GAP_MM)
                rank_loading(plans,region,None,rows)
                self.assertEqual(plans[0]['z'],70*(n-1))
                rows.append(plans[0])
            self.assertEqual([r['layer'] for r in checked_stack(rows,region)], [1,2,3,4])
            plans = choices(box(5,'N0'),region,rows,fixed=True,gap=LOADING_GAP_MM)
            self.assertTrue(plans and all(p['z']==0 for p in plans))
            rows.append(dict(box(5,'N0'),center=[65.,0.],z=0.,top=70.))
            plans = choices(box(6,'N0'),region,rows,fixed=True,gap=LOADING_GAP_MM)
            rank_loading(plans,region,None,rows)
            self.assertEqual(plans[0]['z'],70.)
            self.assertTrue(all(p['z']<=70 for p in plans))
            self.assertTrue(all(p['z']==0 for p in choices(box(6,'H2'),region,rows,fixed=True)))

    def test_bridge_uses_longest_support_chain_even_with_different_heights(self):
        from packing import checked_stack
        def block(i,x,z,h):
            return dict(box(i,'N0'),shape='BOX',size_mm=[40.,60.,h],
                        center=[x,0.],z=z,top=z+h)
        rows = [block(i,-22.,20.*i,20.) for i in range(3)]
        rows.append(block(3,22.,0.,60.))
        bridge = dict(block(4,0.,60.,25.),size_mm=[90.,60.,25.])
        rows.append(bridge)
        report = checked_stack(rows,REGION)
        self.assertEqual(len(report[-1]['parts']),2)
        self.assertEqual(report[-1]['layer'],4)
        self.assertFalse(any(p['z']==85 for p in choices(box(5,'N0'),REGION,rows,fixed=True)))

    def test_neighbour_on_rotated_tray_and_stacking(self):
        for angle in (0., 13.):
            region = np.float32(REGION@rotation(angle))
            base = dict(box(1,'H1'),yaw=angle,z=0,top=70)
            plans = choices(box(2,'H2'),region,[base],fixed=True,gap=LOADING_GAP_MM)
            local = np.array([p['center'] for p in plans])@rotation(angle).T
            self.assertAlmostEqual(np.max(abs(local),axis=1).min(),68.,places=3)
            stacked = choices(box(2,'N0'),region,[base],fixed=True,gap=LOADING_GAP_MM)
            self.assertTrue(any(p['z']==70 and np.allclose(p['center'],0) for p in stacked))
            first = choices(box(1,'H1'),region,[],fixed=True,gap=LOADING_GAP_MM)[0]
            self.assertAlmostEqual(np.max(abs(outline(first)@rotation(angle).T)),100.,places=3)

    def test_longer_roof_search_keeps_the_load_inside_the_tray(self):
        base = dict(box(1,'N0'),z=0,top=70,center=[61.,0.])
        plans = choices(box(2,'N0'),REGION,[base],fixed=True,gap=LOADING_GAP_MM)
        extra = [p for p in plans if p['z'] and
                 np.linalg.norm(np.subtract(p['center'],base['center'])) > 10]
        self.assertTrue(extra)
        self.assertTrue(all(abs(outline(p)).max() <= 100 for p in extra))

    def test_retry_residual_high_points_only_with_two_positive_roofs(self):
        from types import SimpleNamespace
        job = Project.__new__(Project)
        job.rows = [dict(box(1,'N0'),zone=BOX,z=0,top=70)]
        sorter = SimpleNamespace(box=None,box_config=dict(plane=[0,0,0]),motion=None)
        roof = np.array([[x,0.,70.] for x in range(-4,5)])
        high = np.vstack((roof,[0,0,78]))
        for last, blocked in [(roof,False),(high,True),(np.empty((0,3)),True)]:
            with patch.object(job,'verify_scene'), patch('sort_transfer.observe',
                    side_effect=[high,high,high,roof,last]) as capture:
                scene = job.box_scene(sorter,retry_roof=True)
                self.assertEqual(capture.call_count,5)
                self.assertEqual(78 in scene.obstacles[:,2],blocked)

    def test_nearby_roof_angle_before_floor(self):
        from sort_transfer import Area
        job = Project.__new__(Project)
        job.preferred = {}
        job.rows = [dict(box(1,'N0'),zone=BOX,z=0,top=70)]
        item = box(2,'N0')
        roof = dict(item,z=70,top=140,score=1)
        floor = dict(item,z=0,top=70,center=[67.,67.],score=1)
        scene = Area(dict(plane=[0,0,0],vertices_m=(REGION/1000).tolist()),np.empty((0,3)))
        payload = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        with patch('project_run.choices',return_value=[roof,dict(roof,yaw=90.),floor]), \
                patch('project_run.measured_support',side_effect=[False,True]):
            _, goal = next(job.candidates(item,BOX,scene,np.zeros(3),payload,lambda *_: None))
        self.assertEqual(goal['z'],70)
        self.assertEqual(goal['yaw']%180,90)

    def test_gripper_lateral_only(self):
        solid = Solid(dict(box(1,'H1'),z=0,top=70),[0,0,0])
        solids = SolidIndex([solid])
        cube = np.array(list(product((-1.,1.),repeat=3)))
        def check(x,z,gap):
            tool = (cube+[x,0,z],[slice(None)])
            check_pose('배치',np.eye(4),solids,tool,tool_gap=gap)
        check(35.,30.,0.)
        with self.assertRaisesRegex(ValueError,'그리퍼'):
            check(35.99,30.,2.)
        check(36.,30.,2.)
        check(0.,71.,2.)
