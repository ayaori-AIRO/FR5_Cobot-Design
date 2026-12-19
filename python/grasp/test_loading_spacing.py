"""Offline checks of physical batch ordering and lateral placement clearance."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from loading_collision import Solid, SolidIndex, check_pose
from packing import BOX, LOADING_GAP_MM, choices, outline, priority, rotation
from project_run import Project


REGION = np.float32([[-100,-100],[100,-100],[100,100],[-100,100]])


def box(i, code):
    return dict(id=i,shape='B4',code=code,pose=0,yaw=0.,center=[0.,0.])


class LoadingSpacingTest(unittest.TestCase):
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
