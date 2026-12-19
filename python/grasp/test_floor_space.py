"""Offline tray ranking and diagnostic capture. No robot or camera."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from clearance_review import readings, review_opening
from floor_space import FloorSpace
from loading_collision import Solid
from packing import BOX, SIZES, choices, outline
from project_run import Project, rank_loading
from sort_transfer import Area


REGION = np.float32([[0,0],[300,0],[300,200],[0,200]])


def box(x, y, **fields):
    row = dict(id=1, shape='BOX', size_mm=[60,60,50], pose=0, yaw=0, center=[x,y],
               code='H1', zone=BOX, z=0, top=50, score=0)
    return dict(row, **fields)


class RankingTest(unittest.TestCase):
    def test_first_far_corner_then_adjacent(self):
        existing = []
        for _ in range(2):
            plans = choices(box(0,0), REGION, existing, fixed=True)
            rank_loading(plans,REGION,None,existing)
            existing.append(plans[0])
        np.testing.assert_allclose(existing[0]['center'],[270,170],atol=.01)
        self.assertAlmostEqual(np.linalg.norm(np.subtract(existing[0]['center'],
                                                          existing[1]['center'])),60,places=2)

    def test_continuous_floor_beats_split_and_preferred(self):
        rows = [box(30,30)]
        middle = box(150,100,size_mm=[60,200,50],score=999)
        edge = dict(middle,center=[270,100],score=0)
        plans = [middle,edge]
        rank_loading(plans,REGION,middle,rows)
        self.assertIs(plans[0],edge)

    def test_compare_both_rotations(self):
        # At the same centre one orientation leaves a narrow strip at the edge.
        rows = [box(30,30)]
        short = box(150,155,size_mm=[40,90,50],yaw=90)
        long = dict(short,yaw=0)
        plans = [short,long]
        rank_loading(plans,REGION,None,rows)
        self.assertIs(plans[0],long)

    def test_capacity_capped_per_spec_and_zero_after_reservation(self):
        for left in range(6):
            space = FloorSpace(REGION,[],left)
            self.assertEqual(space.capacity(space.free),len(SIZES)*left)
            self.assertEqual(space.capacity(np.zeros_like(space.free)),0)


class ReviewTest(unittest.TestCase):
    def test_projection_and_height(self):
        poly = outline(box(0,0))
        points = np.array([[0,0,0],[28,0,58],[37,0,59],[42,0,59],[30,0,56]],float)
        result = readings(points,np.zeros(3),poly,50)
        self.assertEqual(result['point_indices'],[1,2])
        self.assertEqual(result['signed_distance_mm'],[-2.,7.])
        self.assertEqual(result['inside_count'],1)
        self.assertEqual(readings(points,np.zeros(3),poly,0)['unknown_count'],1)

    def test_two_new_readings_shared_and_never_unblock(self):
        job = Project.__new__(Project)
        job.rows, job.preferred = [], {}
        sorter = Mock()
        sorter.motion.stop.is_set.return_value = False
        sorter.box_config = dict(plane=[0,0,0],vertices_m=(REGION/1000).tolist())
        area = Area(sorter.box_config,np.array([[137.,100.,20.]]))
        item = box(100,100)
        payload = np.column_stack((outline(item),np.full(4,50.)))
        legs = [('test',np.eye(4),0)]*3
        empty = np.empty((0,3))
        with tempfile.TemporaryDirectory() as folder, patch('project_run.choices',return_value=[item]), \
                patch('sort_transfer.observe',side_effect=[empty,empty]) as capture, \
                patch.object(job,'solids',return_value=(Solid(box(500,500),area.plane),)), \
                patch('sort_transfer.verify_pick_solids'), patch('sort_transfer.build_route') as build:
            job.folder = Path(folder)
            with self.assertRaisesRegex(ValueError,'배치 불가'):
                job.plan(item,None,BOX,area,area.plane,payload,empty,sorter,None,legs,[])
            self.assertEqual(capture.call_count,2)
            build.assert_not_called()
            events = [json.loads(line) for line in (job.folder/'placement_candidates.jsonl').read_text().splitlines()]
            self.assertEqual(len(events),2)
            data = events[0]['clearance_10mm']
            self.assertEqual(data['file'],events[1]['clearance_10mm']['file'])
            self.assertEqual([r['count'] for r in data['samples']],[1,0,0])
            results = list(review_opening(job.folder/'placement_candidates.jsonl'))
            self.assertEqual(len(results), 2)
            self.assertIsNone(results[0]['opening_error'])
            with np.load(job.folder/data['file']) as points:
                np.testing.assert_equal(points['initial'],area.obstacles)
