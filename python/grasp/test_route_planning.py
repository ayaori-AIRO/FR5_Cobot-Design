import unittest
from threading import Event
from unittest.mock import Mock

import numpy as np

from route_planning import PartialPathError, RouteSearch, diverse, remaining_branches


class RoutePlanningTests(unittest.TestCase):
    def setUp(self):
        self.stop = Event()
        self.search = RouteSearch(self.stop)
        self.fn = Mock(return_value={'path': [1]})
        self.planner = Mock()

    def leg(self, angle=0, transit=False, distance=10, x=0, joint=0):
        goal = np.eye(4)
        goal[0, 3] = x
        return self.search.leg(self.fn, self.planner, [joint]*6, goal, angle,
                               distance, transit=transit)

    def test_exact_match_only_and_independent_results(self):
        self.leg()['path'].append(2)
        self.assertEqual(self.leg()['path'], [1])
        self.leg(angle=1)
        self.leg(transit=True)
        self.leg(distance=11)
        self.leg(x=.001)
        self.leg(joint=.001)
        self.assertEqual(self.fn.call_count, 6)
        self.assertEqual(self.search.stats['hits'], 1)

    def test_obstacle_snapshot_and_release_are_separate(self):
        points = np.ones((3,3))
        first = self.search.obstacle_tree(points)
        self.assertIs(first, self.search.obstacle_tree(points.copy()))
        self.assertIsNot(first, self.search.obstacle_tree(points, released=True))
        points[0,0] = 2
        self.assertIsNot(first, self.search.obstacle_tree(points))
        self.assertEqual(first.data[0,0], 1)
        self.assertIsNone(self.search.obstacle_tree(points[:0]))
        scene = object()
        self.search.masks_for(scene)['key'] = True
        self.assertTrue(self.search.masks_for(scene))
        self.assertFalse(self.search.masks_for(object()))

    def test_failed_branch_logs_its_own_times(self):
        import json
        import tempfile
        from pathlib import Path
        self.leg()
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError), self.search.measure('H','적재함',Path(folder),13):
                list(self.search.candidates(iter([1,2])))
                with self.search.stage('collision_s'):
                    raise ValueError('간섭')
            row = json.loads((Path(folder)/'route_timing.jsonl').read_text())
        self.assertEqual(row['planning_s'], 0)
        self.assertGreater(row['collision_s'], 0)
        self.assertGreater(row['candidate_s'], 0)
        self.assertEqual(row['id'], 13)

    def test_partial_path_is_skipped(self):
        self.fn.side_effect = PartialPathError('직선 경로 실패 0.892')
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, '0.892'):
                self.leg()
        self.assertEqual(self.fn.call_count, 1)
        self.assertEqual(self.search.stats['skips'], 1)

    def test_timeout_is_not_cached(self):
        self.fn.side_effect = [ValueError('MoveIt 계획 시간 초과'), 42]
        with self.assertRaisesRegex(ValueError, '시간 초과'):
            self.leg()
        self.assertEqual(self.leg(), 42)

    def test_stop_precedes_cache(self):
        self.leg()
        self.stop.set()
        with self.assertRaisesRegex(ValueError, '중단 요청'):
            self.leg()

    def test_count_each_id_once(self):
        rows = [dict(id=i, code='H1') for i in range(5)]
        self.assertEqual(remaining_branches(22, rows[:4], rows[:2]), ['H','N','F'])
        self.assertEqual(remaining_branches(22, rows, rows[:2]), ['N','F'])
        self.assertEqual(remaining_branches(10, rows, []), ['H','N','F'])
        with self.assertRaises(ValueError):
            remaining_branches(22, rows, [dict(id=6, code='H3')])

    def test_distinct_sites_first_without_losing_candidates(self):
        plans = [dict(z=0, center=[x,0]) for x in [0,2,10,12,20,30,40,50]]
        self.assertEqual([p['center'][0] for p in diverse(plans)], [0,10,20,30,40,2,12,50])
