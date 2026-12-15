import unittest
from unittest.mock import patch
import numpy as np
from end_preview import end_plan


class EndPreviewTest(unittest.TestCase):
    def setUp(self):
        self.data = (0, 52., 74., None, np.zeros(2))
        self.points = np.array([[s*37, y, z] for s in (-1, 1)
                                for y in range(-9,10) for z in range(21,51)])
        self.empty = np.empty((0,3))

    def plan(self, pts):
        with patch('end_preview.draw'):
            return end_plan(self.data, np.zeros(3), pts, self.empty, 'unused')

    def test_vertical(self):
        _, sign, above, goal, q, _ = self.plan(self.points)[0]
        self.assertEqual(sign, 0)
        np.testing.assert_allclose(goal[:3,:3], np.diag([1,-1,-1]))
        np.testing.assert_allclose(above[:3,3]-goal[:3,3], [0,0,.11])
        self.assertGreater(q, 0)

    def test_partial(self):
        self.assertFalse(self.plan(self.points[self.points[:,0] > 0]))

    def test_obstructed(self):
        self.assertFalse(self.plan(np.vstack((self.points, [44,0,39]))))

    def test_long(self):
        self.data = (0, 52., 95., None, np.zeros(2))
        self.assertFalse(self.plan(self.points))

    def test_live_sweep_in_flange_frame(self):
        from end_preview import check_end_target
        _, _, _, goal, q, _ = self.plan(self.points)[0]
        for flip in (1, -1):
            pose = goal @ np.diag([flip, flip, 1, 1])
            check_end_target(self.points, pose, 74., q)
            with self.assertRaisesRegex(ValueError, '중첩'):
                check_end_target(np.array([[44., 0., 39.]]), pose, 74., q)

    def test_live_height_matches_preview_and_mesh(self):
        from end_preview import check_end_target, parts, pad_tip_reach
        _, _, _, goal, q, _ = self.plan(self.points)[0]
        self.assertAlmostEqual(pad_tip_reach(q), max(list(parts(q))[2][:, 2]), places=3)
        for z, blocked in ((10., False), (46., True)):
            obstacle = np.array([[44., 0., z]])
            self.assertEqual(not self.plan(np.vstack((self.points, obstacle))), blocked)
            if blocked:
                with self.assertRaisesRegex(ValueError, '중첩'):
                    check_end_target(obstacle, goal, 74., q)
            else:
                check_end_target(obstacle, goal, 74., q)
