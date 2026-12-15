"""Offline geometry regressions. No ROS graph needed."""
import unittest

import numpy as np

from hex_tilt_preview import section, pad_profile, dense_ends
from tilt_geometry import candidates, evaluate, MARGIN


class TiltTest(unittest.TestCase):
    def setUp(self):
        x, y = np.mgrid[-55:56, -40:41]
        z = np.sqrt(3)*(40-np.maximum(0, np.abs(y)-20))
        self.pts = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        self.plane = np.zeros(3)
        self.data = section(self.pts, self.plane)

    def test_symmetric_approaches(self):
        profile = pad_profile()
        self.assertLess(evaluate(self.data[1], profile)[0], 0.)
        choices = candidates(self.data, self.plane, np.empty((0,3)), profile)
        self.assertEqual({c[1] for c in choices}, {-1, 1})
        for _, sign, pre, goal, q, _ in choices:
            self.assertAlmostEqual(np.linalg.det(goal[:3, :3]), 1.)
            self.assertAlmostEqual(goal[2, 0], sign*.5)
            np.testing.assert_allclose(pre[:3, 3]-goal[:3, 3], -.11*goal[:3, 2])
            self.assertTrue(0 < q < .93)

    def test_obstacle_at_one_flange(self):
        profile = pad_profile()
        first = candidates(self.data, self.plane, np.empty((0,3)), profile)[0]
        target = first[3]
        obstacle = target[:3, 3]*1000+target[:3, 2]*10
        other = candidates(self.data, self.plane, obstacle[None], profile)
        self.assertEqual([c[1] for c in other], [-first[1]])
        self.assertGreaterEqual(other[0][0], MARGIN)

    def test_short_roof_with_consistent_ends(self):
        x, _, z = self.pts.T
        pts = self.pts[(abs(x) <= 43) | (z < 62)]
        data = section(pts, self.plane)
        self.assertAlmostEqual(data[2], self.data[2], delta=2)
        np.testing.assert_allclose(data[4], [0, 0], atol=1)
        # An end missing from the middle slice makes the axis uncertain.
        x, _, z = pts.T
        self.assertIsNone(section(pts[~((x > 40) & (z > 50) & (z < 61))], self.plane))

    def test_dense_end_faces_with_outliers(self):
        y = np.linspace(-10, 10, 50)
        strip = np.column_stack((np.full(len(y), 34.), y))
        tail = np.column_stack((np.linspace(39, 54, 20), y[:20]))
        args = (np.array([1., 0]), np.array([0., 1]), 0., 30., np.array([-30., 30.]))
        cloud = np.vstack((-strip, strip, tail))
        np.testing.assert_allclose(dense_ends(cloud, *args), [-34., 34.])
        self.assertIsNone(dense_ends(np.vstack((-strip, tail)), *args))
        self.assertIsNone(dense_ends(np.vstack((-strip, strip*[1, .1])), *args))

    def test_missing_slope(self):
        self.assertIsNone(section(self.pts[self.pts[:, 1] > -19], self.plane))


class CycleTest(unittest.TestCase):
    def test_vertical_lift_and_release(self):
        from tilt_rviz import cycle
        from scipy.spatial.transform import Rotation
        target = np.eye(4)
        target[:3, :3] = Rotation.from_euler('y', 30, degrees=True).as_matrix()
        target[:3, 3] = [.6, -.1, .23]
        above = target.copy()
        above[:3, 3] -= .11*target[:3, 2]
        front = np.eye(4)
        legs = cycle(front, above, target, .32)
        np.testing.assert_allclose((legs[2][1]-target)[:3, 3], [0, 0, .05])
        np.testing.assert_allclose(legs[2][1][:3, :3], target[:3, :3])
        for i, pose in enumerate([above, target, None, target, above, front]):
            if pose is not None:
                np.testing.assert_allclose(legs[i][1], pose)
        self.assertEqual([l[2] for l in legs], [0., 0., .32, .32, 0., 0.])
        self.assertEqual([l[3] for l in legs], [None, .32, None, 0., None, None])
