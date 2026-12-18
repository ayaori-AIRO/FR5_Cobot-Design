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

    def test_round_object_cannot_use_hex_approach(self):
        self.assertIsNotNone(self.data)
        self.assertIsNone(section(self.pts,self.plane,spec=dict(shape='C2',pose=0)))
        self.assertIsNotNone(section(self.pts,self.plane,spec=dict(shape='HEX3',pose=1)))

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

    def test_grasp_markers_follow_both_tilt_poses(self):
        from grasp_planning import tilted_markers
        profile = pad_profile()
        for choice in candidates(self.data, self.plane, np.empty((0, 3)), profile):
            _, sign, _, goal, _, _ = choice
            left, a, right, b, center, arrow, _ = tilted_markers(1, self.data, choice, profile)
            axis = a.get_center()-b.get_center()
            np.testing.assert_allclose(axis*1000, goal[:3, 0]*self.data[1], atol=.001)
            self.assertAlmostEqual(axis[2]/np.linalg.norm(axis), sign*.5)
            np.testing.assert_allclose((left.get_center()+right.get_center())/2, center.get_center(), atol=1e-12)
            direction = center.get_center()-arrow.get_center()
            np.testing.assert_allclose(direction/np.linalg.norm(direction), goal[:3, 2], atol=1e-8)

    def test_tilt_display_without_vertical_candidate(self):
        from types import SimpleNamespace
        from grasp_planning import markers
        objects = [dict(id=2, grasp=None), dict(id=1, grasp=None)]
        clouds = [SimpleNamespace(points=np.zeros((20, 3))), SimpleNamespace(points=self.pts/1000)]
        # Keep the unrelated object far from the tilt path.
        clouds[0].points[:, 0] += .5
        self.assertEqual(len(list(markers(objects, clouds, self.plane))), 7)

    def test_failed_tilt_uses_vertical_display(self):
        from types import SimpleNamespace
        from grasp_planning import markers
        g = dict(tip_center_mm=[0, 0, 20], top_center_mm=[0, 0, 50], closing_yaw_deg=0,
                 contacts_mm=[[-20, 0, 20], [20, 0, 20]])
        clouds = [SimpleNamespace(points=self.pts*.00075)]
        result = list(markers([dict(id=1, grasp=g)], clouds, self.plane))
        np.testing.assert_allclose(result[-1].get_center()[:2], [0, 0], atol=1e-8)
        self.assertEqual(len(result), 8)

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

    def test_refined_end_tolerance(self):
        from unittest.mock import patch
        x, _, z = self.pts.T
        pts = self.pts[((abs(x) <= 43) | (z < 62)) & ~((x > 49) & (z > 50) & (z < 61))]
        for delta, accepted in ((3.029, True), (3.5, True), (3.501, False)):
            ends = [np.array([-52., 52.-delta]), np.array([-52., 52.])]
            with self.subTest(delta=delta), patch('tilt_geometry.dense_ends', side_effect=ends) as refine:
                result = section(pts, self.plane)
                self.assertEqual(refine.call_count, 2)
                self.assertEqual(result is not None, accepted)

    def test_box_and_upright_cylinder_are_not_horizontal_hexagons(self):
        z, u = np.mgrid[0:71, 0:160]
        angle = u*2*np.pi/160
        radius = 35/np.maximum(abs(np.cos(angle)), abs(np.sin(angle)))
        for r in (35, radius):
            cloud = np.column_stack(((r*np.cos(angle)).ravel(), (r*np.sin(angle)).ravel(), z.ravel()))
            self.assertIsNone(section(cloud, self.plane))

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
