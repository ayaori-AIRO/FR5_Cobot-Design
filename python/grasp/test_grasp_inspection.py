"""Offline regression tests for the AG95 inspection view."""
import unittest
import numpy as np

from grasp_inspection import frames, gripper, overlaps
from tilt_geometry import parts
from scipy.spatial.transform import Rotation


class InspectionTest(unittest.TestCase):
    def test_display_matches_planner_parts(self):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_euler('xyz', [150, 0, 30], degrees=True).as_matrix()
        pose[:3, 3] = [.7, .1, .3]
        for angle in (0., .32, .8):
            meshes = list(gripper(pose, angle))
            self.assertEqual(len(meshes), 10)
            for mesh, piece in zip(meshes, parts(angle)):
                points = (np.asarray(mesh.vertices)-pose[:3, 3]) @ pose[:3, :3]*1000
                np.testing.assert_allclose(points.min(0), piece.min(0), atol=1e-8)
                np.testing.assert_allclose(points.max(0), piece.max(0), atol=1e-8)

    def test_approach_then_close(self):
        goal = np.eye(4)
        above = goal.copy()
        above[2, 3] = -.11
        steps = list(frames(above, goal, .4))
        self.assertEqual(len(steps), 106)
        np.testing.assert_allclose(steps[38][0][2, 3], -.034)
        np.testing.assert_allclose(steps[55][0], goal)
        self.assertEqual(steps[55][1], 0.)
        self.assertEqual(steps[-1][1], .4)

    def test_pad_interior_and_far_point(self):
        pad = list(parts(0.))[2]
        center = (pad.max(0)+pad.min(0))/2
        red, amber, links = overlaps(np.array([center, [1000., 0., 0.]]), np.eye(4), 0.)
        np.testing.assert_array_equal(red, [True, False])
        self.assertFalse(amber.any())
        self.assertIn('패드', links)
