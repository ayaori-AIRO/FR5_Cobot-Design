"""Offline checks for return clearance and open gripper segmentation."""
import unittest
import numpy as np

from front_return import check_open_path, external_points
from label_retry import POSES
from tilt_geometry import parts
from tilt_rviz import flange


class FrontReturnTest(unittest.TestCase):
    def setUp(self):
        self.joints = np.deg2rad(POSES['label_left'])
        self.pose = flange(self.joints)
        self.tool = np.vstack(list(parts(0))) @ self.pose[:3, :3].T + self.pose[:3, 3]*1000
        self.block = np.array([[700., 130., 55.], [720., 140., 60.]])
        self.group = np.vstack([self.block, self.tool])

    def test_separated_mesh_keeps_block(self):
        np.testing.assert_allclose(external_points(self.group, self.pose), self.block)

    def test_unexplained_geometry_or_close_block_kept(self):
        for extra in ([680., 100., 250.], [720., 145., 140.]):
            points = np.vstack([self.group, extra])
            np.testing.assert_equal(external_points(points, self.pose), points)

    def test_left_tilt_clear_and_blocked(self):
        path = np.array([self.joints, self.joints])
        self.assertLess(self.pose[2, 3], .325)
        low, floor, _ = check_open_path(path, .325, plane=np.zeros(3), obstacles=self.block)
        self.assertGreater(low, 105)
        self.assertAlmostEqual(low, floor)
        with self.assertRaisesRegex(ValueError, '여유 부족'):
            check_open_path(path, .325, plane=np.zeros(3), obstacles=self.tool[:1])
        with self.assertRaisesRegex(ValueError, '여유 부족'):
            check_open_path(path, .325, plane=np.array([0., 0., .15]), obstacles=self.block)

    def test_low_start_still_rejected(self):
        with self.assertRaisesRegex(ValueError, '높이 부족'):
            check_open_path(np.array([self.joints]), .4)
