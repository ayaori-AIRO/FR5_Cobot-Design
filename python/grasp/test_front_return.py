"""Offline checks for return clearance and open gripper segmentation."""
import unittest
import numpy as np

from front_return import check_open_path, external_points, local_height_limits
from label_retry import POSES
from tilt_geometry import parts
from tilt_rviz import flange


class FrontReturnTest(unittest.TestCase):
    def setUp(self):
        self.joints = np.deg2rad(POSES['label_left'])
        self.pose = flange(self.joints)
        self.tool = np.vstack(list(parts(0))) @ self.pose[:3, :3].T + self.pose[:3, 3]*1000
        self.block = np.array([[700., 130., 55.], [720., 140., 60.]])


    def test_visible_arm_and_tool_keep_block_and_foreground(self):
        from front_return import robot_range, robot_surfaces
        surfaces = tuple(robot_surfaces(self.joints))
        origin = np.array([1030., 0., 600.])
        visible = []
        for center in (surfaces[-2][0][:3, 3]*1000, self.tool.mean(0)):
            grid = np.mgrid[-65:65:2, -65:65:2].reshape(2, -1).T
            rays = center + np.column_stack((np.zeros(len(grid)), grid)) - origin
            rays /= np.linalg.norm(rays, axis=1)[:, None]
            depth = robot_range(origin, rays, surfaces)
            seen = np.isfinite(depth)
            self.assertGreater(seen.sum(), 100)
            visible.append(origin + rays[seen]*depth[seen, None])
        robot = np.vstack(visible)
        foreground = origin + .9*(robot[:50]-origin)
        keep = np.vstack([self.block, foreground])
        points = np.vstack([keep, robot])
        remaining = external_points(points, origin, surfaces)
        np.testing.assert_allclose(remaining[:len(keep)], keep)
        self.assertLess(len(remaining)-len(keep), .01*len(robot))
        np.testing.assert_equal(external_points(robot[:20], origin, surfaces), robot[:20])
        np.testing.assert_equal(external_points(points, origin, ()), points)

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

    def test_height_budget_follows_route(self):
        path = np.array([self.joints, self.joints])
        tip = self.tool[self.tool[:, 2].argmin()]
        obstacle = np.array([tip - [0, 0, 35]])
        far = obstacle + [500, 0, 0]
        check_open_path(path, .325, limits=local_height_limits([far]))
        with self.assertRaisesRegex(ValueError, '경로 위 물체'):
            check_open_path(path, .325, limits=local_height_limits([obstacle]))

    def test_camera_collision_on_return(self):
        from loading_collision import wrist_camera
        center = wrist_camera().mean(0) @ self.pose[:3,:3].T + self.pose[:3,3]*1000
        with self.assertRaisesRegex(ValueError, '손목 카메라'):
            check_open_path(np.array([self.joints]), .325, obstacles=center[None,:])
