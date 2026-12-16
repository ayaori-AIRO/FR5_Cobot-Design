"""Synthetic registered depth views. No robot or ROS connection."""
import unittest

import numpy as np

from silhouette import depth_evidence, filter_pixels


class VisibilityTest(unittest.TestCase):
    def retained(self, source, others, *, edge=True):
        depth = np.full((15, 15), .5, np.float32)
        if edge:
            depth[7, 9] = .54
        views = {source: (None, np.eye(3), np.eye(4))}
        evidence = {source: depth_evidence(depth)}
        for name, image in others.items():
            views[name] = None, np.eye(3), np.eye(4)
            evidence[name] = depth_evidence(np.broadcast_to(np.float32(image), depth.shape))
        xyz = np.zeros((*depth.shape, 3))
        xyz[7, 7] = (3.5, 3.5, .5)
        pixels = (np.array([7]), np.array([7]))
        result = filter_pixels(xyz, pixels, source, views, evidence)
        return bool(len(result[0]))

    def test_both_sources(self):
        self.assertFalse(self.retained('worktable', {'left': .53}))
        self.assertFalse(self.retained('front', {'worktable': .53}))

    def test_hole_or_foreground_in_neighborhood(self):
        for value in (0., np.nan, np.inf, .45, .505):
            other = np.full((15, 15), .54)
            other[6, 9] = value
            with self.subTest(value=value):
                self.assertTrue(self.retained('front', {'worktable': other}))

    def test_single_view_cannot_remove_interior(self):
        self.assertTrue(self.retained('left', {'right': .54}, edge=False))
        self.assertFalse(self.retained('left', {'right': .54, 'top': .55}, edge=False))

    def test_near_surface_or_small_error(self):
        for z in (.47, .5, .509):
            self.assertTrue(self.retained('worktable', {'front': z, 'left': z}))

    def test_pose_and_out_of_frame(self):
        image = np.full((15,15), .54, np.float32)
        evidence = dict.fromkeys(('right','top','front'), depth_evidence(image))
        pose = np.eye(4)
        pose[0,3] = 10
        views = {'right': (None, np.eye(3), pose), 'top': (None, np.eye(3), pose)}
        pixels = (np.array([7]), np.array([7]))
        xyz = np.zeros((15,15,3))
        xyz[7,7] = [3.5,3.5,.5]
        self.assertEqual(len(filter_pixels(xyz,pixels,'front',views,evidence)[0]),1)
        pose[0,3] = 0
        self.assertEqual(len(filter_pixels(xyz,pixels,'front',views,evidence)[0]),0)


class ShapeCollisionTest(unittest.TestCase):
    def test_only_reconstructed_shape_is_loaded(self):
        import json
        import tempfile
        from pathlib import Path
        import open3d as o3d
        from reconstruction import load_shapes
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'objects').mkdir()
            report = dict(frame='base_link', units='m', objects=[dict(id=1, shape_points=2)])
            (folder/'reconstruction.json').write_text(json.dumps(report))
            raw = folder/'objects/object_01.ply'
            shape = folder/'objects/object_01_shape.ply'
            model = o3d.geometry.PointCloud()
            model.points = o3d.utility.Vector3dVector([[0., 0., .1]])
            o3d.io.write_point_cloud(str(raw), model)
            with self.assertRaisesRegex(ValueError, '누락'):
                load_shapes(folder)
            o3d.io.write_point_cloud(str(shape), model)
            with self.assertRaisesRegex(ValueError, '오류'):
                load_shapes(folder)
            xyz = np.array([[.6, .1, .05], [.7, .2, .04]])
            model.points = o3d.utility.Vector3dVector(xyz)
            o3d.io.write_point_cloud(str(shape), model)
            np.testing.assert_array_equal(load_shapes(folder)[0], xyz)


class ComponentVisibilityTest(unittest.TestCase):
    def test_every_point_must_be_clear_in_three_views(self):
        from reconstruction import empty_mask
        xyz = np.array([[.5, .5, .5], [4., 4., .5]])
        near = np.full((12, 12), .53)
        view = (near, np.eye(3), np.eye(4))
        self.assertTrue(empty_mask(xyz, [view]*3).all())
        self.assertFalse(empty_mask(xyz, [view]*2).any())
        for value in (0., .49, .505):
            blocked = near.copy()
            blocked[8, 8] = value
            np.testing.assert_array_equal(empty_mask(xyz, [view, view, (blocked, *view[1:])]), [True, False])
        self.assertFalse(empty_mask(xyz*[-1, 1, 1], [view]*3).any())
