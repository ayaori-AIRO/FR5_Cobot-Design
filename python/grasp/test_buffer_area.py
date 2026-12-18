"""Offline buffer pose, workspace isolation and segmentation tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

import workspace
from buffer_area import check_pose
from segmentation import segment


class BufferAreaTest(TestCase):
    def test_wrong_viewpoint(self):
        pose = np.eye(4), np.zeros(6)
        check_pose(pose, pose)
        shifted = np.eye(4)
        shifted[0, 3] = .004
        with self.assertRaises(ValueError):
            check_pose(pose, (shifted, pose[1]))
        with self.assertRaises(ValueError):
            check_pose(pose, (pose[0], np.full(6, .02)))

    def test_only_inside_object_and_separate_files(self):
        y, x = np.indices((120, 160))
        rays = np.stack(((x-80)*.003, (60-y)*.003, -np.ones_like(x)), axis=-1)
        camera = SimpleNamespace(rays=rays, origin=np.array([0., 0., 1.]), signature={'id': 'wrist'})
        depth = np.ones(x.shape)
        data = workspace.register(camera, [[30,20],[110,20],[110,100],[30,100]], [depth]*15)
        with TemporaryDirectory() as tmp:
            fixed, buffer = Path(tmp)/'workspace.json', Path(tmp)/'buffer_workspace.json'
            fixed.write_text('unchanged')
            workspace.save(data, buffer)
            self.assertEqual(workspace.load(camera, buffer), data)
            self.assertEqual(fixed.read_text(), 'unchanged')
        depth[50:70, 125:145] = .94
        self.assertFalse(segment(camera, depth, data)[1])
        depth[50:70, 60:80] = .94
        objects = segment(camera, depth, data)[1]
        self.assertEqual(len(objects), 1)
        self.assertAlmostEqual(objects[0].height, .06)
