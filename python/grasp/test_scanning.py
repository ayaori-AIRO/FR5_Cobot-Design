"""Offline scan and silhouette tests."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import reconstruction
import scanning
from silhouette import filter_pixels, outline


class ScanTest(unittest.TestCase):
    def test_single_wrist_and_worktable_median(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        target = np.zeros(6)
        motion.feedback.at_rest.return_value = np.eye(4), target
        motion.node.get_clock.return_value.now.return_value.nanoseconds = 1
        motion.measured.return_value = target
        plans = {name: (target, None) for name in
                 ('front', 'right', 'via1', 'left', 'top', 'return_front')}

        def camera():
            cam = Mock()
            stamps = iter(range(1, 16))

            def read():
                cam.stamp_ns = next(stamps)
                return np.zeros((2, 2, 3), np.uint8), np.full((2, 2), cam.stamp_ns, np.float32)

            cam.read.side_effect = read
            cam.transform = np.eye(4)
            cam.optical_rays = np.ones((2, 2, 3))
            cam.info.k = np.eye(3)
            cam.info.d = np.zeros(5)
            return cam

        with TemporaryDirectory() as tmp, patch.object(scanning, 'HERE', Path(tmp)), \
                patch.object(scanning, 'wrist_transform', return_value=np.eye(4)), \
                patch.object(scanning, 'clearance', return_value=.3), patch('scanning.time.sleep'):
            fixed, wrist = camera(), camera()
            scanning.scan(motion, fixed, wrist, plans, {}, .4)
            self.assertEqual(wrist.read.call_count, 4)
            folder = next((Path(tmp)/'result').iterdir())
            for i, name in enumerate(reconstruction.VIEWS):
                with np.load(folder/f'{name}.npz') as data:
                    self.assertEqual(data['depth_frames'], 1 if i else 15)
                    np.testing.assert_array_equal(data['depth_m'], i or 8)
            motion.execute_checked.assert_not_called()

    def test_delayed_burst_uses_only_fresh_frames(self):
        motion, camera = Mock(), Mock()
        target = np.zeros(6)
        motion.stop.is_set.return_value = False
        motion.feedback.at_rest.return_value = np.eye(4), target
        clock = motion.node.get_clock.return_value
        stamps = iter([1, 2, 3] + [3_000_000_000 + i*50_000_000 for i in range(15)])

        def read():
            camera.stamp_ns = next(stamps)
            clock.now.return_value.nanoseconds = camera.stamp_ns
            value = 99 if camera.stamp_ns < 4 else 1 + (camera.stamp_ns-3_000_000_000)//50_000_000
            return value, np.full((2, 2), value, np.float32)

        camera.read.side_effect = read
        with patch.object(scanning, 'clearance', return_value=.3):
            image, depth, _, _ = scanning.capture_worktable(camera, motion, 1, target, {}, .4)
        self.assertEqual(image, 15)
        np.testing.assert_array_equal(depth, 8)
        self.assertEqual([c.args[0] for c in motion.feedback.at_rest.call_args_list],
                         [1, 3_000_000_000, 3_700_000_000])
        motion.execute_checked.assert_not_called()

    def test_depth_outage_stops_without_motion(self):
        motion, camera = Mock(), Mock()
        motion.stop.is_set.return_value = False
        motion.node.get_clock.return_value.now.return_value.nanoseconds = 11_000_000_000
        camera.stamp_ns = 1
        camera.read.return_value = None
        with patch.object(scanning, 'capture', return_value=(None, np.ones((2, 2)), None, None)), \
                patch('scanning.time.monotonic', side_effect=[0, 1, 11]), \
                patch('scanning.time.sleep'), self.assertRaisesRegex(ValueError, '0/15'):
            scanning.capture_worktable(camera, motion, 1, np.zeros(6), {}, .4)
        motion.execute_checked.assert_not_called()

    def test_no_stale_fallback(self):
        with TemporaryDirectory() as tmp, patch.object(reconstruction, 'RESULTS', Path(tmp)):
            for i in (1, 2):
                folder = Path(tmp)/f'scan_{i}'
                folder.mkdir()
                config = folder/'workspace.json'
                config.touch()
                os.utime(config, (i, i))
                for name in reconstruction.VIEWS:
                    if i == 1 or name != 'top':
                        (folder/f'{name}.npz').touch()
            self.assertEqual(reconstruction.newest_scan(), folder)
            with self.assertRaisesRegex(ValueError, 'top'):
                reconstruction.latest()


class OutlineTest(unittest.TestCase):
    def test_dark_and_white_preserve_sticker(self):
        for color in (20, 245):
            rgb = np.full((80, 80, 3), [181, 151, 124], np.uint8)
            rgb[20:60, 20:60] = color
            rgb[33:43, 33:43] = 255-color
            mask = np.zeros((80, 80), bool)
            mask[17:63, 17:63] = True
            result = outline(rgb, np.where(mask))
            self.assertEqual(result[38, 38], 255)
            self.assertEqual(result[18, 38], 0)

    def test_low_contrast(self):
        rgb = np.full((80, 80, 3), 240, np.uint8)
        rgb[20:60, 20:60] = 245
        self.assertIsNone(outline(rgb, np.where(rgb[:,:,0] == 245)))

    def test_two_contradicting_views_required(self):
        pts = np.array([[[10., 10., 1.], [1., 1., 1.], [50., 50., 1.]]])
        mask = np.zeros((20,20), np.uint8)
        mask[7:14,7:14] = 255
        views = {'right': (mask, np.eye(3), np.eye(4))}
        pixels = np.where(np.ones((1,3)))
        self.assertEqual(len(filter_pixels(pts, pixels, 'front', views)[0]), 3)
        views['left'] = views['right']
        np.testing.assert_array_equal(filter_pixels(pts, pixels, 'front', views)[1], [0, 2])
