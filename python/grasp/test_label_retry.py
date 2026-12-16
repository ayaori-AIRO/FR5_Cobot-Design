"""Offline conditional label scans, with no ROS dispatch."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import label_retry as retry
from tilt_rviz import flange
from scanning import JOINTS


class LabelRetryTest(unittest.TestCase):
    def setUp(self):
        self.centers = np.array([[.67, .15, .06], [.66, -.2, .07], [.62, -.12, .05]])
        self.rows = [dict(id=i, code='unknown', hits=[]) for i in (1, 2, 3)]

    def test_sides_by_base_y_not_id(self):
        self.assertEqual(retry.needed(self.rows, self.centers),
                         {'label_right': [2, 3], 'label_left': [1]})
        self.rows[1]['code'] = 'conflict'
        self.rows[2]['code'] = 'H4'
        self.assertEqual(retry.needed(self.rows, self.centers), {'label_left': [1]})
        self.rows[0]['code'] = 'F2'
        self.assertEqual(retry.needed(self.rows, self.centers), {})

    def test_only_unknown_on_requested_side_changes(self):
        self.rows[2]['code'] = 'F2'
        results = [dict(code='H4', hits=[dict(view='label_right', code='H4', similarity=.95)]) for _ in self.rows]
        with TemporaryDirectory() as tmp, patch('reconstruction.read_view', return_value=(None, [], None)), \
                patch('scan_labels.inspect_labels', return_value=results):
            folder = Path(tmp)
            (folder/'workspace.json').write_text('{}')
            (folder/'label_right.npz').touch()
            retry.merge_views(folder, self.rows, self.centers, Mock())
        self.assertEqual([r['code'] for r in self.rows], ['unknown', 'H4', 'F2'])
        self.assertEqual(self.rows[1]['hits'][0]['view'], 'label_right')

    @patch('label_retry.saved_scene')
    @patch('label_retry.checked_path')
    def test_round_trips_once_and_in_order(self, check, scene):
        routes = {name: (np.deg2rad(angles), [(None, None, name)], [(None, None, name+'_back')])
                  for name, angles in retry.POSES.items()}
        motion = Mock()
        motion.stop.is_set.return_value = False
        samples = [(None, None, flange(q), q) for q, *_ in routes.values()]
        motion.feedback.at_rest.side_effect = [(s[2], s[3]) for s in samples for _ in range(2)]
        actions = []
        motion.execute_checked.side_effect = actions.append
        with TemporaryDirectory() as tmp, patch('scanning.verify_return'), \
                patch('label_retry.time.sleep'), patch('scanning.capture', side_effect=[s for s in samples for _ in range(3)]), \
                patch('scanning.save_view') as save, patch('scanning.wrist_transform', return_value=np.eye(4)), \
                patch('label_retry.initial_labels', return_value=retry.needed(self.rows, self.centers)):
            save.side_effect = lambda folder, name, *_: actions.append(name+'_saved')
            np.savez(Path(tmp)/'front.npz', base_T_flange=np.eye(4), joints_rad=np.zeros(6))
            retry.revisit(Path(tmp), {}, motion, Mock(), routes, Mock(), Mock())
        self.assertEqual([c.args[0] for c in motion.execute_checked.call_args_list],
                         ['label_right', 'label_right_back', 'label_left', 'label_left_back'])
        self.assertEqual([c.args[1] for c in save.call_args_list],
                         [v for n in retry.POSES for v in retry.view_names(n)])
        self.assertLess(actions.index('label_right_saved'), actions.index('label_right_back'))

    def test_capture_retries_only_transient_failures(self):
        from scanning import CameraTimeout
        motion = Mock()
        motion.stop.is_set.return_value = False
        q = np.deg2rad(retry.POSES['label_right'])
        sample = (None, None, flange(q), q)
        with patch('scanning.capture', side_effect=[CameraTimeout(), sample, CameraTimeout()]), \
                patch('scanning.save_view') as save, patch('scanning.wrist_transform', return_value=np.eye(4)):
            retry.capture_labels(None, 'label_right', motion, Mock(), q)
            save.assert_called_once()
        with patch('scanning.capture', side_effect=ValueError('자세 오류')), self.assertRaisesRegex(ValueError, '자세 오류'):
            retry.capture_labels(None, 'label_right', motion, Mock(), q)
        motion.execute_checked.assert_not_called()

    def test_image_gap_retries_with_new_timestamp(self):
        import scanning
        motion = Mock()
        motion.stop.is_set.return_value = False
        q = np.deg2rad(retry.POSES['label_right'])
        motion.node.get_clock.return_value.now.side_effect = [
            SimpleNamespace(nanoseconds=n) for n in (100, 200, 300)]
        camera = Mock()
        motion.feedback.slow_samples = 0
        def read(**kwargs):
            camera.stamp_ns = next(stamps)
            return np.zeros((2, 2, 3)), np.ones((2, 2))
        stamps = iter([101, 150, 201, 301])
        camera.read.side_effect = read
        gap = ValueError('No FR5 feedback near image: FR5 feedback queries exceeded the sampling window')
        motion.feedback.at_rest.side_effect = [gap, (flange(q), q), ValueError('Incomplete FR5 feedback around image')]
        with patch('scanning.time.monotonic', side_effect=[0, 0, 7, 7, 7, 8, 9, 9, 16]), \
                patch('scanning.time.sleep'), patch('scanning.save_view') as save, \
                patch('scanning.wrist_transform', return_value=np.eye(4)):
            retry.capture_labels(None, 'label_right', motion, camera, q)
        save.assert_called_once()
        self.assertEqual([c.args[0] for c in motion.feedback.at_rest.call_args_list], [101, 201, 301])
        motion.execute_checked.assert_not_called()
        camera.read.side_effect = None
        camera.read.return_value = (None, None)
        motion.feedback.at_rest.side_effect = ValueError('Flange moving: wait until stationary')
        with self.assertRaisesRegex(ValueError, 'moving'):
            scanning.capture(camera, motion.feedback, 100, q, motion.stop, label_view=True)

    @patch('label_retry.saved_scene')
    @patch('label_retry.checked_path')
    def test_right_sync_timeout_requires_fresh_return_check_before_left(self, check, scene):
        from scanning import ImageFeedbackTimeout
        routes = {name: (np.deg2rad(angles), [(None, None, name)], [(None, None, name+'_back')])
                  for name, angles in retry.POSES.items()}
        right, left = [(flange(q), q) for q, *_ in routes.values()]
        for state in (right, (right[0], right[1]+.02)):
            motion = Mock()
            motion.stop.is_set.return_value = False
            motion.feedback.at_rest.side_effect = [right, state, left, left]
            with TemporaryDirectory() as tmp, patch('scanning.verify_return'), \
                    patch('label_retry.time.sleep'), patch('scanning.capture', side_effect=[
                        ImageFeedbackTimeout(), ImageFeedbackTimeout(), *[(None, None, *left)]*3]) as capture, \
                    patch('scanning.save_view') as save, patch('scanning.wrist_transform', return_value=np.eye(4)), \
                    patch('label_retry.initial_labels', return_value={'label_right': [2], 'label_left': [3]}):
                np.savez(Path(tmp)/'front.npz', base_T_flange=np.eye(4), joints_rad=np.zeros(6))
                args = Path(tmp), {}, motion, Mock(), routes, Mock(), Mock()
                if state is right:
                    retry.revisit(*args)
                    self.assertEqual(capture.call_count, 5)
                    self.assertEqual([c.args[1] for c in save.call_args_list], list(retry.view_names('label_left')))
                    self.assertEqual([c.args[0] for c in motion.execute_checked.call_args_list],
                                     ['label_right', 'label_right_back', 'label_left', 'label_left_back'])
                else:
                    with self.assertRaisesRegex(ValueError, '복귀 시작 관절 자세 불일치'):
                        retry.revisit(*args)
                    motion.execute_checked.assert_called_once_with('label_right')

    def test_second_frame_fills_unknown_and_preserves_conflict(self):
        def frame(*codes):
            return [dict(hits=[dict(code=c, similarity=.9)] if c else []) for c in codes]
        frames = [frame(None, None, 'F2'), frame(None, 'F5', 'F2'), frame(None, None, 'H4')]
        self.rows[0]['code'] = 'N1'
        with TemporaryDirectory() as tmp, patch('reconstruction.read_view', return_value=(None, [], None)), \
                patch('scan_labels.inspect_labels', side_effect=frames):
            folder = Path(tmp)
            (folder/'workspace.json').write_text('{}')
            for name in retry.view_names('label_right'):
                (folder/f'{name}.npz').touch()
            retry.merge_views(folder, self.rows, self.centers, Mock())
        self.assertEqual([r['code'] for r in self.rows], ['N1', 'F5', 'conflict'])

    def test_both_poses_and_height_guard(self):
        for name, angles in retry.POSES.items():
            q = np.deg2rad(angles)
            self.assertEqual(flange(q)[1, 3] < 0, name == 'label_right')
            point = SimpleNamespace(positions=q)
            tr = SimpleNamespace(joint_trajectory=SimpleNamespace(joint_names=JOINTS, points=[point, point]),
                                 multi_dof_joint_trajectory=SimpleNamespace(points=[]))
            from label_clearance import LabelScene
            obj = SimpleNamespace(pixels=[0])
            scene = LabelScene(np.array([[.6, 0., .2]]), [obj], [0., 0., 0.])
            self.assertGreater(retry.checked_path(tr, q, q, scene)[2], 45.)
            pose = flange(q)
            hit = pose[:3, 3] + pose[:3, :3] @ scene.vertices[0]/1000
            obstacle = LabelScene(hit[None], [obj], [0., 0., 0.])
            with self.assertRaisesRegex(ValueError, '여유 부족'):
                retry.checked_path(tr, q, q, obstacle)

    def test_failed_return_replans_both_legs_before_display(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        display = SimpleNamespace(trajectory=[])
        front = np.zeros(6)
        target = np.deg2rad(retry.POSES['label_left'])
        via = target + .01
        def leg(a, b, name):
            return (a, b, name)
        minima = np.array([151., 162., 50.])
        plans = [([leg(front, target, 'discard')], minima), ValueError('blocked'),
                 ([leg(front, via, 'a'), leg(via, target, 'b')], minima),
                 ([leg(target, via, 'c'), leg(via, front, 'd')], minima)]
        with patch.object(retry, 'POSES', {'label_left': retry.POSES['label_left']}), \
                patch('scanning.inverse_kinematics', return_value=via), \
                patch('pick_one.pose_check'), patch.object(retry, 'plan_route', side_effect=plans):
            routes = retry.preview_routes(motion, display, front, Mock(), Mock())
        np.testing.assert_allclose(routes['label_left'][0], target)
        self.assertEqual(display.trajectory, list('abcd'))
        motion.execute_checked.assert_not_called()

    def test_blocked_saved_return_prevents_departure(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        routes = {'label_left': (None, [(None, None, 'out')], [(None, None, 'back')])}
        with TemporaryDirectory() as tmp, patch.object(retry, 'saved_scene'), \
                patch.object(retry, 'initial_labels', return_value={'label_left': [1]}), \
                patch.object(retry, 'checked_path', side_effect=[None, ValueError('blocked')]):
            np.savez(Path(tmp)/'front.npz', base_T_flange=np.eye(4), joints_rad=np.zeros(6))
            retry.revisit(Path(tmp), {}, motion, Mock(), routes, Mock(), Mock())
        motion.execute_checked.assert_not_called()

    def test_stop_prevents_fallback(self):
        motion = Mock()
        motion.stop.is_set.return_value = True
        with self.assertRaisesRegex(ValueError, '중단 요청'):
            retry.preview_routes(motion, Mock(), np.zeros(6), Mock(), Mock())
        motion.plan.call_async.assert_not_called()
