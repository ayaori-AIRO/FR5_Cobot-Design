"""Offline regression tests. No ROS graph, camera or robot needed."""
from collections import deque
from concurrent.futures import Future
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation
import handeye_motion as motion
import wrist_handeye as wh


def pose(angles, xyz):
    return wh.transform(Rotation.from_euler('xyz', angles).as_matrix(), xyz)


class WristReferenceTest(unittest.TestCase):
    def setUp(self):
        self.anchor = pose([.02, .1, -.03], [.04, -.09, .01])
        self.fixed = pose([2.3, -.3, .4], [.12, .96, .52])
        self.board = pose([0, 0, .25], [.15, .55, .02])
        self.fixed_board = np.linalg.inv(self.fixed) @ self.board
        self.prior = self.fixed.copy()
        self.prior[2, 3] += .03

    def test_known_height_and_holdout(self):
        pairs = []
        for j in motion.automatic_targets(np.zeros(6))[:24]:
            flange = pose([3., j[4], j[5]], [.19, .55, .48])
            pairs.append((flange, np.linalg.inv(flange @ self.anchor) @ self.board))
        result, mm, deg, stats = wh.fixed_from_wrist(pairs, [self.fixed_board]*24, self.anchor, self.prior)
        np.testing.assert_allclose(result, self.fixed, atol=1e-10)
        self.assertAlmostEqual(mm+deg, 0.)
        self.assertAlmostEqual(stats['previous']['median_z_mm'], 30.)
        self.assertAlmostEqual(stats['candidate']['p95_xyz_mm'], 0.)
        pairs[-1][0][2, 3] += .005
        self.assertAlmostEqual(wh.fixed_from_wrist(pairs, [self.fixed_board]*24, self.anchor)[1], 5.)
        with self.assertRaises(ValueError):
            wh.fixed_from_wrist(pairs[:-1], [self.fixed_board]*23, self.anchor)

    def test_sync(self):
        def frames(ms):
            return deque([SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(
                sec=0, nanosec=ms*1_000_000)))])
        self.assertIsNone(wh.latest_image_pair(frames(800), frames(749), 900_000_000))
        self.assertIsNotNone(wh.latest_image_pair(frames(800), frames(750), 900_000_000))
        self.assertIsNone(wh.latest_image_pair(frames(50), frames(50), 900_000_000))

    def test_auto_loop(self):
        self.run_loop()

    def test_resume_after_feedback_and_camera_gap(self):
        self.run_loop(resume=True, outage=7)

    def test_timeout_stays_put(self):
        self.run_loop(resume=True, outage=15)

    def test_moved_board_stays_put(self):
        self.run_loop(resume=True, moved=True)

    def run_loop(self, resume=False, outage=0, moved=False):
        class Pool:
            def __init__(self, **kwargs):
                pass

            def submit(self, fn, target, **kwargs):
                f = Future()
                f.set_result(fn(target, **kwargs))
                return f

            def shutdown(self, **kwargs):
                pass

        ros = Mock()
        node = ros.create_node.return_value
        subs = {}
        node.create_subscription.side_effect = lambda kind, topic, callback, qos: subs.update({topic: callback})
        time_ns = 0
        robot = Mock()
        robot.measured.return_value = np.zeros(6)
        positions = []
        robot.visit.side_effect = lambda q, **kwargs: positions.append(q)
        feedback = Mock()
        def state(stamp):
            j = positions[-1]
            return pose([3., j[4], j[5]], [.19, .55, .48]), j

        feedback.source = 'mock'
        attempts = []
        def read(stamp):
            attempts.append(stamp)
            if outage and len(attempts) == 1:
                raise ValueError('Incomplete FR5 feedback around image')
            return state(stamp)
        feedback.at_rest.side_effect = read
        def spin_step():
            nonlocal time_ns
            time_ns += 500_000_000
            if time_ns > 60_000_000_000:
                return False
            now = wh.Time.from_msg(wh.Time(nanoseconds=time_ns).to_msg())
            node.get_clock.return_value.now.return_value = now
            for topic, cb in subs.items():
                if attempts and time_ns < attempts[0] + outage*1e9 and 'loading_box' in topic:
                    continue
                header = SimpleNamespace(stamp=now.to_msg(), frame_id=topic.split('/')[2]+'_color_optical_frame')
                cb(SimpleNamespace(header=header))
            return True

        ros.ok.side_effect = spin_step
        def detection(msg, *args):
            wrist = msg.header.frame_id.startswith('wrist')
            complete = len(positions) != (2 if wrist else 3)
            t = self.fixed_board.copy()
            if moved:
                t[2, 3] += .03
            if wrist and positions:
                t = np.linalg.inv(state(0)[0] @ self.anchor) @ self.board
            return np.zeros((150, 640, 3), np.uint8), 24 if complete else 23, complete, t, .2

        argv = ['loading_box_handeye.py', '--auto', '--wrist-reference']
        with TemporaryDirectory() as tmp, patch.object(wh.time, 'monotonic', side_effect=lambda: time_ns/1e9), \
                patch.object(wh, 'rclpy', ros), \
                patch.object(wh, 'ThreadPoolExecutor', Pool), patch.object(wh, 'FlangeFeedback', return_value=feedback), \
                patch.object(motion, 'Replay', return_value=robot), patch.object(wh, 'detect_board', detection), \
                patch.object(wh.cv2, 'imshow'), patch.object(wh.cv2, 'destroyAllWindows'), \
                patch.object(wh.cv2, 'getWindowProperty', return_value=1), \
                patch.object(wh.cv2, 'waitKey', side_effect=lambda _: 0 if positions else ord('a')), \
                patch('sys.argv', argv):
            folder = Path(tmp)
            original = json.dumps(dict(parent='base_link', child='loading_box_color_optical_frame',
                                       units='m', parent_T_child=self.prior.tolist()))
            (folder/'result.json').write_text(original)
            self.anchor = np.array(json.loads((Path(wh.__file__).parent/'result/result.json').read_text())['parent_T_child'])
            if resume:
                old = folder/'prior'
                old.mkdir()
                records = []
                for i, q in enumerate(.5*motion.automatic_targets(np.zeros(6))[:13]):
                    f = pose([3., q[4], q[5]], [.19, .55, .48])
                    records.append(json.dumps(dict(parent='fairino_flange', joints_rad=q.tolist(),
                        stamp_ns=i, loading_box_stamp_ns=i, corners=24, loading_box_corners=24,
                        rms_px=.2, loading_box_rms_px=.2, base_T_wrist=f.tolist(),
                        color_T_board=(np.linalg.inv(f @ self.anchor) @ self.board).tolist(),
                        loading_box_T_board=self.fixed_board.tolist())))
                (old/'samples.jsonl').write_text('\n'.join(records))
                argv.extend(['--resume', str(old)])
            wh.main(fixed_camera=True, result_dir=folder)
            self.assertEqual((folder/'result.json').read_text(), original)
            run, = folder.glob('loading_box_wrist_handeye_*')
            if resume:
                self.assertEqual((old/'samples.jsonl').read_text().splitlines(), records)
                self.assertEqual((run/'samples.jsonl').read_text().splitlines()[:13], records)
                if moved or outage > 10:
                    self.assertEqual(len(positions), 1)
                    self.assertFalse((run/'result.json').exists())
                    if outage > 10:
                        self.assertLess(time_ns, 12e9)
                    return
                self.assertGreaterEqual(attempts[1]-attempts[0], outage*1e9)
            data = json.loads((run/'result.json').read_text())
            np.testing.assert_allclose(wh.camera_transform(data, 'base_link', 'loading_box_color_optical_frame'),
                                       self.fixed, atol=1e-10)
            self.assertEqual(len(positions), 14 if resume else 26)
            rows = [json.loads(line) for line in (run/'samples.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 24)
            self.assertTrue(all(r['corners'] == r['loading_box_corners'] == 24 for r in rows))
