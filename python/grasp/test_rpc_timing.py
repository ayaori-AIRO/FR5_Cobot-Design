"""Exercise the feedback loop with synthetic clocks and a mocked controller."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import scanning
from rpc_timing import RpcTiming
from wrist_handeye import FlangeFeedback


class TimingTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def receive(self, elapsed, failure=None):
        clock = Mock()
        stamps = [i*100_000_000 + offset*1_000_000
                  for i, ms in enumerate(elapsed) for offset in (0,ms)]
        clock.now.side_effect = [Mock(nanoseconds=t) for t in stamps]
        with patch('wrist_handeye.Thread'), patch('wrist_handeye.xmlrpc.client.ServerProxy') as rpc:
            fb = FlangeFeedback(clock,use_rpc=True,retry_slow_sample=True,log_dir=self.folder)
            controller = rpc.return_value.__enter__.return_value
            controller.GetActualToolFlangePose.return_value = [0]*7
            controller.GetActualJointSpeedsDegree.return_value = [0]*7
            controller.GetActualJointSpeedsDegree.side_effect = failure
            controller.GetActualJointPosDegree.return_value = [0]*7
            fb.stop = Mock()
            fb.stop.is_set.side_effect = [False]*(len(elapsed)+1) + [True,True]
            ticks = [ms*1_000_000 for ms in (0,1,1,3,3,6)]*len(elapsed)
            try:
                with patch('wrist_handeye.time.perf_counter_ns',side_effect=ticks):
                    fb.receive_rpc()
            finally:
                fb.close()
            return [json.loads(l) for l in fb.timing.path.read_text().splitlines()]

    def test_boundary_slow_streak_and_recovery(self):
        rows = self.receive([40,41,49,12])
        self.assertEqual([r['outcome'] for r in rows],['ok','slow','slow','ok'])
        self.assertEqual([r['total_ms'] for r in rows],[40,41,49,12])
        self.assertEqual(list(rows[0]['rpc_ms'].values()),[1,2,3])
        self.assertEqual([r['consecutive_failures'] for r in rows],[0,1,2,0])
        self.assertEqual([r['clear_count'] for r in rows],[0,1,2,2])
        self.assertEqual([r['frames_removed'] for r in rows],[0,1,0,0])
        self.assertEqual(rows[-1]['max_consecutive_failures'],2)
        self.assertEqual(rows[-1]['total_frames_removed'],1)

    def test_partial_response(self):
        row, = self.receive([1000],TimeoutError('test timeout'))
        self.assertEqual(row['outcome'],'rpc_error')
        self.assertEqual(row['error'],'test timeout')
        self.assertEqual(list(row['rpc_ms'].values()),[1,2,None])
        self.assertEqual(row['clear_count'],1)

    def test_timeout_logged_before_exit(self):
        timing = RpcTiming(self.folder,'execute')
        motion = Mock()
        motion.stop.is_set.return_value = False
        motion.feedback.timing = timing
        gap = 'Incomplete FR5 feedback around image'
        try:
            with patch('scanning.time.monotonic',side_effect=[0.,0.,8.1]), \
                    self.assertRaises(scanning.FeedbackTimeout):
                scanning.retry_read(motion,Mock(side_effect=ValueError(gap)),8.)
        finally:
            timing.close()
        rows = [json.loads(l) for l in timing.path.read_text().splitlines()]
        self.assertEqual([r['event'] for r in rows],['retry','timeout'])
        self.assertEqual(rows[-1]['last_error'],gap)
        self.assertEqual(rows[-1]['retries'],1)

    def test_unwritable_folder_does_not_stop_sampling(self):
        file = self.folder/'file'
        file.touch()
        timing = RpcTiming(file,'test')
        timing.writer.join(timeout=1)
        self.assertTrue(timing.done.is_set())
        timing.sample(0, 12, {}, 'ok')
        timing.close()
