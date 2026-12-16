"""Synthetic worktable RGB-D frames and offline bottom-view planning."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

import bottom_label as bottom


class BottomTest(TestCase):
    def setUp(self):
        self.motion = Mock()
        self.motion.stop.is_set.return_value = False
        self.motion.node.get_clock.return_value.now.return_value.nanoseconds = 10
        self.config = dict(camera=dict(shape=[120, 120], k=[500., 0., 60., 0., 500., 60., 0., 0., 1.],
                                       d=[0.]*5, transform=np.eye(4).tolist()))
        self.face = np.array([[-40., -40., 500.], [-40., 40., 500.],
                              [40., 40., 500.], [40., -40., 500.]])
        y, x = np.indices((120, 120))
        rays = np.stack(((x-60)/500, (y-60)/500, np.ones_like(x)), -1)
        self.camera = SimpleNamespace(origin=np.zeros(3), rays=rays, read=self.read)
        self.depth = .5
        self.hit = SimpleNamespace(label_id='F2', similarity=.96,
                                   quad=np.float32([[40,40],[80,40],[80,80],[40,80]]))

    def read(self, after_ns):
        self.camera.stamp_ns = after_ns
        return np.zeros((120,120,3), np.uint8), np.full((120,120), self.depth)

    def inspect(self, frames):
        model = Mock()
        model.detect.side_effect = frames
        return bottom.inspect(self.motion, self.camera, model, self.config, self.face, Mock())

    def test_only_unidentified_and_persist_evidence(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder/'labels.json'
            rows = [dict(id=i, code=c, hits=[]) for i,c in enumerate(('F5','unknown','conflict'), 1)]
            path.write_text(json.dumps(dict(objects=rows)))
            self.assertEqual(bottom.pending(folder, [1,2,3]), {2})
            result = self.inspect([[self.hit]]*8)
            bottom.record(folder, 2, result)
            saved = json.loads(path.read_text())['objects']
            self.assertEqual([r['code'] for r in saved], ['F5','F2','conflict'])
            self.assertEqual(saved[1]['hits'][0]['detected_frames'], 8)
            self.assertTrue(saved[1]['hits'][0]['bottom'])
            self.assertFalse(bottom.pending(folder, [1,2,3]))

    def test_background_and_neighbor_rejected(self):
        self.depth = .65
        self.assertEqual(self.inspect([[self.hit]]*8)['code'], 'unknown')
        self.depth = .5
        self.hit.quad += 35
        self.assertEqual(self.inspect([[self.hit]]*8)['code'], 'unknown')

    def test_one_frame_and_conflict(self):
        self.assertEqual(self.inspect([[self.hit, self.hit]] + [[]]*7)['code'], 'unknown')
        other = SimpleNamespace(label_id='N3', similarity=.9, quad=self.hit.quad)
        self.assertEqual(self.inspect([[self.hit], [other]]*4)['code'], 'conflict')

    def test_stop(self):
        self.motion.stop.is_set.return_value = True
        with self.assertRaisesRegex(ValueError, '중단'):
            self.inspect([])

    def test_out_of_frame(self):
        with self.assertRaisesRegex(ValueError, '시야 밖'):
            bottom.projected(self.face + [100., 0., 0.], self.config['camera'])
