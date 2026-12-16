"""Exercise UI gates with no ROS subscriptions or motion worker."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import ui
from PyQt5.QtCore import QProcess


class ConsoleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = ui.QApplication.instance() or ui.QApplication([])

    def setUp(self):
        start = patch.object(ui.Feeds, 'start')
        start.start()
        self.addCleanup(start.stop)
        process = patch.object(ui, 'QProcess', wraps=ui.QProcess)
        self.proc = process.start()
        self.proc.NormalExit = QProcess.NormalExit
        self.proc.return_value.canReadLine.return_value = False
        self.addCleanup(process.stop)

    def window(self, review=None):
        self.win = ui.Console(review)
        self.addCleanup(self.win.deleteLater)
        return self.win

    def test_review_never_arms(self):
        w = self.window('')
        w.folder = 'saved'
        w.images[3] = ui.QPixmap(10, 10)
        w.finished(0)
        w.output.cleanup()
        self.assertFalse(w.ready)
        self.assertTrue(all(not button.isEnabled() for button in w.actions.values()))
        w.start('execute')
        self.assertIsNone(w.task)

    def test_scan_to_execution(self):
        w = self.window()
        w.start('execute')
        self.proc.assert_not_called()
        w.tabs.setCurrentIndex(1)
        w.start('scan')
        self.assertEqual(w.tabs.currentIndex(), 0)
        w.start('home')
        self.assertEqual(w.task, 'scan')
        w.folder = '/tmp/scan_test'
        w.images[3] = ui.QPixmap(10, 10)
        w.finished(0)
        self.assertEqual((w.tabs.currentIndex(), w.sub.currentIndex()), (1, 3))
        self.assertTrue(w.actions['execute'].isEnabled())
        w.start('execute')
        self.assertEqual(w.proc.start.call_args.args[1][-1], w.folder)
        w.finished(0)
        self.assertFalse(w.actions['execute'].isEnabled())
        w.output.cleanup()

    def test_cancel_does_not_reuse_scan(self):
        w = self.window()
        w.ready, w.folder = True, 'old'
        w.start('scan')
        w.cancel()
        w.proc.write.assert_called_once_with(b'stop\n')
        w.finished(1)
        self.assertFalse(w.ready)
        self.assertFalse(w.folder)
        w.output.cleanup()

    def test_unverified_return_shows_images_without_execution(self):
        w = self.window()
        w.start('scan')
        w.proc.canReadLine.side_effect = [True, True, False]
        w.proc.readLine.side_effect = [b'@FR5 ["review_only", "timeout"]',
                                      b'@FR5 ["review_folder", "scan_test"]']
        w.images[3] = ui.QPixmap(10, 10)
        w.finished(0)
        w.output.cleanup()
        self.assertEqual(w.tabs.currentIndex(), 1)
        self.assertIn('정면 복귀 미확인', w.status.text())
        self.assertFalse(w.actions['execute'].isEnabled())

    def test_reconstruction_progress_and_failure_stay_in_results(self):
        w = self.window()
        w.start('scan')
        w.proc.canReadLine.side_effect = [True, True, False, True, False]
        w.proc.readLine.side_effect = [b'@FR5 ["folder", "scan_test"]', b'@FR5 ["stage", "2"]',
                                      b'@FR5 ["error", "empty mesh"]']
        w.read()
        self.assertEqual(w.tabs.currentIndex(), 1)
        w.finished(1)
        w.output.cleanup()
        self.assertIn('empty mesh', w.picture.text())
        self.assertFalse(w.actions['execute'].isEnabled())


class EntryPointTest(unittest.TestCase):
    def test_worker_uses_batch_cli_and_checks_folder(self):
        from pathlib import Path
        import ui_worker
        with patch('ui_worker.Thread'), patch('pick_one.latest', return_value=Path('/scan')), \
                patch('tilt_execute.run_tilt') as run:
            with self.assertRaises(ValueError):
                ui_worker.main('execute', None, '/other')
            run.assert_not_called()
            ui_worker.main('execute', None, '/scan')
            run.assert_called_once()
            self.assertEqual(run.call_args.args, (Path('/scan'), None))
            self.assertTrue(run.call_args.kwargs['execute'])
            self.assertFalse(run.call_args.kwargs['live_check'])
            self.assertTrue(callable(run.call_args.kwargs['confirm']))

    def test_worker_renders_exact_scan_returned_by_scanning_run(self):
        from pathlib import Path
        import ui_worker
        with patch('ui_worker.Thread'), patch('scanning.rclpy'), patch('scanning.FlangeFeedback'), \
                patch('scanning.run', return_value=Path('/scan')) as run, patch('ui_worker.render') as render:
            ui_worker.main('scan', '/out', '')
            run.assert_called_once()
            render.assert_called_once_with(Path('/scan'), '/out')


class SceneGeometryTest(unittest.TestCase):
    def test_geometry_indices_and_layer_view(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        import open3d as o3d
        from ui_worker import save_scene
        from scene_view import SceneView
        from types import SimpleNamespace
        cube = o3d.geometry.TriangleMesh.create_box().paint_uniform_color([1., 0., 0.])
        lines = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(cube.get_axis_aligned_bounding_box())
        cloud = o3d.geometry.PointCloud(cube.vertices).paint_uniform_color([0., 1., 0.])
        with tempfile.TemporaryDirectory() as tmp:
            view = SimpleNamespace(path=None, update=lambda: None)
            view.reset = lambda: SceneView.reset(view)
            for i in (0, 3, 4):
                path = Path(tmp)/f'{i}.npz'
                save_scene([cube, cube, lines, cloud], path)
                SceneView.load(view, path)
                self.assertEqual(view.zoom, 2 if i == 3 else 1)
                view.zoom = 2
            self.assertEqual(len(view.data['mesh']), 16)
            self.assertEqual(view.data['indices'].max(), 15)
            self.assertEqual(len(view.data['lines_rgb']), 24)
            self.assertEqual(len(view.data['points']), 8)
