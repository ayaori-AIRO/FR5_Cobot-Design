"""Physical project state transitions with synthetic observations and no robot I/O."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pick_one
import sort_transfer as transfer
import ui_worker
from packing import BOX, BUFFER
from project_run import Project, RoofObservationError
from test_placement_pose import CONFIG, cloud, item


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder/'packing.json'

    def job(self, name, n, target):
        scan = self.folder/name
        scan.mkdir()
        objects = [dict(id=i, spec=item(id=i)) for i in range(1,n+1)]
        (scan/'reconstruction.json').write_text(json.dumps(dict(objects=objects)))
        job = Project(scan, target, lambda d: None, self.path)
        with patch('project_run.batch', return_value=([],None)):
            job.order(list(job.specs),dict.fromkeys(job.specs,'H3'))
        return job

    def test_skip_first_miss_last_and_next_id(self):
        job = self.job('one',3,4)
        job.skip(1,'경로 없음')
        with self.assertRaises(ValueError):
            job.skip(1,'중복')
        job.begin(2)
        job.commit(dict(job.items[2],zone=BUFFER),None)
        job.begin(3)
        job.skip(3,'empty',missed=True)
        job.finish()
        saved = json.loads(self.path.read_text())
        self.assertEqual((saved['count'],len(saved['rows']),len(saved['failed'])),(3,1,2))
        self.assertTrue(saved['clear_table'])
        last = self.job('two',1,4)
        self.assertEqual(last.items[1]['id'],4)
        last.begin(1)
        last.commit(dict(last.items[1],zone=BUFFER),None)
        last.finish()
        self.assertEqual(last.data['count'],4)
        self.assertFalse(last.data['clear_table'])

    def test_never_skip_an_unverified_delivery(self):
        job = self.job('one',1,1)
        job.begin(1)
        job.record_target(item(id=1))
        for missed in (True, False):
            with self.assertRaises(ValueError):
                job.skip(1, 'uncertain',missed=missed)
        self.assertIn('inflight', job.data)
        self.assertEqual(job.data['count'],0)

    def roof_case(self):
        job = self.job('one',1,1)
        job.begin(1)
        sorter = SimpleNamespace(box_config=CONFIG,box=None,wrist=None,motion=Mock())
        sorter.motion.stop.is_set.return_value = False
        return job,sorter

    def test_high_then_two_fresh_consistent_roofs(self):
        job,sorter = self.roof_case()
        with patch('sort_transfer.observe',side_effect=[cloud()+[0,0,20],cloud(),cloud()]) as read:
            job.commit(item(id=1),sorter)
        self.assertEqual(read.call_count,3)
        record = job.rows[0]['placement']
        self.assertEqual(len(record['measurements']),2)
        with np.load(self.folder/record['roof_errors'][0]['file']) as evidence:
            np.testing.assert_allclose(evidence['points'],cloud()+[0,0,20])

    def test_never_commit_persistent_excess(self):
        job,sorter = self.roof_case()
        with patch('sort_transfer.observe', return_value=cloud()+[0,0,20]) as read:
            with self.assertRaises(RoofObservationError):
                job.commit(item(id=1),sorter)
        self.assertEqual(read.call_count,4)
        self.assertEqual(job.rows,[])
        self.assertIn('inflight',job.data)

    def test_wrist_confirmation_locks_column(self):
        job,sorter = self.roof_case()
        def survey(*args,inspect):
            self.assertEqual(args[5][-1].number,1)
            return inspect(None)
        with patch('sort_transfer.observe', return_value=np.empty((0,3))), \
             patch('sort_transfer.survey_floor',side_effect=survey), \
             patch('sort_transfer.wrist_roof',return_value=cloud()) as wrist:
            job.commit(item(id=1),sorter,planner=Mock(),send=Mock())
        self.assertEqual(wrist.call_count,2)
        self.assertTrue(job.rows[0]['stack_locked'])

    def test_dropped_load_does_not_qualify_as_empty(self):
        for code,exc in [('3',ValueError),('1',pick_one.EmptyClose)]:
            values = iter([100,0,0,0])
            commands = []
            def send(cmd):
                commands.append(cmd)
                if cmd.startswith('MoveGripper'):
                    return '0'
                if cmd.startswith('GetGripperCurPosition'):
                    return f'0,0,{next(values)}'
                return '0,0,'+code
            with patch('pick_one.time.sleep'), self.assertRaises(exc) as caught:
                pick_one.grip(send,40)
            self.assertIs(type(caught.exception),exc)
            self.assertEqual(sum(c.startswith('MoveGripper') for c in commands),1)

    def test_only_confirmed_carry_reports_recoverable_drop(self):
        for reply in ('0,0,0', '0,0,1', '0,1,3'):
            with self.assertRaises(ValueError) as caught:
                pick_one.check_held(lambda _: reply, 40)
            self.assertNotIsInstance(caught.exception, pick_one.DroppedLoad)
        with self.assertRaises(pick_one.DroppedLoad):
            pick_one.check_held(lambda _: '0,0,3', 40)

    def test_confirmed_drop_advances_inventory_once_and_waits_for_supply(self):
        job = self.job('drop', 3, 6)
        job.begin(1)
        job.record_target(item(id=1))
        job.skip(1, '작업대 낙하 확인', dropped=True)
        with self.assertRaises(ValueError):
            job.skip(1, '중복', dropped=True)
        job.begin(2)
        job.commit(dict(job.items[2], zone=BUFFER), None)
        job.begin(3)
        job.commit(dict(job.items[3], zone=BUFFER), None)
        job.finish()
        saved = json.loads(self.path.read_text())
        self.assertEqual(saved['failed'][0]['status'], '낙하')
        self.assertEqual(saved['target']-saved['count'], 3)
        self.assertTrue(saved['clear_table'])
        self.assertEqual([r['id'] for r in saved['rows']], [2, 3])

    def test_unlocated_drop_never_commands_gripper_or_arm(self):
        import tilt_execute as t
        motion = Mock()
        sorter = SimpleNamespace(motion=motion, fixed=Mock(), config={})
        send = Mock()
        with patch.object(t, 'stationary_pose', return_value=(np.eye(4), np.zeros(6))), \
             patch.object(t, 'flange', return_value=np.eye(4)), \
             patch.object(transfer, 'read_depth'), patch('segmentation.segment', return_value=(None, [])):
            with self.assertRaisesRegex(ValueError, '작업대 위치'):
                t.recover_drop(sorter, None, send, 1, [cloud()], [], {1:cloud()}, [], None)
        send.assert_not_called()
        motion.execute_checked.assert_not_called()

    def test_drop_recovery_registers_translated_obstacle_after_verified_return(self):
        from contextlib import ExitStack
        from threading import Event
        import tilt_execute as t
        pose = np.eye(4)
        pose[2, 3] = .5
        joints = np.zeros(6)
        motion = Mock(stop=Event())
        sorter = SimpleNamespace(motion=motion, fixed=Mock(), config=dict(plane=[0,0,0]),
                                 front=pose, start=joints+0.1, pub=Mock(), entry='old', buffer='old')
        original = cloud()/1000
        landed = original + [.04,0,0]
        clouds, models = [original], {1:original*1000}
        with ExitStack() as stack:
            def mock(name, value=None):
                return stack.enter_context(patch(name, return_value=value))
            mock('tilt_execute.stationary_pose', (pose, joints))
            mock('tilt_execute.flange', pose)
            mock('sort_transfer.read_depth')
            mock('segmentation.segment', (landed,[SimpleNamespace(pixels=slice(None))]))
            camera_check = mock('tilt_execute.verify_live', ([landed], [landed]))
            mock('loading_collision.check_opening')
            mock('tilt_execute.parts', [np.zeros((1,3))])
            mock('tilt_execute.clearance', (50, 50))
            opened = mock('tilt_execute.grip')
            mock('tilt_execute.gripper_state', 1)
            mock('tilt_execute.opening', 100)
            home_check = Mock()
            mock('front_return.plan_home', ('home', home_check))
            move = mock('tilt_execute.execute_once')
            mock('tilt_execute.wait_arrival')
            send = Mock()
            t.recover_drop(sorter, None, send, 1, clouds, [], models, [], Mock())
        opened.assert_called_once_with(send, reopen_dropped=True)
        home_check.assert_called_once()
        self.assertEqual(move.call_args.args[:2], (motion,'home'))
        self.assertEqual(camera_check.call_count, 3)
        np.testing.assert_allclose(clouds[0], landed, atol=1e-12)
        np.testing.assert_allclose(models[1][:len(original)], landed*1000, atol=1e-9)
        self.assertIsNone(sorter.entry)
        self.assertIsNone(sorter.buffer)

    def test_missing_depth_is_not_an_empty_table(self):
        config = dict(corners=[[0,0],[19,0],[19,19],[0,19]],plane=[0,0,-.01])
        points = np.zeros((20,20,3))
        points[:,:,2] = -.01
        self.assertFalse(ui_worker.table_clear(points,np.zeros((20,20)),config))
        self.assertTrue(ui_worker.table_clear(points,np.ones((20,20)),config))

    def test_depth_retry_discards_partial_capture(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        def read(camera,motion,batch):
            batch.append(next(frames))
            if batch[-1] == 'old':
                raise transfer.DepthTimeout('timeout')
            return 1
        frames = iter(['old','fresh'])
        result = []
        with patch('sort_transfer._read_depth',side_effect=read):
            self.assertEqual(transfer.read_depth(None,motion,result),1)
        self.assertEqual(result,['fresh'])

    def test_failed_item_must_leave_before_final_single_supply(self):
        import sys
        from unittest.mock import MagicMock
        sc, segmentation = MagicMock(), MagicMock()
        sc.DEPTH_FRAMES = 15
        camera = sc.Camera.return_value
        camera.read.return_value = (None,1)
        # The old item already matches the final required count.
        counts = [1,1,0,1,0,0,1,1]
        segmentation.segment.side_effect = [(None,range(n)) for n in counts]
        with patch.dict(sys.modules,scanning=sc,segmentation=segmentation), \
             patch('ui_worker.table_clear',return_value=True), \
             patch('ui_worker.time.monotonic',side_effect=range(1000)):
            ui_worker.check_supply(1,ui_worker.Control(),resupply=True,clear=True)
        self.assertEqual(camera.read.call_count,15*len(counts))

    def test_queue_keeps_failed_objects_as_obstacles(self):
        self.run_queue_case(drop=False)

    def test_queue_continues_after_confirmed_drop(self):
        self.run_queue_case(drop=True)

    def run_queue_case(self, *, drop):
        from contextlib import ExitStack
        from threading import Event
        import tilt_execute as t
        from project_run import NoPlacement
        job = self.job('one',3,4)
        f = job.folder
        (f/'workspace.json').write_text('{}')
        np.savez(f/'front.npz',joints_rad=np.zeros(6),base_T_flange=np.eye(4))
        models = {i:np.full((4,3),float(i)) for i in (1,2,3)}
        objects = [SimpleNamespace(pixels=[i]) for i in range(3)]
        legs = [('test',np.eye(4),0.,None)]*6
        sorter = SimpleNamespace(entry=None)
        motion = Mock(stop=Event())
        motion.measured.return_value = np.zeros(6)
        attempts = []
        def prepare(sorter,i,planner,send,plane,payload,others,*args):
            attempts.append(i)
            if i == 2 and not drop:
                raise NoPlacement('배치 불가')
            self.assertEqual(set(others[:,0]), {1,3} if i == 2 else {1,2})
            job.begin(i)
            return lambda *args: job.commit(dict(job.items[i],zone=BUFFER),None)
        with ExitStack() as stack:
            def fake(obj,key,return_value=None):
                return stack.enter_context(patch.object(obj,key,return_value=return_value))
            for name in ('rclpy','Thread','RvizPreview','FlangeFeedback','Planner','validate_legs',
                         'end_state','check_open_descent','recheck','report_scene_mode'):
                stack.enter_context(patch.object(t,name))
            fake(t.time,'sleep')
            fake(t,'Replay',motion)
            fake(t,'opening',100)
            fake(t,'gripper_state',1)
            fake(t,'batch_order',[1,2,3])
            fake(t,'review',(np.zeros(3),models,{1:[],2:[1],3:[1]}))
            fake(t,'read_view',(np.ones((3,3)),objects,None,None))
            fake(t,'plan_cycle',(Mock(),legs,55.,0))
            fake(transfer,'labels',([1,2,3],dict.fromkeys(models,'H3')))
            fake(transfer,'Sorter',sorter)
            fake(job,'order',[1,2,3])
            fake(job,'prepare').side_effect = prepare
            run = fake(t,'execute_cycle')
            recovered = fake(t,'recover_drop')
            def cycle(*args, **kwargs):
                if drop and attempts[-1] == 2:
                    raise pick_one.DroppedLoad('놓침')
                return kwargs['dispatch'](42)
            run.side_effect = cycle
            t.run_tilt(f,None,execute=True,sorting=True,project=job)
        self.assertEqual(attempts,[2,3])
        self.assertEqual(run.call_count, 2 if drop else 1)
        self.assertEqual(recovered.call_count, int(drop))
        self.assertEqual([r['id'] for r in job.data['failed']],[1,2])
        self.assertEqual(job.data['count'],3)
        self.assertTrue(job.data['clear_table'])
