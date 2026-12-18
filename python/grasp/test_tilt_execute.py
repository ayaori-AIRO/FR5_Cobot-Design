"""Dry-run the hardware branch with fake feedback and no ROS node."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
from moveit_msgs.msg import RobotTrajectory
from trajectory_msgs.msg import JointTrajectoryPoint

from pick_one import JOINTS, JAW
from tilt_execute import execute_cycle, validate_legs, check_closure
from tilt_rviz import cycle


class TiltExecutionTest(unittest.TestCase):
    def setUp(self):
        self.front = np.eye(4)
        self.front[2, 3] = .45
        above = self.front.copy()
        above[2, 3] = .32
        goal = above.copy()
        goal[2, 3] = .22
        self.legs = []
        for i, (name, target, angle, _) in enumerate(cycle(self.front, above, goal, .32)):
            tr = RobotTrajectory()
            tr.joint_trajectory.joint_names = list(JOINTS)
            tr.joint_trajectory.points = [JointTrajectoryPoint(positions=[float(i)]*6) for _ in range(2)]
            self.legs.append((name, target, angle, tr))
        self.events = []
        self.pos = 100
        self.motion = Mock()
        self.motion.measured.return_value = np.zeros(6)
        self.motion.stop.is_set.return_value = False
        self.motion.feedback.at_rest.return_value = self.front, np.zeros(6)
        self.motion.execute_checked.side_effect = self.move

    def move(self, tr):
        i = int(tr.joint_trajectory.points[0].positions[0])
        self.events.append(i)
        self.motion.feedback.at_rest.return_value = self.legs[i][1].copy(), np.zeros(6)

    def simulate(self, answer='A', missed=False, dropped=False, blocked=False, return_front=True,
                 inspection=None, dispatch=None, **opts):
        def send(text):
            if text.startswith('MoveGripper'):
                self.pos = 100 if ',100,' in text else (0 if missed else 73)
                self.events.append(self.pos)
                return '0'
            if text == 'GetGripperMotionDone()':
                if dropped and 2 in self.events:
                    return '0,0,3'
                return '0,0,2' if self.pos == 73 else '0,0,1'
            return f'0,0,{self.pos}'

        def check():
            if blocked:
                raise ValueError('scene')
            return Mock()

        with patch('builtins.input', return_value=answer), patch('time.sleep'),                 patch('time.monotonic', side_effect=np.arange(0, 100, .2)):
            execute_cycle(self.motion, send, self.legs if return_front else self.legs[:5],
                          69.2, np.zeros(6), self.front, check, return_front=return_front, inspection=inspection, dispatch=dispatch, **opts)

    def test_large_cylinder_only_while_held(self):
        for _, _, _, tr in self.legs:
            p = tr.joint_trajectory.points[-1]
            p.time_from_start.nanosec = 650000000
            p.velocities = [1.]
            p.accelerations = [-1.]
        self.simulate(spec=dict(shape='CYL', size_mm=[60, 45]),
                      inspection=([self.legs[2]]*4, lambda *_: False))
        for call in self.motion.execute_checked.call_args_list:
            p = call.args[0].joint_trajectory.points[-1]
            held = p.positions[0] in (2, 3)
            self.assertEqual(p.time_from_start.sec, int(held))
            self.assertAlmostEqual(p.velocities[0], .65 if held else 1.)
            self.assertAlmostEqual(p.accelerations[0], -.65**2 if held else -1.)
        self.assertEqual(self.legs[2][-1].joint_trajectory.points[-1].time_from_start.nanosec, 650000000)

    def test_small_cylinder_and_other_shapes_keep_speed(self):
        from pick_one import held_path
        for spec in (None, dict(shape='CYL', size_mm=[50, 80]), dict(shape='BOX', size_mm=[70,70,70]),
                     dict(shape='HEX', size_mm=[69,90])):
            self.assertIs(held_path(self.legs[2][-1], spec), self.legs[2][-1])

    def test_bottom_after_lift_before_placement(self):
        def photograph(pose, guard):
            guard()
            self.assertEqual(self.pos, 73)
            self.events.append('camera')
        self.simulate(inspection=([self.legs[2]]*4, photograph))
        self.assertEqual(self.events, [0, 1, 73, 2, 2, 2, 'camera', 2, 2, 3, 100, 4, 5])

    def test_bottom_resolved_skips_only_final_descent(self):
        def transfer(held):
            self.assertEqual(self.pos, held)
            self.events.append('transfer')
            self.pos = 100
            self.motion.feedback.at_rest.return_value = self.front, np.zeros(6)
            return True

        def photograph(pose, guard):
            guard()
            self.events.append('camera')
            return True

        self.simulate(inspection=([self.legs[2]]*4, photograph), dispatch=transfer)
        self.assertEqual(self.events, [0, 1, 73, 2, 2, 2, 'camera', 2, 'transfer'])

    def test_bottom_unknown_completes_descent_before_releasing(self):
        self.simulate(inspection=([self.legs[2]]*4, lambda pose, guard: False),
                      dispatch=lambda held: False)
        self.assertEqual(self.events, [0, 1, 73, 2, 2, 2, 2, 2, 3, 100, 4, 5])

    def test_sorted_pick_continues_from_verified_overhead(self):
        entry = np.zeros(6), self.legs[0][1]
        self.motion.feedback.at_rest.return_value = entry[1], entry[0]
        sorter = Mock(entry=entry)
        def transfer(held):
            self.pos = 100
            self.motion.feedback.at_rest.return_value = entry[1], entry[0]
            return True
        self.simulate(dispatch=transfer, sorter=sorter, entry=entry)
        self.assertEqual(self.events, [1, 73, 2])

    def test_sorted_pick_rejects_wrong_overhead(self):
        entry = np.zeros(6), self.front
        with self.assertRaises(ValueError):
            self.simulate(sorter=Mock(), entry=entry)
        self.assertEqual(self.events, [])

    def test_transfer_replaces_original_place(self):
        def transfer(held):
            self.assertEqual(self.pos, held)
            self.events.append('transfer')
            self.pos = 100
            self.motion.feedback.at_rest.return_value = self.front, np.zeros(6)
            return True
        self.simulate(dispatch=transfer)
        self.assertEqual(self.events, [0, 1, 73, 2, 'transfer'])

    def test_unresolved_uses_original_place(self):
        self.simulate(dispatch=lambda held: False)
        self.assertEqual(self.events, [0, 1, 73, 2, 3, 100, 4, 5])

    def test_complete(self):
        self.simulate()
        self.assertEqual(self.events, [0, 1, 73, 2, 3, 100, 4, 5])

    def test_intermediate_pick_ends_open_above_object(self):
        self.legs[4][3].joint_trajectory.points[-1].positions = [0.] * 6
        self.simulate(return_front=False)
        self.assertEqual(self.events, [0, 1, 73, 2, 3, 100, 4])

    def test_wrong_retreat_joints_block_transfer(self):
        with self.assertRaisesRegex(ValueError, '관절 자세 불일치'):
            self.simulate(return_front=False)
        self.assertEqual(self.events[-1], 4)

    def test_cancel_and_scene_change(self):
        for kwargs in (dict(answer=''), dict(blocked=True)):
            with self.assertRaises(ValueError):
                self.simulate(**kwargs)
            self.assertEqual(self.events, [])

    def test_missed(self):
        with self.assertRaisesRegex(ValueError, '닫기 확인 실패'):
            self.simulate(missed=True)
        self.assertEqual(self.events, [0, 1, 0])

    def test_drop(self):
        with self.assertRaisesRegex(ValueError, '놓침'):
            self.simulate(dropped=True)
        self.assertEqual(self.events, [0, 1, 73, 2])

    def test_bad_arrival(self):
        def wrong(tr):
            self.move(tr)
            if self.events[-1] == 1:
                self.motion.feedback.at_rest.return_value[0][0, 3] += .01
        self.motion.execute_checked.side_effect = wrong
        with self.assertRaisesRegex(ValueError, '불일치'):
            self.simulate()
        self.assertEqual(self.events, [0, 1])

    def test_display_trajectory_rejected(self):
        self.legs[-1][3].joint_trajectory.joint_names.append(JAW)
        with self.assertRaisesRegex(ValueError, '6축'):
            validate_legs(self.legs)

    def test_low_pose(self):
        low = np.diag([1., -1., -1., 1.])
        low[2, 3] = .19
        with self.assertRaisesRegex(ValueError, '간섭'):
            check_closure(low, np.zeros(3), np.empty((0, 3)))


    def batch(self, execute, answer='A', fail=False, live_check=False):
        import json
        from contextlib import ExitStack
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import tilt_execute as app

        with TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            (folder/'workspace.json').write_text('{}')
            rows = [dict(id=i, grasp=dict(score=i)) for i in (1, 2)]
            (folder/'grasp_points.json').write_text(json.dumps(dict(objects=rows)))
            np.savez(folder/'front.npz', joints_rad=np.zeros(6), base_T_flange=self.front)
            for name in ('review read_view plan_cycle publish_paths rclpy FlangeFeedback '
                         'Replay Camera Thread opening gripper_state verify_live recheck '
                         'check_open_descent execute_cycle').split():
                stack.enter_context(patch.object(app, name))
            stack.enter_context(patch('time.sleep'))
            self.prompt = stack.enter_context(patch('builtins.input', return_value=answer))
            points = np.zeros((1, 3))
            app.review.return_value = (np.zeros(3), {1: points, 2: points}, {1: 'saved', 2: 'tilt'})
            app.read_view.return_value = (points[None], [Mock(pixels=([0], [0]))]*2, None, np.ones((1, 1)))
            def plan(n, s, f, c, p, m, *, entry, return_front):
                if c == 'saved' and not live_check:
                    np.testing.assert_array_equal(entry[0], np.full(6, 4.))
                    np.testing.assert_array_equal(entry[1], self.legs[4][1])
                else:
                    self.assertIsNone(entry)
                self.assertEqual(return_front, live_check or c == 'saved')
                return Mock(), self.legs if return_front else self.legs[:5], 65., int(c == 'tilt')
            app.plan_cycle.side_effect = plan
            app.Replay.return_value = self.motion
            app.opening.return_value = 100
            app.gripper_state.return_value = 1
            self.path_check = app.recheck
            self.camera = app.Camera
            self.pad_check = app.check_open_descent
            scene = ([points, points], [points, points])
            app.verify_live.side_effect = [scene, ValueError('changed') if fail else scene, scene]

            def simulate(*args, mode, confirmed, replacement, entry, return_front):
                self.assertEqual(return_front, live_check or mode == '수직')
                self.assertEqual(entry is None, live_check or mode != '수직')
                self.assertTrue(confirmed)
                args[6]()
                self.events.append(mode)

            app.execute_cycle.side_effect = simulate
            self.feedback = app.FlangeFeedback
            self.live = app.verify_live
            app.run_tilt(folder, None, execute=execute, live_check=live_check)

    def test_batch_preview_is_read_only(self):
        self.batch(False)
        self.feedback.assert_not_called()
        self.prompt.assert_not_called()
        self.assertEqual(self.events, [])

    def test_batch_saved_only_keeps_path_and_pad_checks(self):
        self.batch(True)
        self.camera.assert_not_called()
        self.live.assert_not_called()
        self.assertEqual(self.events, ['+30° 경사', '수직'])
        self.assertEqual(self.path_check.call_count, 2)
        self.pad_check.assert_called_once()
        for call in self.path_check.call_args_list:
            self.assertEqual(call.args[3].shape, (1, 3))

    def test_batch_score_order_and_live_recheck(self):
        self.batch(True, live_check=True)
        self.prompt.assert_called_once()
        self.assertEqual(self.events, ['+30° 경사', '수직'])
        self.assertEqual([call.args[4] for call in self.live.call_args_list], [(), (), (2,)])

    def test_batch_cancel(self):
        with self.assertRaisesRegex(ValueError, '실행 취소'):
            self.batch(True, answer='')
        self.assertEqual(self.events, [])

    def test_batch_scene_change_stops_before_motion(self):
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.batch(True, fail=True, live_check=True)
        self.assertEqual(self.events, [])


    def test_changed_path_requires_approval_before_motion(self):
        preview, verify = Mock(), Mock()
        with patch('tilt_execute.opening', return_value=100), \
                patch('tilt_execute.gripper_state', return_value=1), \
                patch('builtins.input', return_value=''), self.assertRaisesRegex(ValueError, '취소'):
            execute_cycle(self.motion, Mock(), self.legs, 65., np.zeros(6),
                          self.front, verify, replacement=preview)
        preview.assert_called_once()
        verify.assert_called_once()
        self.motion.execute_checked.assert_not_called()


class HandlingSpeedTest(unittest.TestCase):
    def test_turn_uses_one_cartesian_request_with_midpoint(self):
        from pick_one import plan_leg
        motion, cart = Mock(), Mock()
        reply = motion.wait.return_value
        reply.error_code.val, reply.fraction = 1, 1.
        reply.solution = RobotTrajectory()
        jt = reply.solution.joint_trajectory
        jt.joint_names = list(JOINTS)
        for i in range(3):
            point = JointTrajectoryPoint(positions=[i*.04]*6)
            point.time_from_start.nanosec = i*100_000_000
            jt.points.append(point)
        via, goal = np.eye(4), np.eye(4)
        via[0,3], goal[1,3] = .09, .12
        with patch('pick_one.fk_pose', return_value=goal):
            plan_leg(motion, cart, Mock(), np.zeros(6), goal, .3, .24, bottom=True, via=via)
        cart.call_async.assert_called_once()
        req = cart.call_async.call_args.args[0]
        self.assertTrue(req.avoid_collisions)
        mid, end = req.waypoints
        self.assertAlmostEqual(mid.position.x, .09)
        self.assertAlmostEqual(end.position.y, .12)
        self.assertAlmostEqual(end.position.z, -.1)
        t = jt.points[-1].time_from_start
        self.assertAlmostEqual(t.sec + t.nanosec*1e-9, .24/.225)

    def test_handling_limits_for_empty_and_loaded_gripper(self):
        from pick_one import plan_leg
        for jaw, distance, bottom, expected in (
            (0., .10, False, 1.), (.32, .05, False, .5), (.32, 0., False, .063/.315),
            (.32, .225, True, 1.), (.32, 0., True, .063/.756),
        ):
            with self.subTest(jaw=jaw, distance=distance, bottom=bottom):
                motion, cart = Mock(), Mock()
                reply = motion.wait.return_value
                reply.error_code.val, reply.fraction = 1, 1.
                jt = RobotTrajectory().joint_trajectory
                reply.solution.joint_trajectory = jt
                jt.joint_names = list(JOINTS)
                jt.points = [JointTrajectoryPoint(positions=[x]*6) for x in (0., .063)]
                jt.points[-1].time_from_start.nanosec = 50_000_000
                with patch('pick_one.fk_pose', return_value=np.eye(4)):
                    plan_leg(motion, cart, Mock(), np.zeros(6), np.eye(4), jaw, distance, bottom=bottom)
                req = cart.call_async.call_args.args[0]
                self.assertTrue(req.avoid_collisions)
                self.assertEqual(req.max_velocity_scaling_factor, .24 if bottom else .10)
                self.assertEqual(req.max_acceleration_scaling_factor, .45 if bottom else .12)
                t = jt.points[-1].time_from_start
                self.assertAlmostEqual(t.sec + t.nanosec*1e-9, expected)


class LinkedPreviewTest(unittest.TestCase):
    def test_three_objects_share_endpoints_and_return_once(self):
        from tilt_execute import end_state
        from tilt_rviz import path

        # Encode XYZ directly in fake joints to check every planning boundary.
        def pose(q):
            result = np.eye(4)
            result[:3, 3] = q[:3]
            return result

        transfers = []
        def leg(planner, cart, fk, joints, goal, jaw, distance, *, transit):
            transfers.append(transit)
            np.testing.assert_allclose(distance, np.linalg.norm(goal[:3, 3]-joints[:3]))
            end = np.r_[goal[:3, 3], np.zeros(3)]
            tr = RobotTrajectory()
            jt = tr.joint_trajectory
            jt.joint_names = list(reversed(JOINTS))
            jt.points = [JointTrajectoryPoint(positions=q[::-1].tolist()) for q in (joints, end)]
            return tr, end

        start = np.array([0., 0., .5, 0., 0., 0.])
        payload = np.array([[0., 0., 0.], [10., 0., 0.], [0., 10., 0.]])
        labels = []
        entry = None
        with patch('tilt_rviz.plan_leg', side_effect=leg), patch('tilt_rviz.flange', side_effect=pose), \
                patch('tilt_rviz.clearance', return_value=(50., 50.)) as gaps:
            for i in range(1, 4):
                above = pose([i*.1, 0., .35])
                target = pose([i*.1, 0., .25])
                gaps.reset_mock()
                display, legs = path(Mock(), start, pose(start), above, target, .32,
                                     np.zeros(3), np.empty((0, 3)), payload,
                                     entry=entry, return_front=i == 3)
                np.testing.assert_array_equal(gaps.call_args_list[0].args[2], payload)
                np.testing.assert_allclose(display.trajectory_start.joint_state.position[:6],
                                           start if entry is None else entry[0])
                self.assertEqual(len(display.trajectory), len(legs))
                labels.extend(item[0] for item in legs)
                entry = end_state(legs)
                np.testing.assert_allclose(entry[1], above if i < 3 else pose(start))
        self.assertEqual(len(labels), 16)
        self.assertEqual(transfers, [True, False, False, False, False] * 3 + [True])
        self.assertEqual(labels.count('다음 물체 상공 이동'), 2)
        self.assertEqual(labels.count('정면 복귀'), 1)
        self.assertEqual(labels[-1], '정면 복귀')


class AlternativeTest(unittest.TestCase):
    def test_order_and_offsets(self):
        from grasp_planning import alternatives
        saved = dict(closing_yaw_deg=178, tip_center_mm=[100., 0., 40.], top_center_mm=[100., 0., 70.])
        def fake(points, others, plane, depth, axes, *, fixed_xy=None):
            return dict(score=1., axis=axes[0], center=fixed_xy, depth=depth)
        with patch('grasp_planning.candidate', side_effect=fake):
            items = list(alternatives(saved, None, None, None))
        self.assertEqual([(g['axis'], g['depth']) for _, g in items[:2]], [(178, 25), (178, 20)])
        self.assertEqual({g['depth'] for name, g in items if name == '다른 접촉면'}, {30, 25, 20, 19, 18})
        items = [(name, g) for name, g in items if g['depth'] == 30]
        self.assertEqual([g['axis'] for _, g in items[:4]], [3, 173, 178, 178])
        offsets = np.array([g['center'] for _, g in items[:4]]) - [100, 0]
        np.testing.assert_allclose(np.linalg.norm(offsets, axis=1), [0, 0, 2, 2])
        np.testing.assert_allclose(offsets[2], -offsets[3])
        self.assertTrue(all(label == '다른 접촉면' for label, _ in items[4:]))

    def test_saved_25_refits_20_without_deepening(self):
        from grasp_planning import alternatives
        saved = dict(closing_yaw_deg=170, top_center_mm=[0, 0, 38.7], tip_center_mm=[0, 0, 13.7])
        with patch('grasp_planning.candidate', return_value={'width_mm': 59.3}) as fit:
            label, grasp = next(alternatives(saved, None, None, None))
            fit.assert_called_once_with(None, None, None, 20, [170])
            self.assertEqual(grasp['width_mm'], 59.3)
            self.assertEqual(label, '파지 깊이 변경')

    def test_no_unverified_shallow_grip(self):
        from grasp_planning import alternatives
        saved = dict(closing_yaw_deg=170, top_center_mm=[0, 0, 38.7], tip_center_mm=[0, 0, 18.7])
        with patch('grasp_planning.candidate', return_value=None) as fit:
            self.assertEqual(list(alternatives(saved, None, None, None)), [])
            self.assertEqual({call.args[3] for call in fit.call_args_list}, {20, 19, 18})

    def test_previous_interference_excluded(self):
        from tilt_execute import remaining_choices
        first = np.eye(4)
        second = np.eye(4)
        second[:2, :2] = [[0, -1], [1, 0]]
        options = [((None, 0, None, goal, .4, None), 65.) for goal in (first, second)]
        selected = list(remaining_choices(iter(options), np.array([[50., 0., 170.]])))
        self.assertEqual(len(selected), 1)
        self.assertIs(selected[0][0][3], second)


class HexSelectionTest(unittest.TestCase):
    def setUp(self):
        self.data = (0, 53., 69., None, np.zeros(2))
        self.choice = lambda sign: (50., sign, np.eye(4), np.eye(4), .32, np.empty((0, 3)))
        self.saved = Mock(return_value=[(self.choice(0), 66.5)])

    def plan(self, signs, failures):
        from hex_tilt_preview import ranked_choices
        from tilt_rviz import plan_and_display
        choices = ranked_choices(self.data, [self.choice(s) for s in signs], self.saved, True)
        pub = Mock()
        pub.get_subscription_count.return_value = 1
        with patch('tilt_rviz.Planner'), patch('tilt_rviz.fk_pose'), patch('tilt_rviz.pose_check'), \
                patch('tilt_rviz.check_closure'), patch('tilt_rviz.publish_paths'), \
                patch('tilt_rviz.path', side_effect=[ValueError('blocked')]*failures + [('display', 'legs')]):
            return plan_and_display(None, pub, np.zeros(6), np.eye(4), choices, np.zeros(3), None)

    def test_tilt_first(self):
        self.assertEqual(self.plan([-1, 1], 2), ('legs', 53., 1))
        self.saved.assert_not_called()

    def test_saved_without_tilt(self):
        self.assertEqual(self.plan([], 0), ('legs', 66.5, 0))

    def test_saved_after_both_tilts_and_flips_fail(self):
        self.assertEqual(self.plan([-1, 1], 4), ('legs', 66.5, 0))
        self.saved.assert_called_once()

    def test_no_motion_candidate(self):
        self.saved.return_value = []
        with self.assertRaisesRegex(ValueError, '경로 없음'):
            self.plan([-1, 1], 4)

    def test_saved_pose_not_flipped_on_failure(self):
        with self.assertRaisesRegex(ValueError, '경로 없음'):
            self.plan([], 1)

    def test_saved_open_pad_interference(self):
        from tilt_geometry import check_open_descent
        check_open_descent(np.array([[33., 0., 170.]]), np.eye(4))
        for x in (-50., 50.):
            with self.assertRaisesRegex(ValueError, '열린 패드'):
                check_open_descent(np.array([[x, 0., 170.]]), np.eye(4))

    def test_saved_id_and_width(self):
        import json
        import tempfile
        from pathlib import Path
        from hex_tilt_preview import saved_grasp
        from grasp_planning import OPEN_TIP_M
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            goal = dict(top_center_mm=[600, 0, 70], tip_center_mm=[601, 0, 40],
                        closing_yaw_deg=25, width_mm=62.)
            rows = [dict(id=2, grasp=goal), dict(id=1, grasp=None)]
            (folder/'grasp_points.json').write_text(json.dumps(dict(frame='base_link', objects=rows)))
            front = np.eye(4)
            front[2, 3] = .5
            np.savez(folder/'front.npz', base_T_flange=front)
            shapes = [np.array([[.3, .2, .07]]), np.array([[.6, 0., .07]])]
            objects = [Mock(center=xyz[0]) for xyz in shapes]
            args = (dict(plane=[0., 0., 0.]), shapes, shapes[0]*1000)
            with patch('hex_tilt_preview.read_view', return_value=(None, objects)):
                choice, width = saved_grasp(folder, 2, *args)[0]
                self.assertEqual(width, 62.)
                pose = choice[3]
                np.testing.assert_allclose(pose[:3,3], [.601, 0., .04+OPEN_TIP_M])
                self.assertAlmostEqual(np.degrees(np.arctan2(pose[1,0], pose[0,0])), 25.)
                with self.assertRaisesRegex(ValueError, '복원 파지점 없음'):
                    saved_grasp(folder, 1, *args)


class PadEvidenceTest(unittest.TestCase):
    def test_visibility_needs_valid_clear_neighborhood(self):
        from tilt_execute import sees_free
        xyz = np.array([[0., 0., .5], [1., 0., .5], [0., 0., -.5]])
        k = np.array([[100., 0., 3.], [0., 100., 3.], [0., 0., 1.]])
        depth = np.full((7, 7), .53)
        def visible():
            return sees_free(xyz, depth, k, np.zeros(5), np.eye(4))
        np.testing.assert_array_equal(visible(), [True, False, False])
        for z in (0., .4, .507, np.nan):
            depth[1, 1] = z
            self.assertFalse(visible().any())

    def test_precheck_covers_pad_drift_without_relaxing_arrival(self):
        from tilt_geometry import open_pad_hits, parts, check_open_descent
        from tilt_execute import PAD_PRECHECK_MM
        pad = list(parts(0))[2]
        lo, hi = pad.min(0), pad.max(0)
        goal = np.eye(4)
        for axis in range(3):
            edge = (lo + hi)/2
            edge[axis] = hi[axis]
            direction = np.eye(3)[axis]
            pts = np.array([edge + d*direction for d in (.04, .9, 1.1)])
            self.assertFalse(open_pad_hits(pts, goal).any())
            np.testing.assert_array_equal(open_pad_hits(pts, goal, margin_mm=PAD_PRECHECK_MM),
                                          [True, True, False])
            arrived = goal.copy()
            arrived[:3, 3] = .0003*direction
            with self.assertRaisesRegex(ValueError, '간섭 1점'):
                check_open_descent(pts, arrived)

    def test_only_verified_edge_spill_is_removed(self):
        from tilt_execute import vertical_target
        import tempfile
        from pathlib import Path
        hit = np.array([[50., 0., 170.]])
        model = np.array([[30., 0., 160.]])
        with tempfile.TemporaryDirectory() as tmp, patch('tilt_execute.sees_free') as sees:
            folder = Path(tmp)
            for name in ('front', 'right', 'left', 'top'):
                np.savez(folder/f'{name}.npz', depth_m=[], k=[], d=[], base_T_optical=[])
            def verify(votes=2, current=True, edges=hit/1000, saved=model):
                sees.side_effect = [np.array([i < votes]) for i in range(4)]
                return vertical_target(folder, np.eye(4), saved, edges, hit,
                                       lambda xyz: np.array([current]))
            np.testing.assert_array_equal(verify(), model)
            for kwargs in (dict(votes=1), dict(current=False), dict(edges=model/1000), dict(saved=hit)):
                with self.assertRaises(ValueError):
                    verify(**kwargs)


class WristMedianTest(unittest.TestCase):
    def test_missing_and_new_surfaces(self):
        from tilt_execute import wrist_depth
        frames = np.full((15, 1, 5), .6, dtype=np.float32)
        frames[-1, 0, 0] = 0       # transient hole
        frames[:8, 0, 1] = 0      # insufficient valid depths
        frames[-1, 0, 2] = .41    # new obstacle
        frames[-3:, 0, 3] = 0     # no recent depth
        frames[1, 0, 4] = .2      # old outlier
        np.testing.assert_allclose(wrist_depth(frames), [[.6, 0, .41, 0, .6]])

    def check_frames(self, stamps, moved=False):
        from tilt_execute import wrist_free
        wrist, feedback = Mock(), Mock()
        wrist.signature = dict(k=[[100., 0., 3.], [0., 100., 3.], [0., 0., 1.]], d=[0.]*5)
        frames = iter(stamps)
        def read():
            wrist.stamp_ns = next(frames)*1_000_000
            return None, np.full((7, 7), .54)
        wrist.read.side_effect = read
        feedback.clock.now.return_value.nanoseconds = 1_100_000_000
        def rest(ts):
            pose = np.eye(4)
            if moved and ts == 700_000_000:
                pose[0, 3] = .002
            return pose, np.zeros(6)
        feedback.at_rest.side_effect = rest
        with patch('tilt_execute.wrist_transform', return_value=np.eye(4)):
            return wrist_free(wrist, feedback, np.eye(4), 1_000_000_000,
                              np.array([[0., 0., .5]]), after=200_000_000)

    def test_buffered_frames(self):
        self.assertTrue(self.check_frames([100, 200, *range(300, 1001, 50)])[0])

    def test_duplicate_and_unsynchronized(self):
        with self.assertRaisesRegex(ValueError, '동기화 실패'):
            self.check_frames([300, 300, *range(400, 1001, 50), 1300])

    def test_full_but_early_batch(self):
        from tilt_execute import WristSyncError
        with self.assertRaisesRegex(WristSyncError, '15/15장.*-177 ms.*310 ms'):
            self.check_frames([*range(263, 824, 40), 1310])
        self.assertTrue(self.check_frames([*range(263, 824, 40), 1100])[0])

    def test_motion_inside_window(self):
        with self.assertRaisesRegex(ValueError, '자세 변경'):
            self.check_frames(range(300, 1001, 50), moved=True)


class WristRecaptureTest(unittest.TestCase):
    def test_hole_does_not_hide_near_surface(self):
        from tilt_execute import sees_free, WristDepthMissing
        k = np.array([[100., 0., 3.], [0., 100., 3.], [0., 0., 1.]])
        xyz = np.array([[0., 0., .5]])
        depth = np.full((7, 7), .54)
        depth[2, 2] = 0
        latest = depth.copy()
        with self.assertRaises(WristDepthMissing):
            sees_free(xyz, depth, k, np.zeros(5), np.eye(4), report=True)
        latest[2, 3] = .49
        with self.assertRaisesRegex(ValueError, '깊이 여유'):
            sees_free(xyz, depth, k, np.zeros(5), np.eye(4), report=True, latest=latest)

    def run_check(self, results):
        from tilt_execute import verify_vertical
        self.hit = np.array([[.05, 0., .17]])
        self.observe = Mock(side_effect=[([self.hit],), ([self.hit[:0]],), ([self.hit[:0]],)])
        self.confirm = Mock(side_effect=results)
        with patch('tilt_execute.vertical_target', side_effect=lambda *args: args[-1](args[-2]/1000)):
            return verify_vertical(None, None, None, None, 1, self.observe, self.confirm)

    def test_missing_location_is_rechecked_even_when_it_disappears(self):
        from tilt_execute import WristDepthMissing
        self.run_check([WristDepthMissing(np.array([[.05, 0., .17]])), True])
        self.assertEqual(self.observe.call_count, 2)
        np.testing.assert_allclose(self.confirm.call_args.args[0], self.hit)

    def test_limit_three_batches(self):
        from tilt_execute import WristDepthMissing
        with self.assertRaisesRegex(ValueError, '3회 검사'):
            self.run_check([WristDepthMissing(np.array([[.05, 0., .17]]))]*3)
        self.assertEqual(self.observe.call_count, 3)

    def test_no_recapture_on_other_errors(self):
        with self.assertRaisesRegex(ValueError, '간섭'):
            self.run_check([ValueError('간섭')])
        self.assertEqual(self.observe.call_count, 1)

    def test_sync_retry_keeps_missing_coordinates(self):
        from tilt_execute import WristDepthMissing, WristSyncError
        self.run_check([WristDepthMissing(np.array([[.05, 0., .17]])),
                        WristSyncError('시차', np.array([[.05, 0., .17]])), True])
        self.assertEqual(self.observe.call_count, 3)
        np.testing.assert_allclose(self.confirm.call_args.args[0], self.hit)

    def test_sync_failure_stops_after_three_sets(self):
        from tilt_execute import WristSyncError
        with self.assertRaisesRegex(ValueError, '3회 검사 실패.*시차'):
            self.run_check([WristSyncError('시차', np.array([[.05, 0., .17]]))]*3)
        self.assertEqual(self.observe.call_count, 3)
