"""Exercise sequencing without connecting to ROS or hardware."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pick_one import check_scene, perform


class OccludedBoxTest(unittest.TestCase):
    def setUp(self):
        self.spec = dict(shape='B6', pose=1, yaw=0, center=[0,0], error=2., separation=3.)
        x,y = np.mgrid[-30:31:2,-55:56:2].reshape(2,-1)
        self.roof = np.column_stack((x,y,np.full_like(x,60)))
        y,z = np.mgrid[-55:56:2,5:60:2].reshape(2,-1)
        self.wall = np.column_stack((np.full_like(y,30),y,z))
        self.points = np.vstack((self.roof,self.wall)).astype(float)

    def grasp(self, points, obstacles=(), **values):
        from grasp_planning import occluded_box_grasp
        return occluded_box_grasp(dict(self.spec,**values), points,
                                  np.asarray(obstacles).reshape(-1,3), np.zeros(3))

    def test_shallow_pick_requires_measured_contacts_and_closure_gap(self):
        from grasp_planning import candidate, face_grasps, pick_targets, SHALLOW_DEPTHS_MM
        from types import SimpleNamespace
        plane = np.zeros(3)
        others = np.empty((0,3))
        points = np.vstack((self.points, self.wall*[-1,1,1])) - [0,0,15.4]
        self.assertIsNone(candidate(points, others, plane, 20))
        self.assertIsNone(candidate(points, others, plane, 19))
        self.assertIsNone(candidate(points, others, plane, 17))
        self.assertIsNone(candidate(self.points-[0,0,15.4], others, plane, 18, [0], box_width=60))
        spec = dict(shape='BOX', size_mm=[60,110,44.6], pose=0, yaw=0)
        g = next(face_grasps(spec, points, others, plane, 19, depths=SHALLOW_DEPTHS_MM))
        self.assertAlmostEqual(g['floor_gap_mm'], 26.6)
        front = np.eye(4)
        front[2,3] = .5
        obj = SimpleNamespace(center=np.array(g['top_center_mm'])/1000)
        def check(grasp):
            return pick_targets(dict(id=1, grasp=grasp), dict(plane=plane),
                                [obj], [points/1000], front)
        self.assertAlmostEqual(check(g)[0], 60)
        with self.assertRaisesRegex(ValueError, '개폐 중 바닥'):
            check(dict(g, tip_center_mm=[0.,0.,25.6]))
        with self.assertRaisesRegex(ValueError, '접촉점'):
            check(dict(g, inferred_contact=1))
        self.assertIsNotNone(candidate(points+[0,0,1], others, plane, 19, [0]))

    def test_low_object_uses_measured_pad_extension(self):
        from grasp_planning import candidate, closure_floor_mm, pick_targets
        from types import SimpleNamespace
        plane = np.zeros(3)
        others = np.empty((0, 3))
        points = np.vstack((self.roof, self.wall, self.wall*[-1,1,1])) - [0,0,21]
        points = points[points[:, 2] >= 15]
        def fit(cloud, depth=12):
            return candidate(cloud, others, plane, depth, [0])
        g = fit(points)
        self.assertAlmostEqual(g['width_mm'], 60)
        self.assertGreaterEqual(closure_floor_mm(g['tip_center_mm'], 0, plane), 10)
        self.assertIsNone(fit(points, 13))
        self.assertIsNone(fit(points+[0,0,10]))
        self.assertIsNone(fit(points*[1.4,1,1]))
        self.assertIsNone(fit(points[points[:,2] >= 27]))
        missing = points[points[:,0] >= -29]
        self.assertIsNone(fit(missing))
        front = np.eye(4)
        front[2,3] = .5
        obj = SimpleNamespace(center=np.array(g['top_center_mm'])/1000)
        def check(cloud):
            return pick_targets(dict(id=1, grasp=g), dict(plane=plane),
                                [obj], [cloud/1000], front)
        self.assertAlmostEqual(check(points)[0], 60)
        with self.assertRaisesRegex(ValueError, '실측 접촉'):
            check(missing)

    def test_single_wall_either_side(self):
        for sign in (-1,1):
            g = self.grasp(self.points*[sign,1,1])
            self.assertEqual(g['inferred_contact'], int(sign<0))
            self.assertEqual(g['width_mm'],60)
            np.testing.assert_allclose(g['tip_center_mm'],[0,0,30],atol=.01)

    def test_no_inference_when_evidence_is_insufficient(self):
        self.assertIsNone(self.grasp(self.roof.astype(float)))
        self.assertIsNone(self.grasp(self.points, separation=.35))
        self.assertIsNone(self.grasp(self.points, shape='unknown'))
        self.assertIsNone(self.grasp(self.points, shape='C2'))
        self.assertIsNone(self.grasp(self.points[self.points[:,1]<30]))
        both = np.vstack((self.points,self.wall*[-1,1,1]))
        self.assertNotIn('inferred_contact',self.grasp(both))

    def test_offset_uses_two_measured_walls_before_inference(self):
        wall = self.wall[self.wall[:,1]>=3]*[-1,1,1]
        g = self.grasp(np.vstack((self.points,wall)))
        self.assertEqual(g['method'],'box_measured_shift')
        self.assertNotIn('inferred_contact',g)
        self.assertLessEqual(abs(g['shift_mm']),5)

    def test_inference_keeps_clearance_checks(self):
        self.assertIsNone(self.grasp(self.points, [[50,0,55]]))
        self.assertIsNone(self.grasp(self.points, [[40,0,58]]))
        self.assertIsNone(self.grasp(np.vstack((self.points,[47,0,48]))))


class FKQueryTest(unittest.TestCase):
    def test_timeout_then_success(self):
        from pick_one import fk_pose
        from geometry_msgs.msg import PoseStamped
        motion, fk = Mock(), Mock()
        first, second = Mock(), Mock()
        fk.call_async.side_effect = [first, second]
        pose = PoseStamped()
        pose.header.frame_id = 'base_link'
        pose.pose.orientation.w = 1.
        reply = Mock(pose_stamped=[pose])
        reply.error_code.val = 1
        motion.wait.side_effect = [TimeoutError(), reply]
        np.testing.assert_allclose(fk_pose(motion, fk, np.zeros(6)), np.eye(4))
        first.cancel.assert_called_once()
        second.cancel.assert_not_called()
        self.assertEqual(fk.call_async.call_count, 2)

    def test_timeout_limit(self):
        from pick_one import fk_pose
        motion, fk = Mock(), Mock()
        motion.wait.side_effect = TimeoutError()
        with self.assertRaisesRegex(TimeoutError, '/compute_fk 3회'):
            fk_pose(motion, fk, np.zeros(6))
        self.assertEqual(fk.call_async.call_count, 3)

    def test_invalid_response_is_not_retried(self):
        from pick_one import fk_pose
        motion, fk = Mock(), Mock()
        motion.wait.return_value.error_code.val = -1
        with self.assertRaisesRegex(ValueError, 'FK 실패'):
            fk_pose(motion, fk, np.zeros(6))
        fk.call_async.assert_called_once()


class PickTest(unittest.TestCase):
    def simulate(self, closed, slip=False, caught="0,0,2", opened="0,0,1", dropped=False):
        self.events = []
        pos = 100
        closing = False

        def send(text):
            nonlocal pos, closing
            if text.startswith('MoveGripper'):
                self.events.append(text)
                closing = text.startswith("MoveGripper(1,0,")
                pos = max(closed, int(text.split(',')[1]))
                return '0'
            if text == 'GetGripperMotionDone()':
                if dropped and self.events[-1] == 2:
                    return '0,0,3'
                return caught if closing else opened
            if slip and self.events and self.events[-1] == 2:
                return '0,0,0'
            return f'0,0,{pos}'

        with patch('pick_one.time.sleep'), patch('pick_one.time.monotonic', side_effect=range(100)):
            perform(lambda index, held=None: self.events.append(index), send, 63)

    def test_cycle(self):
        self.simulate(66)
        self.assertEqual(self.events, [0, 1, 'MoveGripper(1,0,20,20)', 2, 3,
                                       'MoveGripper(1,100,20,20)', 4])

    def test_no_lift_on_bad_opening(self):
        for pos in (100, 0, 3, 97):
            with self.assertRaises(ValueError):
                self.simulate(pos)
            self.assertNotIn(2, self.events)

    def test_stable_grasp_does_not_measure_width(self):
        self.simulate(50)
        self.assertEqual(self.events[-1], 4)

    def test_stuck_open(self):
        with self.assertRaisesRegex(ValueError, '닫기 확인 실패.*100% → 100%'):
            self.simulate(100)
        self.assertEqual(self.events, [0, 1, 'MoveGripper(1,0,20,20)'])

    def test_hold_failure(self):
        with self.assertRaises(ValueError):
            self.simulate(66, True)
        self.assertEqual(self.events[-1], 2)

    def test_observed_feedback(self):
        self.simulate(63)
        self.assertEqual(self.events[-1], 4)

    def test_no_lift_without_confirmed_grip(self):
        for reply in ('0,0,0', '0,0,1', '0,0,3', '0,1,2', '1,0,2', '0,0,9'):
            with self.subTest(reply=reply), self.assertRaises(ValueError):
                self.simulate(63, caught=reply)
            self.assertNotIn(2, self.events)

    def test_drop_even_if_position_unchanged(self):
        with self.assertRaisesRegex(ValueError, '놓침'):
            self.simulate(63, dropped=True)
        self.assertEqual(self.events[-1], 2)

    def test_no_retraction_if_still_gripping(self):
        with self.assertRaises(ValueError):
            self.simulate(63, opened='0,0,2')
        self.assertNotIn(4, self.events)

    def test_displaced(self):
        cloud = np.zeros((100, 3))
        check_scene([cloud], [cloud.copy()])
        with self.assertRaises(ValueError):
            check_scene([cloud], [cloud + .01])


class SequenceTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=i, grasp=dict(score=score)) for i, score in enumerate((88, 87, 90), 1)]

    def test_rank_and_single(self):
        from pick_one import select_rows
        self.assertEqual([r['id'] for r in select_rows(self.rows, None, True)], [3, 1, 2])
        self.assertEqual(select_rows(self.rows, None, False), self.rows[2:])
        self.assertEqual(select_rows(self.rows, 2, False), self.rows[1:2])

    def test_invalid_batch(self):
        from pick_one import select_rows
        for row in (self.rows[0], dict(id=4, grasp=None)):
            with self.assertRaises(ValueError):
                select_rows(self.rows+[row], None, True)

    def test_recheck_each_object(self):
        from pick_one import sequence
        events = []
        sequence([(i, 63, []) for i in (3, 1, 2)], lambda i, *_: events.append(i),
                 lambda done: events.append(done), True)
        self.assertEqual(events, [(), 3, (3,), 1, (3, 1), 2])

    def test_abort_on_failed_grip_or_scene(self):
        from pick_one import sequence
        events = []

        def visit(i, *_):
            events.append(i)
            if i == 1:
                raise ValueError('grip')

        with self.assertRaisesRegex(ValueError, 'grip'):
            sequence([(i, 63, []) for i in (3, 1, 2)], visit, lambda done: None, True)
        self.assertEqual(events, [3, 1])
        with self.assertRaises(ValueError):
            sequence([(2, 63, [])], visit, lambda done: check_scene([np.zeros((4, 3))], []), True)
        self.assertEqual(events, [3, 1])


class ArrivalTest(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock
        self.motion = Mock()
        self.motion.stop.is_set.return_value = False
        self.rest = self.motion.feedback.at_rest
        self.guard = Mock()
        self.moving = ValueError('Flange moving: wait until stationary')

    @patch('pick_one.time.sleep')
    def test_transient_motion_rechecks_only_feedback(self, sleep):
        from pick_one import wait_arrival
        self.rest.side_effect = [self.moving, (np.eye(4), None)]
        wait_arrival(self.motion, np.eye(4), self.guard)
        self.assertEqual(self.guard.call_count, 3)
        self.assertEqual(self.rest.call_count, 2)
        self.motion.execute_checked.assert_not_called()

    def test_motion_timeout(self):
        from pick_one import wait_arrival
        self.rest.side_effect = self.moving
        with self.assertRaisesRegex(ValueError, '시간 초과'):
            wait_arrival(self.motion, np.eye(4), self.guard, timeout=0)

    def test_pose_error_not_retried(self):
        from pick_one import wait_arrival
        wrong = np.eye(4)
        wrong[2, 3] = .01
        self.rest.return_value = (wrong, None)
        with self.assertRaisesRegex(ValueError, '불일치'):
            wait_arrival(self.motion, np.eye(4), self.guard)
        self.rest.assert_called_once()

    @patch('pick_one.time.sleep')
    def test_lost_grip_while_waiting(self, sleep):
        from pick_one import wait_arrival
        self.rest.side_effect = self.moving
        self.guard.side_effect = [None, ValueError('놓침')]
        with self.assertRaisesRegex(ValueError, '놓침'):
            wait_arrival(self.motion, np.eye(4), self.guard)
        self.rest.assert_called_once()

    def test_invalid_feedback_not_retried(self):
        from pick_one import wait_arrival
        self.rest.side_effect = ValueError('Invalid flange feedback')
        with self.assertRaisesRegex(ValueError, 'Invalid'):
            wait_arrival(self.motion, np.eye(4), self.guard)
        self.rest.assert_called_once()


class FloorClearanceTest(unittest.TestCase):
    def test_short_block(self):
        from grasp_planning import floor_gap_mm, MIN_FLOOR_GAP_MM
        self.assertEqual(MIN_FLOOR_GAP_MM, 25.)
        self.assertLess(floor_gap_mm([0, 0, 10], 0, [0, 0, -.011]), MIN_FLOOR_GAP_MM)
        self.assertGreater(floor_gap_mm([0, 0, 15], 0, [0, 0, -.011]), MIN_FLOOR_GAP_MM)

    def test_sloped_floor_checks_outer_edge(self):
        from grasp_planning import floor_gap_mm
        self.assertAlmostEqual(floor_gap_mm([0, 0, 26], 0, [.02, 0, 0]), 24.81)
        self.assertAlmostEqual(floor_gap_mm([0, 0, 26], 90, [.02, 0, 0]), 25.76)


class PlacedObjectTest(unittest.TestCase):
    def test_only_completed_can_shift(self):
        a = np.zeros((100, 3))
        b = a + [.2, 0, 0]
        moved = a + [.009, 0, 0]
        above = np.eye(4)
        above[:3, 3] = [.2, 0, .36]
        grasp = above.copy()
        grasp[2, 3] = .19
        pending = [(2, above, grasp)]
        check_scene([a,b], [b,moved], (1,), pending)
        with self.assertRaises(ValueError):
            check_scene([a,b], [moved,b], (), pending)
        for bad in (a+[.02,0,0], a+[0,0,.009]):
            with self.assertRaises(ValueError):
                check_scene([a,b], [bad,b], (1,), pending)
        above[0,3] = .1
        grasp[0,3] = .1
        with self.assertRaises(ValueError):
            check_scene([a,b], [moved,b], (1,), pending)

    def test_hex_yaw_from_projected_edges(self):
        import cv2
        from grasp_planning import hex_axes
        image = np.full((200,200,3), 180, np.uint8)
        angles = np.deg2rad(np.arange(0,360,60)+21)
        corners = 100+40*np.column_stack([np.cos(angles),np.sin(angles)])
        cv2.fillConvexPoly(image, np.rint(corners).astype('i'), (10,10,10))
        pose = np.diag([1.,-1.,-1.,1.])
        pose[2,3] = .5
        k = np.array([[500.,0,100],[0,500.,100],[0,0,1]])
        axes = hex_axes(image,k,np.zeros(5),pose,np.zeros(3))
        np.testing.assert_allclose(axes, [9,69,129], atol=2)
        self.assertIsNone(hex_axes(image,k,np.zeros(5),pose,np.array([100,0,0])))


class SweepTest(unittest.TestCase):
    def test_direction_extension_and_height(self):
        from grasp_planning import sweep_clearance_mm as gap
        tip = np.array([600., 20., 30.])
        def check(point, yaw=0):
            return gap(np.array([point])+tip, tip, yaw)
        self.assertEqual(check([89, 0, 0]), 7)
        self.assertGreater(check([89, 0, 0], 90), 10)
        self.assertEqual(check([89, 0, 0], 180), 7)
        self.assertEqual(check([62, 0, -24]), 2)
        self.assertEqual(check([0, 30, 30]), 3)
        self.assertEqual(check([0, 89, 110]), 0)
        self.assertTrue(np.isinf(check([0, 0, -35])))
        with self.assertRaises(ValueError):
            check([np.nan, 0, 0])

    def test_live_neighbor_inside_margin_before_first_pick(self):
        target = np.zeros((50, 3))
        other = target + [.089, 0, 0]
        above, grasp = np.eye(4), np.eye(4)
        above[2, 3], grasp[2, 3] = .36, .19
        clouds = [target, other]
        pending = [(1, above, grasp)]
        with self.assertRaisesRegex(ValueError, '간섭'):
            check_scene(clouds, clouds, (), pending)
        grasp[:2, :2] = [[0, -1], [1, 0]]
        check_scene(clouds, clouds, (), pending)


class SpatialSurfaceTest(unittest.TestCase):
    def setUp(self):
        xy = np.indices((12, 12)).reshape(2, -1).T * .001
        self.base = np.column_stack((xy, np.zeros(len(xy))))
        noise = np.column_stack((xy[::15], np.arange(10)*.004 + .008))
        self.noisy = np.vstack((self.base, noise))

    def test_symmetric_filter_preserves_collision_points_and_raw_check(self):
        for saved, live in ((self.base, self.noisy), (self.noisy, self.base)):
            with self.assertRaisesRegex(ValueError, '표면 불일치'):
                check_scene([saved], [live])
            result = check_scene([saved], [live], filter_surface=True)
            self.assertIs(result[0], live)

    def test_dense_change_and_motion_still_rejected(self):
        changed = self.base.copy()
        changed[:24, 2] += .009
        with self.assertRaisesRegex(ValueError, '표면 불일치'):
            check_scene([self.base], [changed], filter_surface=True)
        with self.assertRaisesRegex(ValueError, '중심 이동'):
            check_scene([self.base], [self.base + [.006, 0, 0]], filter_surface=True)

    def test_sparse_data_kept(self):
        from pick_one import comparison_surface
        sparse = self.base * 10
        self.assertIs(comparison_surface(sparse), sparse)


class SurfaceRecheckTest(unittest.TestCase):
    @staticmethod
    def verify(shifts, delay_at=None):
        from unittest.mock import Mock
        from pick_one import verify_live
        camera, node = Mock(), Mock()
        node.get_clock().now().nanoseconds = 100
        cloud = np.zeros((100, 3))
        frames = []
        for shift in shifts:
            if shift == 'extra':
                repeated = np.vstack((cloud, cloud + [.2, 0, 0]))
                frames.append((repeated, [Mock(pixels=slice(100)), Mock(pixels=slice(100, None))]))
                continue
            if shift == 'missing':
                frames.append((cloud, []))
                continue
            observed = cloud.copy()
            observed[:10, 0] = shift
            frames.append((observed, [Mock(pixels=slice(None))]))

        def read():
            camera.stamp_ns += 2_100_000_000 if camera.read.call_count == delay_at else 1
            node.get_clock().now().nanoseconds = camera.stamp_ns
            return None, np.ones((3, 4), dtype=np.float32)

        camera.stamp_ns = 100
        camera.read.side_effect = read
        with patch('pick_one.workspace.load', return_value={}), patch('pick_one.segment', side_effect=frames):
            verify_live(camera, node, {'expected_count':1}, [cloud])
        return camera.read.call_count

    def test_surface_spike_resets_consecutive_count(self):
        self.assertEqual(self.verify([0, 0, .007, 0, 0, 0, 0]), 60)

    def test_transient_extra_cloud_resets_both_checks(self):
        self.assertEqual(self.verify([0, 0, 'extra', 0, 0, 0, 0]), 60)

    def test_transient_raw_count_requires_two_fresh_batches(self):
        self.assertEqual(self.verify([0, 'extra', 0, 0, 0, 0]), 45)

    def test_repeated_count_mismatch_stops(self):
        for measurements in (['extra', 'extra'], ['missing', 'missing'], [0, 'extra', 'extra']):
            with self.assertRaisesRegex(ValueError, '두 묶음 연속 불일치'):
                self.verify(measurements)

    def test_slow_batch_expires_and_restarts_both_checks(self):
        self.assertEqual(self.verify([0]*6, delay_at=20), 49)

    def test_persistent_surface_error_stops(self):
        with self.assertRaisesRegex(ValueError, '7.00 mm.*다시 스캔'):
            self.verify([.007]*6)

    def test_center_change_is_not_retried(self):
        with self.assertRaisesRegex(ValueError, '중심 이동'):
            self.verify([.060])

    def test_surface_spike_cannot_mask_other_motion(self):
        a = np.zeros((100, 3))
        b = a + [.2, 0, 0]
        spike = a.copy()
        spike[:10, 0] = .007
        with self.assertRaisesRegex(ValueError, '물체 2 중심 이동'):
            check_scene([a, b], [spike, b+[.009, 0, 0]])

    def test_recent_motion_is_not_hidden(self):
        with self.assertRaisesRegex(ValueError, '중심 이동'):
            self.verify([0, .060])

    def test_invalid_depth_majority_and_even_median(self):
        from pick_one import median_depth
        frames = np.zeros((15, 1, 4), dtype=np.float32)
        frames[:7, 0, 0] = .5
        frames[:8, 0, 1] = np.arange(1, 9)*.1
        frames[:8, 0, 2] = .5
        frames[8:, 0, 2] = .7
        frames[:4, 0, 3] = np.nan
        frames[4:8, 0, 3] = np.inf
        frames[8:, 0, 3] = .6
        np.testing.assert_allclose(median_depth(frames), [[0, .45, .5, 0]])
        with self.assertRaises(ValueError):
            median_depth(frames[:14])


class WorktableDepthTest(unittest.TestCase):
    def test_duplicate_stamp_and_raw_clearance(self):
        from unittest.mock import Mock
        from scanning import capture_worktable
        motion, camera = Mock(), Mock()
        motion.stop.is_set.return_value = False
        target = np.zeros(6)
        motion.feedback.at_rest.return_value = np.eye(4), target
        camera.stamp_ns = 1
        motion.node.get_clock.return_value.now.return_value.nanoseconds = 15
        stamps = iter([1, 1, *range(2, 16)])

        def read():
            camera.stamp_ns = next(stamps)
            return None, np.full((2, 2), camera.stamp_ns, dtype=np.float32)

        camera.read.side_effect = read
        camera.read_color.side_effect = lambda: (camera.stamp_ns, camera.stamp_ns)
        with patch('scanning.clearance', return_value=.3) as clear:
            _, depth, *_ = capture_worktable(camera, motion, 0, target, {}, .4)
        np.testing.assert_array_equal(depth, np.full((2, 2), 8.))
        self.assertEqual(clear.call_count, 3)
        self.assertEqual([c.args[0] for c in motion.feedback.at_rest.call_args_list], [1, 15])
