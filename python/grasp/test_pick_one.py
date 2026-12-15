"""Exercise sequencing without connecting to ROS or hardware."""
import unittest
from unittest.mock import patch

import numpy as np

from pick_one import check_scene, perform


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
        for pos in (100, 0, 20):
            with self.assertRaises(ValueError):
                self.simulate(pos)
            self.assertNotIn(2, self.events)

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
        self.assertEqual(self.guard.call_count, 2)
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
        check_scene([a,b], [b,moved], (1,), [above])
        with self.assertRaises(ValueError):
            check_scene([a,b], [moved,b], (), [above])
        for bad in (a+[.02,0,0], a+[0,0,.009]):
            with self.assertRaises(ValueError):
                check_scene([a,b], [bad,b], (1,), [above])
        above[0,3] = .1
        with self.assertRaises(ValueError):
            check_scene([a,b], [moved,b], (1,), [above])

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
