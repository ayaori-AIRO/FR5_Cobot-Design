"""Offline discovery and display-only retry tests."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from rviz_preview import RvizPreview


def endpoint(gid, name='rviz'):
    return SimpleNamespace(node_name=name, endpoint_gid=[gid],
                           topic_type='moveit_msgs/msg/DisplayTrajectory')


class PreviewTest(unittest.TestCase):
    def setUp(self):
        self.node = Mock()
        self.stop = Mock()
        self.stop.is_set.return_value = False
        self.preview = RvizPreview(self.node, self.stop)
        self.pub = self.preview.pub
        self.pub.get_subscription_count.return_value = 1
        self.receivers = self.node.get_subscriptions_info_by_topic
        self.receivers.return_value = [endpoint(1)]

    def test_slow_start(self):
        self.pub.get_subscription_count.side_effect = [0, 0, 1, 1]
        self.preview.publish('preview')
        self.pub.publish.assert_called_once_with('preview')

    def test_recorder_alone_is_not_rviz(self):
        self.receivers.return_value = [endpoint(1, 'rosbag2_recorder')]
        with self.assertRaisesRegex(ValueError, 'display_planned_path'):
            self.preview.wait_connected(0)
        self.pub.publish.assert_not_called()

    def test_cancel_during_wait(self):
        self.pub.get_subscription_count.return_value = 0
        self.stop.wait.side_effect = lambda _: setattr(self.stop.is_set, 'return_value', True)
        with self.assertRaisesRegex(ValueError, '중단 요청'):
            self.preview.publish('preview')
        self.pub.publish.assert_not_called()

    def test_restart_resends_only_display(self):
        self.receivers.side_effect = [[endpoint(i)] for i in (1, 2, 2, 2)]
        self.preview.publish('preview')
        self.assertEqual([c.args for c in self.pub.publish.call_args_list], [('preview',)]*2)

    def test_repeated_loss_stops(self):
        self.receivers.side_effect = [[endpoint(1)], [], [endpoint(2)], []]
        with self.assertRaisesRegex(ValueError, '반복'):
            self.preview.publish('preview')
        self.assertEqual(self.pub.publish.call_count, 2)
