"""Wait for RViz discovery and retry display messages only."""
import time
from threading import Event

from moveit_msgs.msg import DisplayTrajectory

TOPIC = '/display_planned_path'


class RvizPreview:
    def __init__(self, node, stop=None):
        self.node = node
        self.stop = stop if stop is not None else Event()
        self.pub = node.create_publisher(DisplayTrajectory, TOPIC, 1)

    def _receivers(self):
        if not self.pub.get_subscription_count():
            return set()
        # A recorder or ros2 topic echo alone cannot show an operator the path.
        return {bytes(info.endpoint_gid) for info in self.node.get_subscriptions_info_by_topic(TOPIC)
                if info.node_name.startswith('rviz') and info.topic_type == 'moveit_msgs/msg/DisplayTrajectory'}

    def _check_stop(self):
        if self.stop.is_set():
            raise ValueError('중단 요청')

    def wait_connected(self, timeout=15.):
        deadline = time.monotonic()+timeout
        waiting = False
        while True:
            self._check_stop()
            receivers = self._receivers()
            if receivers:
                if waiting:
                    print('RViz 경로 표시 연결 확인 | 계속 진행', flush=True)
                return receivers
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise ValueError(f'RViz 연결 시간 초과 ({timeout:g}초) | MotionPlanning → Planned Path → '
                                 f'Trajectory Topic에서 {TOPIC} 구독을 확인하세요.')
            if not waiting:
                print(f'RViz 경로 연결 대기 중 | 최대 {timeout:g}초 자동 재확인', flush=True)
                waiting = True
            self.stop.wait(min(.1, remaining))

    def publish(self, display):
        for attempt in range(2):
            receivers = self.wait_connected()
            self._check_stop()
            self.pub.publish(display)
            self.stop.wait(.2)
            self._check_stop()
            if receivers & self._receivers():
                return
            if not attempt:
                print('RViz 연결 변경 | 복구 후 경로 미리보기만 재전송 1/1', flush=True)
        raise ValueError('RViz 경로 전송 중 연결이 반복해서 끊겼습니다. 경로 표시를 확인하세요.')
