from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder
from moveit_configs_utils.launches import generate_rsp_launch


def generate_launch_description():
    moveit_config = MoveItConfigsBuilder("fairino5_v6_robot", package_name="fairino5_v6_moveit2_config").to_moveit_configs()
    launch = generate_rsp_launch(moveit_config)
    launch.add_action(Node(package="fairino5_v6_moveit2_config", executable="ag95_feedback", output="screen"))
    launch.add_action(Node(package="fairino5_v6_moveit2_config", executable="wrist_cloud_display", output="screen"))
    return launch
