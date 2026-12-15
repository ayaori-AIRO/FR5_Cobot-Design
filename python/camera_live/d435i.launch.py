"""Start the connected FR5 RGB-D cameras under their calibrated ROS names."""

import re
import sys
import time
import subprocess

from ament_index_python.packages import get_package_share_path
from launch import LaunchDescription
from launch.actions import ExecuteProcess, GroupAction, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource


CAMERAS = {
    "worktable": "263622079700",
    "wrist": "332322073999",
    "loading_box": "263622079687",
}


def start_cameras(context):
    devices = subprocess.check_output(["rs-enumerate-devices", "-s"], text=True, timeout=15)
    connected = set(re.findall(r"\b\d{12}\b", devices))
    running = subprocess.check_output(["ros2", "node", "list"], text=True, timeout=10).splitlines()
    driver = get_package_share_path("realsense2_camera") / "launch" / "rs_launch.py"
    actions = []
    active = []
    for name, serial in CAMERAS.items():
        if serial not in connected:
            actions.append(LogInfo(msg=f"{name} ({serial}) 미연결, 건너뜁니다."))
            continue
        active.append(name)
        if f"/camera/{name}" in running:
            actions.append(LogInfo(msg=f"{name} 실행 중, 기존 설정을 사용합니다."))
            continue

        options = {
            "camera_namespace": "camera",
            "camera_name": name,
            "serial_no": "_" + serial,
            "enable_depth": "true",
            "enable_color": "true",
            "align_depth.enable": "true",
            "pointcloud.enable": "true",
            "depth_module.depth_profile": "640x480x30",
            "rgb_camera.color_profile": "640x480x30",
        }
        # Isolate each driver's launch arguments from the other cameras.
        include = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(driver)), launch_arguments=options.items()
        )
        actions.append(LogInfo(msg=f"{name} ({serial}) 시작"))
        actions.append(GroupAction(actions=[include], scoped=True))
    # Run the short-lived subscriber separately so driver startup can proceed.
    actions.append(ExecuteProcess(
        cmd=[sys.executable, __file__, "--status", *active],
        name="camera_status", output="screen",
    ))
    return actions


def generate_launch_description():
    return LaunchDescription([OpaqueFunction(function=start_cameras)])


def report_status(active):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image, PointCloud2

    streams = {
        "RGB": (Image, "color/image_raw"),
        "정렬 깊이": (Image, "aligned_depth_to_color/image_raw"),
        "점군": (PointCloud2, "depth/color/points"),
    }
    received = {}

    def record(key, message):
        if message.width and message.height and len(message.data):
            received[key] = time.monotonic()

    if active:
        rclpy.init(args=[])
        node = rclpy.create_node("d435i_startup_status")
        try:
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            for name in active:
                for label, (kind, suffix) in streams.items():
                    node.create_subscription(
                        kind, f"/camera/{name}/{suffix}",
                        lambda msg, key=(name, label): record(key, msg), qos,
                    )
            start = time.monotonic()
            while rclpy.ok() and time.monotonic() - start < 12:
                rclpy.spin_once(node, timeout_sec=0.1)
                now = time.monotonic()
                if (now - start >= 3 and len(received) == len(active) * len(streams)
                        and min(received.values()) >= now - 2):
                    break
        finally:
            node.destroy_node()
            rclpy.try_shutdown()

    cutoff = time.monotonic() - 2
    lines = ["", "============ D435i 카메라 시작 결과 ============"]
    normal = 0
    for name, serial in CAMERAS.items():
        missing = [label for label in streams if received.get((name, label), -1) < cutoff]
        if name not in active:
            status = "미연결"
        elif len(missing) == len(streams):
            status = "수신 실패"
        elif missing:
            status = "일부 수신 | 미수신: " + ", ".join(missing)
        else:
            status = "정상"
            normal += 1
        lines.append(f"  {name:<11}  {serial}  [{status}]")
    lines.append(f"정상 {normal}/{len(CAMERAS)}대  (RGB · 정렬 깊이 · 점군)")
    lines.append("================================================")
    print("\n".join(lines), flush=True)


if __name__ == "__main__" and sys.argv[1:2] == ["--status"]:
    report_status(sys.argv[2:])
