#!/usr/bin/env python3
"""최대 세 대의 D435i의 컬러 영상을 한 창에 표시합니다."""

import cv2
import numpy as np
import time
from pathlib import Path
import subprocess
import sys


# RealSense serials in display order: wrist, worktable, loading box.
CAMERA_SERIALS = {
    "332322073999": "wrist",
    "263622079700": "worktable",
    "263622079687": "loading_box",
}


def find_rgb_devices():
    # Linux exposes the ASIC serial on the USB parent, unlike rs_launch.py.
    result = subprocess.run(["rs-enumerate-devices"], capture_output=True, text=True, timeout=10)
    devices = {}
    serial = None
    for line in result.stdout.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "Serial Number":
            serial = value.strip()
        elif key.strip() == "Asic Serial Number" and serial in CAMERA_SERIALS:
            devices[value.strip()] = serial
            serial = None

    rgb = {}
    for node in Path("/sys/class/video4linux").glob("video*"):
        try:
            interface = (node / "device").resolve()
            if not (interface / "interface").read_text().strip().endswith(" RGB"):
                continue
            asic = (interface.parent / "serial").read_text().strip()
            if asic in devices and (node / "index").read_text().strip() == "0":
                rgb[devices[asic]] = f"/dev/{node.name}"
        except OSError:
            continue
    if not rgb and result.returncode:
        sys.exit("RealSense 조회 실패: " + result.stderr.strip())
    return rgb


def main():
    try:
        devices = find_rgb_devices()
    except (OSError, subprocess.TimeoutExpired) as error:
        sys.exit(f"rs-enumerate-devices 실행 실패: {error}")
    captures = {}
    frames = {}
    node = None
    title = "D435i Live"

    def update(name, image):
        if name not in frames:
            print(f"{name} 영상 수신", flush=True)
        frames[name] = (time.monotonic(), cv2.resize(image, (640, 480)))

    def receive(name, msg):
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        image = np.ndarray((msg.height, msg.width, 3), np.uint8, msg.data,
                           strides=(msg.step, 3, 1))
        if msg.encoding == "rgb8":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        update(name, image)

    try:
        try:
            import rclpy
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import Image
        except ImportError:
            print("USB 직접 연결 모드. ROS 영상 사용 시 source /opt/ros/humble/setup.bash")
        else:
            rclpy.init()
            node = rclpy.create_node("d435i_live_view")
            for name in CAMERA_SERIALS.values():
                node.create_subscription(Image, f"/camera/{name}/color/image_raw",
                                         lambda msg, key=name: receive(key, msg),
                                         qos_profile_sensor_data)
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.05)

        for serial, name in CAMERA_SERIALS.items():
            if name in frames or serial not in devices:
                continue
            camera = cv2.VideoCapture(devices[serial], cv2.CAP_V4L2)
            if camera.isOpened():
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                captures[name] = camera
            else:
                camera.release()
                print(f"{name} USB 연결 실패 ({serial})")

        shown = False
        while node is None or rclpy.ok():
            if node is not None:
                for _ in CAMERA_SERIALS:
                    rclpy.spin_once(node, timeout_sec=.003)
            for name, camera in list(captures.items()):
                ok, image = camera.read()
                if ok:
                    update(name, image)
                else:
                    camera.release()
                    del captures[name]
            now = time.monotonic()
            images = [frames[name][1] for name in CAMERA_SERIALS.values()
                      if name in frames and now - frames[name][0] < 2]
            if not images:
                sys.exit("수신 가능한 D435i 영상이 없습니다.")
            if not shown:
                cv2.namedWindow(title, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(title, 560 * len(images), 420)
                shown = True
            cv2.imshow(title, np.hstack(images))
            if cv2.waitKey(1) in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        for camera in captures.values():
            camera.release()
        cv2.destroyAllWindows()
        if node is not None:
            node.destroy_node()
            rclpy.try_shutdown()


if __name__ == "__main__":
    main()
