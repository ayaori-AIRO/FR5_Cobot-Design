#!/usr/bin/env python3
"""두 D435i의 컬러 영상을 한 창에 표시합니다."""

import os
from pathlib import Path
import sys


CAMERA_SERIALS = ("318443060380", "261643061505")  # 왼쪽, 오른쪽


def find_rgb_devices():
    devices = {}
    for node in Path("/sys/class/video4linux").glob("video*"):
        interface = (node / "device").resolve()
        label = interface / "interface"
        if not label.exists() or not label.read_text().strip().endswith(" RGB"):
            continue
        if (node / "index").read_text().strip() == "0":
            serial = (interface.parent / "serial").read_text().strip()
            devices[serial] = f"/dev/{node.name}"
    return devices


def main():
    devices = find_rgb_devices()
    pipeline = [
        "gst-launch-1.0", "compositor", "name=mix", "sink_1::xpos=640",
        "!", "videoconvert", "!", "ximagesink", "sync=false",
    ]
    for side, serial in enumerate(CAMERA_SERIALS):
        if serial not in devices:
            sys.exit(f"D435i 컬러 카메라를 찾을 수 없습니다 (시리얼 {serial}).")
        pipeline.extend([
            "v4l2src", f"device={devices[serial]}",
            "!", "video/x-raw,format=YUY2,width=640,height=480,framerate=30/1",
            "!", "queue", "!", f"mix.sink_{side}",
        ])
    try:
        os.execvp(pipeline[0], pipeline)
    except FileNotFoundError:
        sys.exit("GStreamer 실행 파일 gst-launch-1.0을 찾을 수 없습니다.")


if __name__ == "__main__":
    main()
