"""Workspace registration and read-only object inspection."""
import argparse
import time

import cv2
import rclpy

from camera import Camera, DEPTH_FRAMES
from segmentation import Tracker, segment
from visualization import Cloud, WINDOW, draw
import workspace


def run(node, buffer=False, *, loading_box=False):
    if loading_box:
        inspect_area(node, Camera(node, "loading_box"), workspace.LOADING_CONFIG, "Loading Box")
    elif buffer:
        from buffer_area import BufferCamera, CONFIG
        camera = BufferCamera(node)
        try:
            inspect_area(node, camera, CONFIG, "Buffer")
        finally:
            camera.close()
    else:
        inspect_area(node, Camera(node), workspace.CONFIG, "Worktable")


def inspect_area(node, camera, path, area):
    window = WINDOW.replace("Worktable", area)
    tracker = Tracker()
    corners = []
    samples = None
    config = cloud = None
    by_id = True
    initialized = False
    message = "Click four inner corners in order | S: record empty surface"
    last_frame = time.monotonic()

    def click(event, x, y, flags, userdata):
        if config or samples is not None:
            return
        if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
            corners.append([x, y])
        elif event == cv2.EVENT_RBUTTONDOWN and corners:
            corners.pop()

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, click)
    print(f"{area} RGB 및 정렬 깊이 대기 중. 물체를 치우고 사용할 바닥 영역의 네 모서리를 순서대로 클릭한 뒤 S를 누르세요.")
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.01)
            if cloud and not cloud.view.poll_events():
                break
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("r"), ord("R")):
                config = None
                samples = None
                corners.clear()
                tracker = Tracker()
                message = "Select four corners again | S: save"
                if cloud:
                    cloud.view.destroy_window()
                    cloud = None
            if key in (ord("s"), ord("S")) and not config and samples is None:
                if len(corners) == 4:
                    samples = []
                    last_sample_ns = node.get_clock().now().nanoseconds
                    message = "Recording empty surface..."
                else:
                    print("네 모서리를 모두 선택하세요.")
            if key in (ord("1"), ord("2")):
                by_id = key == ord("2")
            pair = camera.read()
            if pair is None and time.monotonic()-last_frame > 6:
                reason = getattr(camera, "last_error", "d435i.launch.py 상태를 확인하세요.")
                raise RuntimeError(f"{area} 수신 시간 초과 | {reason}")
            if pair is None:
                continue
            last_frame = time.monotonic()
            frame, depth = pair
            if not initialized:
                config = workspace.load(camera, path)
                if config:
                    corners[:] = config["corners"]
                    print(f"{area} 저장 영역 불러옴 | R 재지정 | {path}", flush=True)
                initialized = True
            if samples is not None:
                if camera.stamp_ns <= last_sample_ns:
                    continue
                last_sample_ns = camera.stamp_ns
                samples.append(depth)
                message = f"Recording empty surface {len(samples)}/{DEPTH_FRAMES}"
                if len(samples) == DEPTH_FRAMES:
                    try:
                        config = workspace.register(camera, corners, samples)
                        workspace.save(config, path)
                        print(f"{area} 영역 등록 완료. 물체를 올리세요. {path}", flush=True)
                    except ValueError as error:
                        print(error, flush=True)
                        message = "Registration failed | See terminal | S: retry"
                    samples = None
            objects = []
            if config:
                if cloud is None:
                    cloud = Cloud(area, config)
                points, objects = segment(camera, depth, config)
                tracker.assign(objects, last_frame)
                cloud.update(points, frame, objects, by_id)
                mode = "IDs" if by_id else "RGB"
                message = f"Saved | {len(objects)} objects | 3D: {mode} | 1 RGB / 2 IDs | R reset | Q quit"
            draw(frame, corners, objects, message, window)
    finally:
        if cloud:
            cloud.view.destroy_window()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--loading-box", action="store_true", help="적재함 고정 카메라로 적재 영역 등록 및 확인")
    mode.add_argument("--buffer", action="store_true", help="저장된 버퍼 자세에서 손목 카메라로 영역 확인")
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    name = "loading_box" if args.loading_box else "buffer" if args.buffer else "worktable"
    node = rclpy.create_node(name + "_inspection")
    try:
        run(node, args.buffer, loading_box=args.loading_box)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
