"""Stage 1: worktable registration and read-only object inspection."""
import time

import cv2
import rclpy

from camera import Camera
from segmentation import Tracker, segment
from visualization import Cloud, WINDOW, draw
import workspace


def run(node):
    camera = Camera(node)
    tracker = Tracker()
    corners = []
    samples = None
    config = cloud = None
    by_id = True
    initialized = False
    message = "Click four inner corners in order | S: record empty mat"
    last_frame = time.monotonic()

    def click(event, x, y, flags, userdata):
        if config or samples is not None:
            return
        if event == cv2.EVENT_LBUTTONDOWN and len(corners) < 4:
            corners.append([x, y])
        elif event == cv2.EVENT_RBUTTONDOWN and corners:
            corners.pop()

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, click)
    print("Worktable RGB 및 정렬 깊이 대기 중. 물체를 치우고 테이프 안쪽 네 모서리를 순서대로 클릭한 뒤 S를 누르세요.")
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.01)
            if cloud and not cloud.view.poll_events():
                break
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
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
                    message = "Recording empty mat..."
                else:
                    print("네 모서리를 모두 선택하세요.")
            if key in (ord("1"), ord("2")):
                by_id = key == ord("2")
            pair = camera.read()
            if pair is None and time.monotonic()-last_frame > 6:
                raise RuntimeError("Worktable RGB 및 정렬 깊이 수신 시간 초과. d435i.launch.py 상태를 확인하세요.")
            if pair is None:
                continue
            last_frame = time.monotonic()
            frame, depth = pair
            if not initialized:
                config = workspace.load(camera)
                if config:
                    corners[:] = config["corners"]
                initialized = True
            if samples is not None:
                samples.append(depth)
                if len(samples) == 15:
                    try:
                        config = workspace.register(camera, corners, samples)
                        workspace.save(config)
                        print(f"빈 매트 등록 완료. 물체를 올리세요. {workspace.CONFIG}", flush=True)
                    except ValueError as error:
                        print(error, flush=True)
                        message = "Registration failed | See terminal | S: retry"
                    samples = None
            objects = []
            if config:
                if cloud is None:
                    cloud = Cloud()
                points, objects = segment(camera, depth, config)
                tracker.assign(objects, last_frame)
                cloud.update(points, frame, objects, by_id)
                mode = "IDs" if by_id else "RGB"
                message = f"{len(objects)} objects | 3D: {mode} | 1 RGB / 2 IDs | R reset | Q quit"
            draw(frame, corners, objects, message)
    finally:
        if cloud:
            cloud.view.destroy_window()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    rclpy.init()
    node = rclpy.create_node("worktable_inspection")
    try:
        run(node)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
