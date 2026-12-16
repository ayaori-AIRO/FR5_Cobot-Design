#!/usr/bin/env python3
"""Display live detections for the 15 designs in label_stickers.pdf.

Requires OpenCV with GUI support, NumPy, and Poppler's pdftoppm.
"""

import argparse
from contextlib import closing
import time
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np


DEFAULT_PDF = Path(__file__).resolve().parents[2] / "images" / "label_stickers.pdf"
DEFAULT_CAMERA = "worktable"
ESCAPE_KEYS = (27, 0x01000000, 0xFF1B)
WINDOW = "Label Camera Live"
LABEL_SIZE = 64
TEMPLATE_DPI = 144
GROUPS = ("Normal", "Heavy", "Fragile")
GROUP_COLORS = ((235, 180, 50), (65, 210, 245), (100, 110, 255))
LABEL_IDS = tuple(f"{group[0]}{row}" for group in GROUPS for row in range(1, 6))
SQUARE = np.float32(
    [[0, 0], [LABEL_SIZE - 1, 0], [LABEL_SIZE - 1, LABEL_SIZE - 1], [0, LABEL_SIZE - 1]]
)
KERNEL = np.ones((3, 3), dtype=np.uint8)
WIDE_KERNEL = np.ones((5, 5), dtype=np.uint8)


@dataclass(frozen=True)
class Detection:
    label_id: str
    group: int
    quad: np.ndarray
    similarity: float

    @property
    def center(self):
        return self.quad.mean(axis=0)


def pdf_labels(pdf):
    """Take the middle copy of each row from the 35 mm A4 sticker layout."""
    pixels_per_mm = TEMPLATE_DPI / 25.4
    x = round(90 * pixels_per_mm)
    size = round(35 * pixels_per_mm)
    for page_number in range(1, 4):
        page = str(page_number)
        try:
            rendered = subprocess.run(
                ["pdftoppm", "-f", page, "-l", page, "-r", str(TEMPLATE_DPI), "-png", str(pdf)],
                capture_output=True,
                check=True,
                timeout=12,
            )
        except FileNotFoundError as error:
            raise RuntimeError("PDF 렌더링에 pdftoppm(poppler-utils)이 필요합니다.") from error
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"PDF의 {page}페이지를 렌더링하지 못했습니다.") from error
        pixels = np.frombuffer(rendered.stdout, dtype=np.uint8)
        image = cv2.imdecode(pixels, cv2.IMREAD_COLOR) if pixels.size else None
        if image is None or image.shape[0] < round(270 * pixels_per_mm):
            raise RuntimeError(f"PDF의 {page}페이지에서 A4 라벨 배치를 찾지 못했습니다.")
        for row in range(5):
            y = round((39 + 49 * row) * pixels_per_mm)
            stamp = image[y:y + size, x:x + size]
            if stamp.shape[:2] != (size, size):
                raise RuntimeError("PDF에서 예상한 크기의 라벨을 찾지 못했습니다.")
            artwork = np.uint8(stamp.min(axis=2) < 150)
            left, top, width, height = cv2.boundingRect(artwork)
            if min(width, height) < size * 0.7:
                raise RuntimeError(f"PDF의 {page}페이지 {row + 1}번째 라벨을 찾지 못했습니다.")
            crop = stamp[top:top + height, left:left + width]
            yield cv2.resize(crop, (LABEL_SIZE, LABEL_SIZE), interpolation=cv2.INTER_AREA)


def features(patch):
    # Leave out the rounded corners and normalize the icon's brightness and contrast.
    inner = patch[5:-5, 5:-5]
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    grid = cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA)
    shape = cv2.GaussianBlur(grid, (3, 3), 0.55).astype(np.float32).ravel()
    shape -= shape.mean()
    contrast = float(np.linalg.norm(shape))
    if contrast < 8 * np.sqrt(shape.size):
        return None
    lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB)
    chroma = np.float32(cv2.mean(lab)[1:3])
    return shape / contrast, chroma


def classifier_inputs(shapes, colors):
    chroma = (np.asarray(colors, dtype=np.float32) - 128) / 80
    return np.hstack((np.asarray(shapes, dtype=np.float32), chroma))


def train_classifier(labels):
    """Train a verifier on rotated, skewed and relit PDF designs."""
    random = np.random.default_rng(621)
    center = ((LABEL_SIZE - 1) / 2,) * 2
    shapes, colors, responses = [], [], []
    for label_id, label in enumerate(labels):
        for angle in (0, 90, 180, 270):
            for _ in range(20):
                transform = cv2.getRotationMatrix2D(center, angle + random.uniform(-12, 12), random.uniform(0.88, 1.12))
                shear = random.uniform(-0.14, 0.14)
                transform[0, 1] += shear
                transform[0, 2] -= shear * center[1]
                transform[:, 2] += random.uniform(-3, 3, size=2)
                patch = cv2.warpAffine(label, transform, (LABEL_SIZE, LABEL_SIZE), borderMode=cv2.BORDER_REPLICATE)
                gain = random.uniform(0.78, 1.12) * random.uniform(0.9, 1.1, size=3)
                patch = np.uint8(np.clip(patch * gain + random.uniform(-10, 12), 0, 255))
                if random.random() < 0.3:
                    patch = cv2.GaussianBlur(patch, (3, 3), 0.7)
                feature = features(patch)
                if feature is None:
                    continue
                shape, color = feature
                shapes.append(shape)
                colors.append(color)
                responses.append(label_id)

    classifier = cv2.ml.SVM_create()
    classifier.setType(cv2.ml.SVM_C_SVC)
    classifier.setKernel(cv2.ml.SVM_RBF)
    classifier.setC(8)
    classifier.setGamma(1.8)
    if not classifier.train(classifier_inputs(shapes, colors), cv2.ml.ROW_SAMPLE, np.int32(responses)):
        raise RuntimeError("PDF 도안으로 라벨 확인용 분류기를 학습하지 못했습니다.")
    return classifier


def white_balance(frame):
    # Estimate the camera's color cast from bright, near-neutral surfaces.
    sample = frame[::8, ::8].reshape(-1, 3).astype(np.float32)
    luma = sample @ np.float32([0.114, 0.587, 0.299])
    spread = sample.max(axis=1) - sample.min(axis=1)
    neutral = sample[(luma >= np.percentile(luma, 75)) & (spread < 0.5 * sample.max(axis=1))]
    if len(neutral) < 24:
        return frame
    white = np.maximum(np.median(neutral, axis=0), 1)
    gains = np.clip(white[1] / white, 0.65, 1.7)
    levels = np.arange(256, dtype=np.float32)[:, None] * gains
    table = levels.clip(0, 255).astype(np.uint8).reshape(1, 256, 3)
    return cv2.LUT(frame, table)


def refine_corners(quad, contour, area):
    """Extend the straight portions of the rounded outline to true corners."""
    first, second, _, fourth = quad
    axes = np.stack((second - first, fourth - first))
    scales = np.square(axes).sum(axis=1)
    u, v = ((contour[:, 0, :] - first) @ (axes / scales[:, None]).T).T
    middle_u = (u > 0.2) & (u < 0.8)
    middle_v = (v > 0.2) & (v < 0.8)
    edges = (
        middle_u & (v < 0.3),
        middle_v & (u > 0.7),
        middle_u & (v > 0.7),
        middle_v & (u < 0.3),
    )

    lines = []
    for filter_mask in edges:
        points = contour[filter_mask]
        if len(points) < 4:
            return quad
        vx, vy, x, y = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01).ravel().tolist()
        # Express the fitted line as a*x + b*y = c.
        lines.append((-vy, vx, y * vx - x * vy))

    corners = []
    for index, (a, b, c) in enumerate(lines):
        prev_a, prev_b, prev_c = lines[index - 1]
        determinant = prev_a * b - prev_b * a
        if abs(determinant) < 0.25:
            return quad
        corners.append(((prev_c * b - prev_b * c) / determinant, (prev_a * c - prev_c * a) / determinant))
    refined = np.float32(corners)
    if not cv2.isContourConvex(refined) or not 0.88 * area < cv2.contourArea(refined) < 1.34 * area:
        return quad
    return refined


def contour_rectangles(mask, min_size, min_fill):
    min_area = min_size ** 2 * 0.65
    max_area = mask.size * 0.32
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if not min_area <= area <= max_area:
            continue
        rectangle = cv2.minAreaRect(contour)
        short, long = sorted(rectangle[1])
        if short < 0.75 * min_size or long > 3.4 * short or area < min_fill * short * long:
            continue
        yield contour, area, rectangle


def hull_corners(contour, area, rectangle):
    # Extend a rounded convex outline to its four outer corners.
    if not hasattr(cv2, "approxPolyN"):
        return refine_corners(cv2.boxPoints(rectangle), contour, area)
    hull = cv2.convexHull(contour)
    if len(hull) < 4:
        return None
    quad = cv2.approxPolyN(hull, 4).reshape(4, 2).astype(np.float32)
    if not cv2.isContourConvex(quad) or cv2.contourArea(quad) > 1.45 * area:
        return None
    offset = quad - quad.mean(axis=0)
    return quad[np.argsort(np.arctan2(offset[:, 1], offset[:, 0]))]


def perspective_quads(mask, min_size):
    """Keep the actual four corners of skewed stickers instead of fitting a box."""
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if not min_size**2 * .65 <= area <= mask.size * .32:
            continue
        hull = cv2.convexHull(contour, clockwise=False)
        polygon = cv2.approxPolyDP(hull, .03 * cv2.arcLength(hull, True), True)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue
        quad = polygon.reshape(4, 2).astype(np.float32)
        edges = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
        if edges.min() < .75 * min_size or edges.max() > 3.4 * edges.min():
            continue
        if .7 * cv2.contourArea(quad) < area < 1.25 * cv2.contourArea(quad):
            yield quad


def candidate_quads(frame, min_size, *, wrist=False):
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 6)
    thin_border = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 51, 4)
    masks = (
        (dark, KERNEL),
        (thin_border, WIDE_KERNEL),
        (cv2.inRange(saturation, 65, 255), KERNEL),
        (cv2.Canny(gray, 35, 105), KERNEL),
    )
    seen = set()
    for mask, kernel in masks:
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        for contour, area, rectangle in contour_rectangles(closed, min_size, 0.72):
            (x, y), (width, height), angle = rectangle
            short, long = sorted((width, height))
            # Several masks can outline the same sticker within a few pixels.
            key = (round(x / 3), round(y / 3), round(short / 3), round(long / 3), round(angle / 10) % 9)
            if key in seen:
                continue
            seen.add(key)
            yield refine_corners(cv2.boxPoints(rectangle), contour, area)

    hue_low = cv2.inRange(hsv, (0, 88, 55), (16, 255, 255))
    hue_high = cv2.inRange(hsv, (164, 88, 55), (179, 255, 255))
    red = cv2.morphologyEx(cv2.bitwise_or(hue_low, hue_high), cv2.MORPH_CLOSE, KERNEL)
    for contour, area, rectangle in contour_rectangles(red, min_size, 0.63):
        yield refine_corners(cv2.boxPoints(rectangle), contour, area)

    # Preserve narrow gaps between white stickers and the surrounding work surface.
    bright = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 51, -10)
    if wrist:
        # A white sticker touching a lighter background can merge with it in
        # the adaptive mask. Also look for its bright paper boundary directly.
        raw_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        local = cv2.adaptiveThreshold(raw_gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 51, -10)
        yield from perspective_quads(local, min_size)
        yield from perspective_quads(cv2.inRange(raw_gray, 181, 255), min_size)
    weak_edges = cv2.Canny(gray, 15, 45)
    for mask, fill in ((bright, 0.62), (weak_edges, 0.59)):
        for contour, area, rectangle in contour_rectangles(mask, min_size, fill):
            quad = hull_corners(contour, area, rectangle)
            if quad is not None:
                yield quad


def overlaps(first, second):
    area = min(cv2.contourArea(first), cv2.contourArea(second))
    overlap, _ = cv2.intersectConvexConvex(first, second)
    return overlap > 0.62 * area


class LabelDetector:
    def __init__(self, pdf, min_size=17, min_score=0.70):
        self.min_size = min_size
        self.min_score = min_score
        shapes, colors = [], []
        scales = (0.90, 1.0, 1.10)
        self.variants = 4 * len(scales)
        center = ((LABEL_SIZE - 1) / 2,) * 2
        labels = list(pdf_labels(pdf))
        for label in labels:
            for angle in (0, 90, 180, 270):
                for scale in scales:
                    transform = cv2.getRotationMatrix2D(center, angle, scale)
                    patch = cv2.warpAffine(label, transform, (LABEL_SIZE, LABEL_SIZE), borderMode=cv2.BORDER_REPLICATE)
                    feature = features(patch)
                    if feature is None:
                        raise RuntimeError("PDF의 라벨 도안에서 비교에 필요한 명암을 찾지 못했습니다.")
                    shape, color = feature
                    shapes.append(shape)
                    colors.append(color)
        self.shapes = np.asarray(shapes, dtype=np.float32)
        self.colors = np.asarray(colors, dtype=np.float32)
        self.classifier = train_classifier(labels)

    def detect(self, frame, *, wrist=False):
        balanced = white_balance(frame)
        quads, shapes, colors = [], [], []
        for quad in candidate_quads(balanced, self.min_size, wrist=wrist):
            transform = cv2.getPerspectiveTransform(quad, SQUARE)
            patch = cv2.warpPerspective(balanced, transform, (LABEL_SIZE, LABEL_SIZE), borderMode=cv2.BORDER_REPLICATE)
            feature = features(patch)
            if feature is None:
                continue
            shape, color = feature
            quads.append(quad)
            shapes.append(shape)
            colors.append(color)
        if not quads:
            return []

        shapes = np.asarray(shapes)
        colors = np.asarray(colors)
        correlation = cv2.gemm(shapes, self.shapes, 1, None, 0, flags=cv2.GEMM_2_T)
        color_distance = np.abs(colors[:, None, :] - self.colors).sum(axis=2)
        color_similarity = 1 - np.minimum(color_distance / 100, 1)
        scores = 0.88 * correlation + 0.12 * color_similarity
        scores = scores.reshape(-1, len(LABEL_IDS), self.variants).max(axis=2)
        best = scores.argmax(axis=1)
        similarity = scores[np.arange(len(scores)), best]
        runner_up = np.partition(scores, -2, axis=1)[:, -2]
        accepted_match = (similarity >= self.min_score) & (similarity - runner_up >= 0.04)
        uncertain = np.flatnonzero(accepted_match & (similarity < 0.82))
        if uncertain.size:
            _, predictions = self.classifier.predict(classifier_inputs(shapes[uncertain], colors[uncertain]))
            accepted_match[uncertain] = predictions.ravel() == best[uncertain]

        detections = [
            Detection(LABEL_IDS[best[i]], best[i] // 5, quads[i], float(similarity[i]))
            for i in np.flatnonzero(accepted_match)
        ]

        accepted = []
        for detection in sorted(detections, key=lambda item: item.similarity, reverse=True):
            if not any(overlaps(detection.quad, item.quad) for item in accepted):
                accepted.append(detection)
        return accepted


def draw_labels(frame, detections):
    result = frame.copy()
    for item in detections:
        color = GROUP_COLORS[item.group]
        outline = np.rint(item.quad).astype(np.int32)
        cv2.polylines(result, [outline], True, color, 2, cv2.LINE_AA)
        cv2.circle(result, tuple(np.rint(item.center).astype(int)), 2, color, -1, cv2.LINE_AA)
        x = int(np.clip(outline[:, 0].min(), 0, result.shape[1] - 27))
        y = max(17, int(outline[:, 1].min()))
        cv2.rectangle(result, (x, y - 17), (x + 26, y), color, -1)
        cv2.putText(result, item.label_id, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (10, 16, 22), 1, cv2.LINE_AA)
    return result


def window_open():
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def worktable_frames():
    try:
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import Image
    except ImportError:
        return

    rclpy.init()
    node = rclpy.create_node("worktable_label_camera")
    latest = None

    def receive(msg):
        nonlocal latest
        latest = msg

    try:
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(Image, "/camera/worktable/color/image_raw", receive, qos)
        deadline = time.monotonic() + 2
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.05)
            if latest is None:
                if time.monotonic() >= deadline:
                    return
                continue
            msg, latest = latest, None
            if msg.encoding not in ("rgb8", "bgr8"):
                raise RuntimeError(f"지원하지 않는 영상 형식: {msg.encoding}")
            image = np.ndarray((msg.height, msg.width, 3), np.uint8, msg.data,
                               strides=(msg.step, 3, 1))
            yield cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else image
            deadline = time.monotonic() + 2
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def camera_frames(source):
    if source == DEFAULT_CAMERA:
        yield from worktable_frames()
        from d435i_view import CAMERA_SERIALS, find_rgb_devices

        serial = next(key for key, name in CAMERA_SERIALS.items() if name == source)
        try:
            source = find_rgb_devices().get(serial)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("RealSense 장치 조회 시간 초과") from error
        if not source:
            raise RuntimeError(f"물체 작업대 카메라({serial})의 ROS 영상 또는 USB 연결을 확인하세요.")
        print(f"worktable USB {serial} | {source}", flush=True)


    device = int(source) if source.isdecimal() else source
    camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"{source} 카메라를 열 수 없습니다. 컬러 장치 번호와 사용 중인 앱을 확인하세요.")
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError(f"{source} 카메라에서 프레임을 읽지 못했습니다.")

            yield frame
    finally:
        camera.release()


def run_camera(detector, source):
    with closing(camera_frames(source)) as frames:
        first_frame = True
        for frame in frames:
            detections = detector.detect(frame)
            if first_frame:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
                height, width = frame.shape[:2]
                scale = min(1.0, 1400 / width, 850 / height)
                cv2.resizeWindow(WINDOW, round(width * scale), round(height * scale))
                print(f"READY {source} | {width}x{height} | {len(detections)} labels", flush=True)
                first_frame = False

            cv2.imshow(WINDOW, draw_labels(frame, detections))
            if cv2.waitKeyEx(1) in (ord("q"), ord("Q"), *ESCAPE_KEYS) or not window_open():
                break



def main():
    parser = argparse.ArgumentParser(description="카메라 영상에서 IC-PBL 라벨 15종을 검출합니다.")
    parser.add_argument("--camera", default=DEFAULT_CAMERA, help="worktable (기본값), 컬러 카메라 장치 경로 또는 번호")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="기준 라벨 PDF 경로")
    args = parser.parse_args()

    cv2.setNumThreads(2)
    try:
        detector = LabelDetector(args.pdf.expanduser().resolve())
        run_camera(detector, args.camera)
    except (RuntimeError, OSError, cv2.error) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
