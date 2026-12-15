"""Separate raised surfaces on a 3 mm base-frame grid."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Object:
    pixels: tuple
    center: np.ndarray
    size: np.ndarray
    height: float
    number: int = 0


class Tracker:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1

    def assign(self, objects, now):
        self.tracks = {key: value for key, value in self.tracks.items() if now-value[1] < 2}
        keys = list(self.tracks)
        if keys and objects:
            previous = np.array([self.tracks[key][0] for key in keys])
            current = np.array([obj.center for obj in objects])
            distance = np.linalg.norm(previous[:, None] - current, axis=2)
            for row, col in zip(*linear_sum_assignment(distance)):
                if distance[row, col] < .035:
                    objects[col].number = keys[row]
        for obj in objects:
            if not obj.number:
                obj.number = self.next_id
                self.next_id += 1
            self.tracks[obj.number] = (obj.center, now)


def segment(camera, depth, config):
    plane = np.array(config["plane"])
    vertices = np.array(config["vertices_m"])[:, :2]
    points = camera.origin + camera.rays * depth[:, :, None]
    heights = points[:, :, 2] - points[:, :, :2] @ plane[:2] - plane[2]
    selected = (depth > 0) & (heights > .015)
    # Keep the vertical prism above the tape, even when a top projects outside it.
    winding = np.sign(cv2.contourArea(vertices.astype(np.float32), oriented=True))
    for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
        dx, dy = end - start
        selected &= winding * (dx*(points[:, :, 1]-start[1]) - dy*(points[:, :, 0]-start[0])) >= 0
    rows, cols = np.nonzero(selected)
    if not rows.size:
        return points, []
    xy = points[rows, cols, :2]
    cells = np.floor((xy-xy.min(axis=0))/.003).astype(int) + 3
    grid = np.zeros(tuple(cells.max(axis=0)+4), np.uint8)
    grid[tuple(cells.T)] = 1
    closed = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    ids = labels[tuple(cells.T)]
    objects = []
    for label in np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= 20):
        if label == 0:
            continue
        mask = ids == label
        if mask.sum() < 60:
            continue
        pixels = (rows[mask], cols[mask])
        h = heights[pixels]
        height = np.percentile(h, 97)
        top = points[pixels][h >= height-.009]
        if len(top) < 20:
            continue
        center_xy, size, _ = cv2.minAreaRect(top[:, :2].astype(np.float32))
        if min(size) < .010:
            continue
        center = np.array([*center_xy, np.median(top[:, 2])])
        objects.append(Object(pixels, center, np.sort(size), height))
    return points, objects
