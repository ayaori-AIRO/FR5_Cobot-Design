"""Per-pixel empty-tray reference for the far edge of the loading platform."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

REFERENCE = Path(__file__).with_name('config') / 'loading_floor_edge.json'
EDGE_MM = 8.
TOL_MM = 3.


def signature(config):
    keys = ('camera', 'plane', 'corners', 'vertices_m')
    data = json.dumps({key: config[key] for key in keys}, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()


def edge_distance(xy, config):
    # Corners 0 and 3 lie on the far edge of the calibrated loading area.
    a, b = np.asarray(config['vertices_m'])[[0, 3], :2]
    edge = b - a
    return abs((xy - a) @ np.array([-edge[1], edge[0]])) * 1000 / np.linalg.norm(edge)


def build_reference(config, rays, origin, depths):
    """Offline calibration from five independent 15-frame empty-tray medians."""
    plane = np.array(config['plane'])
    normal = np.r_[-plane[:2], 1.]
    dot = rays @ normal
    target = plane[2] - origin @ normal
    xy = origin[:2] + rays[:, :, :2] * (target / dot)[:, :, None]
    band = edge_distance(xy, config) <= EDGE_MM
    band &= cv2.fillConvexPoly(np.zeros(band.shape, np.uint8), np.int32(config["corners"]), 1).astype(bool)
    if depths.shape != (5, *band.shape):
        raise ValueError('빈 적재함 깊이 중앙값 5세트 필요')
    values = (depths[:, band] * dot[band] - target) * 1000
    valid = (depths[:, band] > 0) & np.isfinite(values)
    # Never learn positive returns, persistent holes or large drop-offs.
    med = np.median(np.where(valid, values, np.inf), axis=0)
    stable = (np.sum(valid & (abs(values-med) <= TOL_MM), axis=0) >= 4)
    keep = stable & (med >= -30) & (med <= -8)
    ref = np.zeros(band.shape, dtype=np.int16)
    ref[band] = np.where(keep, np.rint(med*10), 0).astype(np.int16)
    rows = {}
    for y in np.flatnonzero(ref.any(axis=1)):
        x = np.flatnonzero(ref[y])
        rows[str(y)] = [int(x[0]), ref[y,x[0]:x[-1]+1].tolist()]
    return dict(signature=signature(config), rows_tenths_mm=rows)


@lru_cache(maxsize=1)
def load_reference(key, shape):
    if not REFERENCE.is_file():
        return None
    data = json.loads(REFERENCE.read_text())
    if data['signature'] != key:
        return None
    ref = np.zeros(shape)
    for y, (x, values) in data['rows_tenths_mm'].items():
        ref[int(y), x:x+len(values)] = np.asarray(values) / 10
    return ref


def matching_edge(config, mask, floor, delta, valid):
    ref = load_reference(signature(config), mask.shape)
    if ref is None:
        return np.zeros(len(delta), dtype=bool)
    baseline = ref[mask]
    return (valid & (delta <= -.010) & (delta >= -.030)
            & (edge_distance(floor[:, :2], config) <= EDGE_MM)
            & (baseline <= -8) & (baseline >= -30)
            & (abs(delta*1000 - baseline) <= TOL_MM))
