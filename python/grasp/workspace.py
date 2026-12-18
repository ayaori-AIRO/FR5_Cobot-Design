"""Register the mat and its four inner corners in base_link (metres)."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

CONFIG = Path(__file__).resolve().parent / "config/workspace.json"


LOADING_CONFIG = CONFIG.with_name("loading_box_workspace.json")


def register(camera, corners, depths):
    polygon = np.int32(corners)
    if len(polygon) != 4 or not cv2.isContourConvex(polygon) or cv2.contourArea(polygon) < 1000:
        raise ValueError("사용할 영역의 네 모서리를 둘레 순서대로 선택하세요.")
    mask = cv2.fillConvexPoly(np.zeros(depths[0].shape, np.uint8), polygon, 1).astype(bool)
    samples = np.stack([z[mask] for z in depths])
    valid = (samples > 0).mean(axis=0) >= .7
    if valid.mean() < .65:
        raise ValueError("영역 내 유효 깊이가 부족합니다.")
    good = samples[:, valid]
    z = np.nanmedian(np.where(good > 0, good, np.nan), axis=0)
    points = camera.origin + camera.rays[mask][valid] * z[:, None]
    design = np.column_stack((points[:, :2], np.ones(len(points))))
    keep = np.abs(points[:, 2] - np.median(points[:, 2])) < .025
    for _ in range(3):
        if keep.mean() < .85:
            raise ValueError("바닥 위 물체를 치우고 다시 측정하세요.")
        plane = np.linalg.lstsq(design[keep], points[keep, 2], rcond=None)[0]
        residual = points[:, 2] - design @ plane
        keep = np.abs(residual) < .010
    if keep.mean() < .90 or np.linalg.norm(plane[:2]) > .15:
        raise ValueError("바닥 평면 측정 실패. 영역과 보정값을 확인하세요.")
    raised = np.zeros(mask.shape, np.uint8)
    valid_mask = mask.copy()
    valid_mask[mask] = valid
    raised[valid_mask] = residual > .015
    _, _, stats, _ = cv2.connectedComponentsWithStats(raised)
    if np.any(stats[1:, cv2.CC_STAT_AREA] > 60):
        raise ValueError("등록 영역에 돌출부가 있습니다. 영역을 비운 뒤 S를 누르세요.")
    normal = np.array([-plane[0], -plane[1], 1.])
    rays = camera.rays[polygon[:, 1], polygon[:, 0]]
    distances = (plane[2] - camera.origin @ normal) / (rays @ normal)
    if not np.all((distances > .08) & (distances < 3)):
        raise ValueError("네 모서리의 깊이를 확인하세요.")
    vertices = camera.origin + rays * distances[:, None]
    return dict(camera=camera.signature, corners=polygon.tolist(), plane=plane.tolist(),
                vertices_m=vertices.tolist())


def save(data, path=None):
    path = path or CONFIG
    path.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, indent=2)
    Path(stream.name).replace(path)


def load(camera, path=None):
    path = path or CONFIG
    if path.exists():
        data = json.loads(path.read_text())
        if data.get("camera") == camera.signature:
            return data
        print("보정값 또는 영상 설정 변경. 영역을 다시 지정하세요.")
    return None
