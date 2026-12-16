"""Validate partial, stationary-board wrist/loading-box runs before moving."""
import json
import numpy as np
from scipy.spatial.transform import Rotation


def check_board(previous, current):
    poses = np.stack(previous)
    centers = poses @ [.1225, .0875, 0., 1.]
    center = current @ [.1225, .0875, 0., 1.]
    mm = 1000*np.linalg.norm(center - np.median(centers, axis=0))
    mean = Rotation.from_matrix(poses[:, :3, :3]).mean()
    deg = np.rad2deg((mean.inv()*Rotation.from_matrix(current[:3, :3])).magnitude())
    if not (mm <= 5 and deg <= 1.5):
        raise ValueError(f'보정판 위치 불일치 {mm:.1f} mm / {deg:.2f}도 | 새로 촬영하세요.')


def load_partial(folder, anchor_path, anchor):
    path = folder / 'samples.jsonl'
    snapshot = folder / 'wrist_reference.json'
    if snapshot.exists():
        if json.loads(snapshot.read_text()) != anchor:
            raise ValueError('손목 보정값이 변경되었습니다.')
    elif anchor_path.stat().st_mtime_ns > path.stat().st_mtime_ns:
        raise ValueError('이전 촬영 이후 손목 보정 파일이 갱신되었습니다.')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not 0 < len(rows) < 24:
        raise ValueError('미완료된 1~23개 샘플이 필요합니다.')
    for row in rows:
        if (row['parent'] != 'fairino_flange' or row['corners'] != 24
                or row['loading_box_corners'] != 24
                or abs(row['stamp_ns'] - row['loading_box_stamp_ns']) > 50_000_000
                or not (0 <= row['rms_px'] < 1.5 and 0 <= row['loading_box_rms_px'] < 1.5)):
            raise ValueError('이전 샘플의 프레임·코너·동기화·재투영 오차 확인 실패')
        joints = np.asarray(row['joints_rad'], float)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError('이전 관절각 오류')
        for key in ('base_T_wrist', 'color_T_board', 'loading_box_T_board'):
            t = np.asarray(row[key], float)
            if (t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1])
                    or not np.allclose(t[:3,:3].T @ t[:3,:3], np.eye(3), atol=1e-5)
                    or np.linalg.det(t[:3,:3]) < 0):
                raise ValueError(f'이전 샘플 변환 오류 | {key}')
    return rows


def resume_targets(rows, current, automatic_targets):
    saved = np.array([r['joints_rad'] for r in rows], float)
    center = saved[0]
    limits = np.deg2rad([.3, .3, .3, .3, 6.3, 7.3])
    if np.any(abs(np.vstack((saved, current))-center) > limits):
        raise ValueError('이전 촬영 관절 범위 이탈 | 새로 촬영하세요.')
    route = center + .5*(automatic_targets(center)-center)
    # Keep the original sweep bounds even if interrupted at a wrist extreme.
    nearest = np.argmin(np.linalg.norm(route-current, axis=1))
    ordered = np.roll(route, -nearest, axis=0)
    used = np.vstack((saved, current))
    remaining = [q for q in ordered if np.min(np.max(abs(used-q), axis=1)) > .01]
    return center, np.vstack([current, *remaining])
