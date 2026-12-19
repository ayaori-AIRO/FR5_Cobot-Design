"""Evidence for rejected tray candidates. Never authorizes a placement."""
from time import time_ns
import json

import cv2
import numpy as np

from loading_collision import Solid, SolidIndex, check_camera_path, check_opening
from placement_pose import height, mask


def readings(points, plane, hull, z):
    levels = height(points, plane)
    eligible = levels > z+6 if z else abs(levels) >= 1e-6
    indices = np.flatnonzero(eligible & mask(points, hull, 10))
    hits = points[indices]
    # Positive outside, negative inside. Half-plane padding at corners can
    # accept distances above 10 mm, so retain the original test for selection.
    distances = [-cv2.pointPolygonTest(hull, (float(x),float(y)), True) for x,y in hits[:,:2]]
    return dict(count=len(hits), inside_count=int(mask(hits, hull).sum()) if len(hits) else 0,
                point_indices=indices.tolist(), signed_distance_mm=distances,
                unknown_count=int(mask(points[~eligible], hull).sum()) if not z else 0)


class ClearanceReview:
    def __init__(self, folder, scene, capture):
        self.folder = folder
        self.scene = scene
        self.capture = capture
        self.snapshots = None

    def compare(self, goal, hull, above, drop, solids):
        if self.snapshots is None:
            print('적재함 외곽 10 mm 검사 기록 | 새 깊이 15장씩 두 번 확인', flush=True)
            first, second = self.capture(), self.capture()
            self.snapshots = [self.scene.obstacles, first, second]
            self.filename = f"clearance_{goal['id']}_{time_ns()}.npz"
            np.savez_compressed(self.folder/self.filename, plane=self.scene.plane,
                                initial=self.snapshots[0], repeat1=first, repeat2=second,
                                **{f'solid_{s.number}': s.xyz for s in solids})
        samples = [readings(p, self.scene.plane, hull, goal['z']) for p in self.snapshots]
        body = Solid(goal, self.scene.plane)
        overlaps = [int(s.number) for s in solids if s.intersects(body.xyz)]
        camera = None
        try:
            check_camera_path(above, drop, solids)
        except ValueError as exc:
            camera = str(exc)
        return dict(file=self.filename, hull_mm=hull.tolist(), samples=samples,
                    solid_overlap_ids=overlaps, camera_descent_error=camera,
                    above=above.tolist(), drop=drop.tolist())


def review_opening(log):
    """Replay all 95 jaw positions offline, without extending the pre-pick wait."""
    archive = None
    with log.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            info = row.get('clearance_10mm')
            if not info:
                continue
            if archive != info['file']:
                archive = info['file']
                with np.load(log.parent/archive) as data:
                    solids = SolidIndex(Solid.from_vertices(int(key[6:]),data[key])
                                        for key in data.files if key.startswith('solid_'))
            error = None
            try:
                check_opening('배치 개방', np.asarray(info['drop']), solids)
            except ValueError as exc:
                error = str(exc)
            yield dict(id=row['id'], center_mm=row['center_mm'], yaw_deg=row['yaw_deg'],
                       z_mm=row['z_mm'], opening_error=error, overlap=info['solid_overlap_ids'],
                       camera_error=info['camera_descent_error'],
                       counts=[r['count'] for r in info['samples']])


if __name__ == '__main__':
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description='적재함 10 mm 탈락 후보의 개방 간섭 재검사')
    parser.add_argument('log', type=Path)
    for result in review_opening(parser.parse_args().log):
        print(json.dumps(result, ensure_ascii=False))
