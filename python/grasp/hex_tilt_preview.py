"""Cross sections and optional RViz visualization. No robot commands."""
import argparse
from functools import partial
from grasp_planning import alternatives, face_grasps, pick_targets, require
import json
from pathlib import Path

import cv2
import numpy as np

from reconstruction import latest, load_shapes, read_view, saved_obstacles

from tilt_geometry import (COS, SIN, check_open_descent, candidates, evaluate, preview_shift,
                           dense_ends, section, pad_profile)


def draw(section_data, profile, output):
    yaw, height, length, points, _ = section_data
    gap, _ = evaluate(height, profile)
    # Illustrative geometric offset only. It is not a validated clearance limit.
    shift = preview_shift(height, profile)
    side = height/np.sqrt(3)
    r = height/2
    canvas = np.full((610, 1440, 3), (38, 31, 25), np.uint8)

    def text(line, x, y, scale=.65):
        cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (235, 236, 230), 1, cv2.LINE_AA)

    text(f'AG95   /   -30 deg tilt    |    axis {yaw} deg    |    flats {height:.1f} mm    |    length ~{length:.0f} mm', 30, 36, .8)
    for col, offset in enumerate((0., shift)):
        center = np.array([360+720*col, 490])
        scale = min(5., 360/(height+20))
        def pix(xz):
            return np.rint(center + np.asarray(xz)*[scale, -scale]).astype(np.int32)
        text('Face & pad centers aligned' if not col else f'Pads shifted {offset:.1f} mm along faces', col*720+40, 83)
        cv2.line(canvas, pix([-65, 0]), pix([65, 0]), (160, 160, 160), 2)
        poly = np.array([[side, r], [side/2, height], [-side/2, height],
                         [-side, r], [-side/2, 0], [side/2, 0]])
        cv2.polylines(canvas, [pix(poly)], True, (42, 190, 255), 2, cv2.LINE_AA)
        for point in pix(points):
            cv2.circle(canvas, point, 1, (200, 195, 168), -1)
        normal, up = np.array([COS, -SIN]), np.array([SIN, COS])
        for sign in (-1, 1):
            pad = ([0, r] + sign*(r+profile[:, :1])*normal + (offset-profile[:, 1:])*up)
            cv2.fillConvexPoly(canvas, pix(pad), (218, 152, 61), cv2.LINE_AA)
        clearance, overlap = evaluate(height, profile, offset)
        text(f'Min pad gap {clearance:+.1f} mm   |   overlap ~{overlap:.1f} mm', col*720+40, 540)
    text('Dots: observed depth    /    Gold: fitted section    /    Blue: pads at contact    /    Offline only', 30, 588)
    if not cv2.imwrite(str(output), canvas):
        raise OSError(output)
    print(f'장축 {yaw}°, 대향면 거리 {height:.1f} mm, 길이 약 {length:.1f} mm')
    print(f'면 중앙 정렬 최소 간격 {gap:+.1f} mm | 비교용 이동 {shift:.1f} mm, 예상 겹침 {overlap:.1f} mm')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', nargs='?', type=Path)
    parser.add_argument('--rviz', action='store_true', help='저장 자세에서 MoveIt 경로 표시만 수행')
    parser.add_argument('--id', type=int, help='검토할 물체 번호')
    args = parser.parse_args()
    review(args.folder or latest(), args.id, args.rviz)


def saved_grasp(folder, number, config, shapes, others, *, search=False, extra=()):
    """Use the exact same saved ID, TCP, yaw and width as a normal single pick."""
    path = folder/'grasp_points.json'
    if not path.is_file():
        raise ValueError('grasp_points.json 누락. reconstruction.py로 다시 복원하세요.')
    data = json.loads(path.read_text())
    rows = data['objects']
    require(data['frame'] == 'base_link' and sorted(row['id'] for row in rows)
            == list(range(1, len(shapes)+1)), '복원 파지점 좌표계 또는 물체 번호 불일치')
    row = next(row for row in rows if row['id'] == number)
    require(row.get('grasp'), f'물체 {number}의 복원 파지점 없음')
    _, objects, *_ = read_view(folder, 'worktable', config)
    require(len(objects) == len(shapes), '작업대와 복원 물체 수 불일치')
    with np.load(folder/'front.npz') as frame:
        front = frame['base_T_flange']
    require(front.shape == (4, 4) and np.isfinite(front).all(), '정면 스캔 자세 오류')
    scene = shapes + ([extra] if len(extra) else [])
    def choice(grasp, label):
        width, targets = pick_targets(dict(id=number, grasp=grasp), config, objects, scene, front)
        above, goal = targets[:2]
        check_open_descent(shapes[number-1]*1000, goal)
        depth = grasp['top_center_mm'][2] - grasp['tip_center_mm'][2]
        print(f"물체 {number} | {label} | 닫힘축 {grasp['closing_yaw_deg']}° | 파지 깊이 {depth:.1f} mm")
        angle = .93*(1-width/95)
        return ((None, 0, above, goal, angle, others), width)

    label = 'reconstruction.py 저장 파지점'
    if not search:
        return [choice(row['grasp'], label)]

    def options():
        report = json.loads((folder/'reconstruction.json').read_text())
        spec = next((o.get('spec') for o in report['objects'] if o['id']==number),None)
        saved = row['grasp']
        depth = round(saved['top_center_mm'][2]-saved['tip_center_mm'][2])
        for g in face_grasps(spec,shapes[number-1]*1000,others,np.asarray(config['plane']),depth):
            if g == saved:
                yield label,saved
                saved = None
            else:
                yield '도형 대향면 정렬',g
        if saved is not None:
            yield label, saved
        yield from alternatives(row['grasp'], shapes[number-1]*1000, others, np.asarray(config['plane']))

    def checked():
        for name, grasp in options():
            try:
                result = choice(grasp, name)
            except ValueError as exc:
                print(f'{name} 제외 | {exc}')
                continue
            yield result

    return checked()


def ranked_choices(data, tilted, saved, planning):
    primary = [(choice, float(data[1])) for choice in tilted]
    if primary and not planning:
        return primary

    def backup():
        print('경사 후보 없음 또는 경로 계획 불가 | 동일 물체의 복원 파지점 검토')
        return saved()

    if not primary:
        return backup()

    def in_order():
        yield from primary
        yield from backup()

    return in_order()


def review(folder, object_id, rviz, *, execution=False, batch=False, allow_missing=False):
    config = json.loads((folder/'workspace.json').read_text())
    plane = np.array(config['plane'])
    profile = pad_profile()
    shapes = load_shapes(folder)
    clouds = {i: xyz*1000 for i, xyz in enumerate(shapes, 1)}
    extra = saved_obstacles(folder)*1000
    report = json.loads((folder/'reconstruction.json').read_text())
    specs = {row['id']:row.get('spec') for row in report['objects']}
    matches = {}
    for number, points in clouds.items():
        if object_id is not None and number != object_id:
            continue
        others = np.vstack([extra, *(p for i,p in clouds.items() if i != number)])
        load_saved = partial(saved_grasp, folder, number, config, shapes, others, search=batch or execution or rviz, extra=extra/1000)
        def saved(load=load_saved, index=number):
            try:
                return load()
            except ValueError as exc:
                if not allow_missing or str(exc) != f'물체 {index}의 복원 파지점 없음':
                    raise
                return []
        data = section(points, plane, spec=specs.get(number))
        if data is None:
            if batch:
                print(f'물체 {number} | 일반 수직 파지')
                matches[number] = saved()
            else:
                print(f'물체 {number} | 누운 정육각기둥 근거 부족')
            continue
        output = folder/f'object_{number:02}_tilt_preview.png'
        print(output)
        draw(data, profile, output)
        tilted = candidates(data, plane, others, profile)
        matches[number] = ranked_choices(data, tilted, saved, rviz or execution or batch)
    if rviz:
        if len(matches) != 1:
            raise ValueError('누운 육각기둥 하나를 --id로 선택하세요.')
        from tilt_rviz import preview
        chosen = next(iter(matches))
        preview(folder, matches[chosen], plane, clouds[chosen])
    return plane, clouds, matches


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(str(exc))
