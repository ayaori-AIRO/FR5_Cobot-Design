"""Cross sections and optional RViz visualization. No robot commands."""
import argparse
from functools import partial
from grasp_planning import alternatives, pick_targets, require
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from reconstruction import latest, load_shapes, read_view

from tilt_geometry import COS, SIN, check_open_descent, candidates, evaluate, preview_shift


def dense_ends(layer, axial, transverse, center, side, top):
    """Locate both end faces in the interior strip, clear of the shoulders."""
    x = layer @ axial
    y = layer @ transverse - center
    ends = []
    for sign in (-1, 1):
        mask = (abs(y) < .4*side) & (sign*(x-top.mean()) > .35*np.ptp(top))
        u, v = x[mask], y[mask]
        if len(u) < 20:
            return None
        # Find the densest 4 mm interval without choosing a histogram origin.
        ordered = np.sort(u)
        counts = np.searchsorted(ordered, ordered+4, side='right') - np.arange(len(u))
        start = ordered[np.argmax(counts)]
        inside = (u >= start) & (u <= start+4)
        if inside.sum() < max(20, .5*len(u)) or np.ptp(v[inside]) < .3*side:
            return None
        ends.append(np.median(u[inside]))
    return np.array(ends)


def section(points, plane):
    """Estimate a flat-resting regular hex from three upper slices, in mm."""
    if len(points) < 150 or not np.isfinite(points).all():
        return None
    h = points[:, 2] - points[:, :2] @ plane[:2] - 1000*plane[2]
    roof = np.percentile(h, 97)
    if roof <= 0:
        return None
    drop = 1 - h/roof
    slices = [points[(drop >= a) & (drop < b), :2]
              for a, b in ((-.06, .08), (.14, .26), (.32, .46))]
    if min(map(len, slices)) < 45:
        return None
    angles = np.deg2rad(np.arange(180))
    axes = np.array([np.cos(angles), np.sin(angles)])
    bounds = np.array([np.percentile(layer @ axes, [3, 97], axis=0) for layer in slices])
    widths = bounds[:, 1]-bounds[:, 0]
    costs = widths.sum(0)
    yaw = int(np.argmin(costs + np.roll(costs, 90)))
    height = np.median(h[abs(drop) < .06])
    side = height/np.sqrt(3)
    for across in (yaw, yaw+90):
        along = (across+90) % 180
        a, b, c = widths[:, across]/side
        left, right = (bounds[2, :, across]-bounds[0, :, across])/side
        if not (.70 < a < 1.32 and a < b < c and 1.55 < c < 2.25 and c-a > .52
                and left < -.18 and right > .18):
            continue
        length = np.median(widths[:, along])
        centers = np.median(bounds.mean(axis=1), axis=0)
        short_roof = np.ptp(widths[:, along]) >= .36*side
        if short_roof:
            # A partial roof can shorten the visible span. Require agreement
            # at BOTH ends of the two deeper slices before using their axis.
            top, mid, low = bounds[:, :, along]
            if np.max(abs(mid-low)) > 3:
                # Sparse depth tails can move a percentile outside the face.
                # Require independent face evidence in BOTH slices.
                mid, low = (dense_ends(layer, axes[:, along], axes[:, across],
                                       centers[across], side, top) for layer in slices[1:])
                if mid is None or low is None:
                    continue
            ends = (mid+low)/2
            length = ends[1]-ends[0]
            if (np.max(abs(mid-low)) > 3 or not .75*length <= widths[0, along] < length
                    or top[0] < ends[0] or top[1] > ends[1]
                    or abs(top.mean()-ends.mean()) > 3):
                continue
            centers[along] = ends.mean()
        x = points[:, :2] @ axes[:, across] - centers[across]
        y = points[:, :2] @ axes[:, along] - centers[along]
        middle = abs(y) < min(15, length*.32)
        # Require actual upper slope samples on both sides of the middle section.
        residual = abs(h-height+np.sqrt(3)*np.maximum(abs(x)-side/2, 0))
        slope = middle & (drop > .1) & (drop < .48) & (residual < 5)
        if short_roof:
            # Check both shoulders along the prism, away from the end faces.
            bands = np.linspace(-.32*length, .32*length, 4)
            support = (drop > .1) & (drop < .48) & (residual < 5)
            if any(np.sum(support & (sign*x > side/2) & (y >= lo) & (y < hi)) < 10
                   for sign in (-1, 1) for lo, hi in zip(bands, bands[1:])):
                continue
        if min(np.sum(slope & (x*sign > 0)) for sign in (-1, 1)) >= 15:
            xy = axes[:, across]*centers[across] + axes[:, along]*centers[along]
            return along, height, length, np.column_stack(((1 if across >= 90 else -1)*x[middle], h[middle])), xy
    return None


def pad_profile():
    path = (Path(__file__).resolve().parents[2] / 'src/frcobot_ros2/fairino_description'
            / 'meshes/dh_ag95/visual/finger_pad.stl')
    vertices = np.asarray(o3d.io.read_triangle_mesh(str(path)).vertices)
    if not len(vertices):
        raise ValueError('AG95 패드 STL 누락')
    # Positive coordinates point outwards and towards the fingertip.
    return cv2.convexHull((vertices[:, [0, 2]]-[63.5, 128.76]).astype('f')).reshape(-1, 2)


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


def saved_grasp(folder, number, config, shapes, others, *, search=False):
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
    def choice(grasp, label):
        width, targets = pick_targets(dict(id=number, grasp=grasp), config, objects, shapes, front)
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
        yield label, row['grasp']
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


def review(folder, object_id, rviz, *, execution=False, batch=False):
    config = json.loads((folder/'workspace.json').read_text())
    plane = np.array(config['plane'])
    profile = pad_profile()
    shapes = load_shapes(folder)
    clouds = {i: xyz*1000 for i, xyz in enumerate(shapes, 1)}
    matches = {}
    for number, points in clouds.items():
        if object_id is not None and number != object_id:
            continue
        others = np.vstack([np.empty((0, 3)), *(p for i,p in clouds.items() if i != number)])
        saved = partial(saved_grasp, folder, number, config, shapes, others, search=batch or execution or rviz)
        data = section(points, plane)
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
