"""Screen end-face grasp for a horizontal hex prism. Dimensions in mm."""
import cv2
import numpy as np

from tilt_geometry import (ARM, MARGIN, MIN_OVERLAP, OPEN_ANGLE, PAD_LENGTH,
                           PAD_OFFSET, PIVOT, clearance, parts)


def pad_sweep(local, length, bottom, q):
    opened = PIVOT-PAD_OFFSET+ARM*np.cos(OPEN_ANGLE)
    x, y, z = local.T
    pad = list(parts(0))[2]
    half = np.max(abs(pad[:,1]))
    thickness = np.ptp(pad[:,0])
    open_bottom = bottom+ARM*(np.sin(OPEN_ANGLE+q)-np.sin(OPEN_ANGLE))
    # Check actual target returns in the open pads' sweep, then closing sweep.
    band = abs(y) <= half
    hit = band & (abs(x) >= opened) & (abs(x) <= opened+thickness) & (z >= open_bottom)
    for angle in np.linspace(0, q, 51):
        inner = PIVOT-PAD_OFFSET+ARM*np.cos(OPEN_ANGLE+angle)
        low = bottom+ARM*(np.sin(OPEN_ANGLE+q)-np.sin(OPEN_ANGLE+angle))
        hit |= (band & (abs(x) > length/2+3) & (abs(x) >= inner)
                & (abs(x) <= inner+thickness) & (z >= low) & (z <= low+PAD_LENGTH))
    return band, hit, open_bottom, half, thickness


def pad_tip_reach(q):
    # 128.76 mm is the pad centre offset, not its proximal edge.
    return 128.76+ARM*np.sin(OPEN_ANGLE+q)+PAD_LENGTH/2


def check_end_target(points, goal, length, q):
    """Recheck the pad sweep in the target flange frame, with the pad tip at z=0."""
    local = (points-goal[:3, 3]*1000) @ goal[:3, :3]
    local[:, 2] = pad_tip_reach(q)-local[:, 2]
    _, hits, *_ = pad_sweep(local, length, 0., q)
    if hits.any():
        raise ValueError(f'끝면 파지 중단 | 패드 경로와 관측점 {hits.sum()}개 중첩')


def end_plan(data, plane, points, others, output):
    yaw, height, length, _, xy = data
    opened = PIVOT-PAD_OFFSET+ARM*np.cos(OPEN_ANGLE)
    room = opened-length/2
    if room < MARGIN:
        print(f'끝면 파지 제외 | 한쪽 개방 여유 {room:.1f} mm, 기준 {MARGIN:.1f} mm')
        return []
    q = np.arccos((length/2-PIVOT+PAD_OFFSET)/ARM)-OPEN_ANGLE
    if not 0 < q <= .93:
        print('끝면 파지 제외 | AG95 개도 범위 밖')
        return []
    # Allow the fingers to extend even if they close past the estimated ends.
    extension = ARM*(1-np.sin(OPEN_ANGLE+q))
    bottom = max(height/2-PAD_LENGTH/2, MARGIN+2+extension)
    overlap = min(height-bottom, PAD_LENGTH)
    if overlap < MIN_OVERLAP:
        print(f'끝면 파지 제외 | 예상 겹침 {overlap:.1f} mm')
        return []
    a = np.deg2rad(yaw)
    normal = np.r_[-plane[:2], 1.]
    normal /= np.linalg.norm(normal)
    jaw = np.array([np.cos(a), np.sin(a), 0.])
    jaw -= normal*(normal@jaw)
    jaw /= np.linalg.norm(jaw)
    base = np.r_[xy, xy@plane[:2]+plane[2]*1000]
    reach = pad_tip_reach(q)
    goal = np.eye(4)
    goal[:3,:3] = np.column_stack((jaw, np.cross(-normal, jaw), -normal))
    goal[:3,3] = (base+normal*(bottom+reach))/1000
    above = goal.copy()
    above[:3,3] += .11*normal
    local = (points-base) @ np.column_stack((jaw, np.cross(normal, jaw), normal))
    x, y, z = local.T
    band, hit, open_bottom, half, thickness = pad_sweep(local, length, bottom, q)
    support = [np.sum(band & (abs(s*x-length/2) <= 3) & (z >= bottom)
                      & (z <= bottom+PAD_LENGTH)) for s in (-1, 1)]
    checks = [clearance(goal+t*(above-goal), plane, others, list(parts(0)))
              for t in np.linspace(0, 1, 56)]
    checks.extend(clearance(goal, plane, others, list(parts(v))) for v in np.linspace(0,.93,81))
    floor, gap = np.min(checks, axis=0)
    print(f'끝면 수직 파지 검토 | 장축 {yaw}° | 폭 {length:.1f} mm | 개방 여유 한쪽 {room:.1f} mm')
    print(f'예상 겹침 {overlap:.1f} mm | 바닥 {floor:.1f} mm | 주변 {gap:.1f} mm | '
          f'양 끝 근접점 {support[0]}/{support[1]} | 패드 경로 중첩 {hit.sum()}점')
    descent = hit & (abs(x) >= opened) & (z >= open_bottom)
    print(f'대상 물체 점군 | 열린 패드 하강 {descent.sum()}점 | 닫을 때만 {(hit & ~descent).sum()}점')
    reasons = []
    if min(floor,gap) < MARGIN:
        reasons.append('바닥 또는 주변 여유 부족')
    if min(support) < 15:
        reasons.append('양 끝면 관측 부족')
    if hit.any():
        reasons.append(f'패드 경로와 관측점 {hit.sum()}개 중첩')
    ok = not reasons
    draw(output, local, band, hit, length, height, bottom, opened, open_bottom, half, thickness, ok)
    print(output)
    if not ok:
        print('끝면 경로 보류 | ' + ', '.join(reasons))
        return []
    return [(gap, 0, above, goal, q, others)]


def draw(output, local, band, hit, length, height, bottom, opened, low, half, thickness, ok):
    img = np.full((540, 1440, 3), (32,26,22), np.uint8)
    white, blue, gold, red = (235,235,235), (235,205,75), (55,190,255), (60,70,255)
    def label(text, pos, color=white):
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, .66, color, 1, cv2.LINE_AA)
    label('AG95   /   END FACES     |     %.1f mm span     /     %.1f mm height' % (length,height), (24,34))
    label('GEOMETRY OK' if ok else 'REVIEW REQUIRED', (1160,34), gold if ok else red)
    scale = min(4.1, 315/max(76,np.max(abs(local[:,:2]))), 320/max(height,bottom+PAD_LENGTH))
    for i, title in enumerate(('SIDE   /   jaw axis vs height','TOP   /   jaw axis vs lateral offset')):
        label(title, (30+720*i,78))
        cx, cy = 360+720*i, 285 if i else 445
        def uv(x,y):
            return round(cx+x*scale), round(cy-y*scale)
        if not i:
            cv2.line(img,uv(-76,0),uv(76,0),white,1)
        for mask,color in ((~band,(98,86,75)),(band,white),(hit,red)):
            for x,y,z in local[mask]:
                cv2.circle(img,uv(x,y if i else z),3 if color==red else 1,color,-1)
        for s in (-1,1):
            for w,b,color in ((opened,low,blue),(length/2,bottom,gold)):
                cv2.rectangle(img,uv(s*w,-half if i else b),
                              uv(s*(w+thickness),half if i else b+PAD_LENGTH),color,2)
    label('Open pads', (40,505),blue)
    label('Estimated contact', (300,505),gold)
    label('Observed points inside pad sweep (>3 mm beyond ends)', (660,505),red)
    if not cv2.imwrite(str(output),img):
        raise OSError(output)
