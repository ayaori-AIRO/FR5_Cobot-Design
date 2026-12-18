"""Millimetre geometry. Planning never sends a robot command."""
from itertools import permutations
from pathlib import Path
import json
import math

import cv2
import numpy as np

DEFAULT_TARGET = 22
SIZES = dict(B1=(70,45,40), B2=(80,42,45), B3=(72,58,55), B4=(66,66,70),
             B5=(76,56,45), B6=(60,60,110), C1=(50,80), C2=(64,60),
             C3=(72,110), C4=(80,45), HEX1=(52,70), HEX2=(62,50), HEX3=(69,90))
ROOT = Path(__file__).resolve().parent
BOX = '적재함'
BUFFER = '버퍼'


def boundary(config):
    return np.float32(config['vertices_m'])[:, :2]*1000


def rotation(yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return np.array([[c, s], [-s, c]])


def orientations(code):
    size = SIZES[code]
    if code.startswith('B'):
        return list(dict.fromkeys((min(x,y), max(x,y), h) for x,y,h in permutations(size)))
    d, length = size
    return [(d, d, length)] if code.startswith('C') else [
        (2*d/math.sqrt(3), d, length), (length, 2*d/math.sqrt(3), d)]


def footprint(code, pose=0, contact=False):
    w, d, _ = orientations(code)[pose]
    if code.startswith('C') or (code.startswith('HEX') and not pose):
        n = 48 if code.startswith('C') else 6
        a = np.arange(n)*2*np.pi/n
        return np.float32(np.column_stack((np.cos(a), np.sin(a)))*w/2)
    if contact and code.startswith('HEX'):
        d /= 2
    return np.float32([[-w,-d], [w,-d], [w,d], [-w,d]])/2


def lying_profile(xy, z, top):
    """Check both shoulders against known hex sizes when the roof is eroded."""
    rect = cv2.minAreaRect(np.float32(xy))
    for yaw in (rect[2], rect[2]+90):
        R = rotation(yaw)
        local = xy@R.T
        lo,hi = np.percentile(local,[1,99],axis=0)
        center = (hi+lo)/2
        along,across = (local-center).T
        for key,(d,length) in ((k,v) for k,v in SIZES.items() if k.startswith('HEX')):
            error = np.linalg.norm(np.r_[hi-lo-[length,2*d/math.sqrt(3)],top-d])
            if error>8:
                continue
            roof = z[(abs(across)<d*.16) & (abs(along)<.34*length)]
            if len(roof)<40 or abs(np.median(roof)-d)>4:
                continue
            # Each half of each sloping face must match at two distances
            # from the axis. A rectangular envelope alone is ambiguous.
            def matches(side, end, radius):
                x = side*across
                use = ((abs(x/d-radius)<.04) & (end*along>0) & (end*along<length*.32))
                expected = d-np.sqrt(3)*(x[use]-d/(2*np.sqrt(3)))
                return (use.sum()>=10 and np.median(abs(z[use]-expected))<5
                        and np.median(z[use]) < np.median(roof)-.10*d)
            if all(matches(s,e,r) for s in (-1,1) for e in (-1,1) for r in (.39,.47)):
                return dict(shape=key,pose=1,yaw=float(yaw),center=(center@R).tolist(),
                            height=round(top,1),error=round(float(error),2),method='shoulders')


def fit(points, plane):
    """Fit the measured envelope, including the hidden support plane and visible side walls."""
    pts = np.asarray(points, float)
    if len(pts) < 80 or not np.isfinite(pts).all():
        raise ValueError('규격 매칭에 필요한 점군 부족')
    xy = pts[:, :2]
    z = pts[:, 2]-xy@plane[:2]-1000*plane[2]
    top = float(np.percentile(z, 96))
    mid = xy[(z > top*.18) & (z < top*.81)]
    from tilt_geometry import section
    hexagon = section(pts, np.asarray(plane))
    if hexagon is not None:
        yaw, flats, length, _, center = hexagon
        candidates = sorted((np.linalg.norm([flats-d, length-h]), code)
                            for code,(d,h) in ((k,v) for k,v in SIZES.items() if k.startswith('HEX')))
        error, code = candidates[0]
        if error <= 9:
            return dict(shape=code, pose=1, yaw=int(yaw), center=center.tolist(),
                        height=round(top,1), error=round(float(error),2), method='section')
    profile = lying_profile(xy,z,top)
    if profile:
        return profile
    trials = []
    for yaw in range(0,180,3):
        R = rotation(yaw)
        local = xy@R.T
        low, high = np.percentile(local, [1,99], axis=0)
        center = (high+low)/2
        x, y = high-low
        for code in SIZES:
            if code.startswith('C') and yaw:
                continue
            for pose, (w,d,h) in enumerate(orientations(code)):
                err = np.abs([x-w, y-d, top-h])
                if max(err) > 16:
                    continue
                if code.startswith('HEX') and pose:
                    # A box with similar dimensions must not pass as a flat-resting hexagon.
                    continue
                contour = footprint(code, pose)
                edge = 0.
                if len(mid) > 40 and not (pose and code.startswith('HEX')):
                    sample = mid[::max(1,len(mid)//96)]@R.T-center
                    edge = np.median([abs(cv2.pointPolygonTest(contour, tuple(p), True)) for p in sample])
                score = float(np.linalg.norm(err)+edge)
                trials.append((score,code,pose,yaw,center@R))
    if not trials:
        return dict(shape='unknown', height=round(top,1))
    score,code,pose,yaw,center = min(trials, key=lambda v:v[0])
    # Axis-aligned extents alone can tie a cylinder with a similarly sized
    # box. Compare the change in width with rotation, independent of bias
    # in the absolute depth scale. Require a well sampled side wall too.
    close = {t[1][0] for t in trials if t[0]-score < .7}
    evidence = {}
    if close == {'B', 'C'} and score <= 11 and len(mid) >= 180:
        angles = np.deg2rad(np.arange(0,180,10))
        axes = np.array([np.cos(angles),np.sin(angles)])
        widths = np.ptp(np.percentile(xy@axes,[1,99],axis=0),axis=0)
        walls = np.ptp(np.percentile(mid@axes,[1,99],axis=0),axis=0)
        if (np.ptp(widths) <= .06*np.median(widths)
                and np.ptp(walls) <= .08*np.median(walls)
                and abs(np.median(walls)-np.median(widths)) <= 4):
            def rescore(trial):
                value,key,index,angle,origin = trial
                if key.startswith('B'):
                    expected = np.ptp(footprint(key,index)@rotation(angle)@axes,axis=0)
                    value += float(np.median(abs((widths-widths.mean())-(expected-expected.mean()))))
                return value,key,index,angle,origin
            trials = [rescore(t) for t in trials]
            score,code,pose,yaw,center = min(trials, key=lambda v:v[0])
            evidence = dict(method='angular_width', width_range_mm=[
                round(float(widths.min()),2),round(float(widths.max()),2)])
    other = min((t[0] for t in trials if t[1]!=code), default=100.)
    return dict(shape=code if score <= 11 and other-score >= .7 else 'unknown',
                candidate=code, pose=pose, yaw=yaw, center=center.tolist(),
                height=round(top,1), error=round(score,2), separation=round(other-score,2), **evidence)


def inside(poly, xy, margin=0):
    return cv2.pointPolygonTest(np.float32(poly), tuple(map(float, xy)), True) >= margin


def area(poly):
    return cv2.contourArea(np.float32(poly))


def overlap(a,b):
    return cv2.intersectConvexConvex(np.float32(a), np.float32(b))[0]


def outline(item, contact=False):
    return np.float32(footprint(item['shape'], item['pose'], contact) @ rotation(item['yaw']) + item['center'])


def support_ok(base, supports):
    patches = []
    for top in supports:
        size, poly = cv2.intersectConvexConvex(np.float32(base), np.float32(top))
        if size > 0:
            patches.append(poly)
    if not patches or sum(area(p) for p in patches) < .80*area(base):
        return False
    # Equal-level supports must be disjoint, so areas cannot double-count.
    return inside(cv2.convexHull(np.vstack(patches)), np.mean(base, axis=0), 3.)


def choices(item, region, placed, *, buffer=False, fixed=False, gap=4.):
    """Enumerate ground positions and coplanar support centres, in base XY."""
    code, label = item['shape'], item['code']
    if code not in SIZES or (not buffer and label[:1] not in ('F','N','H')):
        return []
    region = np.float32(region)
    center = region.mean(0)
    rect = cv2.minAreaRect(region)
    axis = rotation(rect[2])
    bounds = (region-center)@axis.T
    scene = [(p,outline(p),outline(p,True)) for p in placed]
    tops = [] if buffer or label.startswith('H') else [
        p for p in placed if p['code'][0] in 'NH']
    sites = [(np.array(p['center']),p['top']) for p in tops]
    for i,p in enumerate(tops):
        for q in tops[:i]:
            if abs(p['top']-q['top']) <= 1:
                sites.append(((np.array(p['center'])+q['center'])/2,max(p['top'], q['top'])))
    found = []
    for pose, (_,_,height) in enumerate(orientations(code)):
        if fixed and pose != item['pose']:
            continue
        angles = [0] if code.startswith('C') else ([0,30,60,90] if code.startswith('HEX') else [0,90])
        for angle in angles:
            yaw = rect[2]+angle
            local = footprint(code, pose)@rotation(angle)
            poly = local@axis
            bottom = footprint(code, pose, True)@rotation(yaw)
            lo = bounds.min(0)-local.min(0)+gap+2
            hi = bounds.max(0)-local.max(0)-gap-2
            if np.any(lo>hi):
                continue
            grid = [np.linspace(a,b,1+math.ceil((b-a)/16)) for a,b in zip(lo,hi)]
            floor = [(xy@axis+center, 0.) for xy in np.array(np.meshgrid(*grid)).reshape(2,-1).T]
            offsets = np.array([[gap,gap],[gap,-gap],[-gap,gap],[-gap,-gap]])
            padded = cv2.convexHull(np.float32((poly[:,None,:]+offsets).reshape(-1,2))).reshape(-1,2)
            for xy,z in sites+floor:
                shape = np.float32(poly+xy)
                if not all(inside(region,pt,gap) for pt in shape):
                    continue

                if z:
                    if any(p['code'].startswith('F') and overlap(shape,other)>0 for p,other,_ in scene):
                        continue
                    support = [face for p,_,face in scene if abs(p['top']-z)<=1 and p['code'][0] in 'NH']
                    if not support_ok(bottom+xy,support):
                        continue
                # Keep clearance to neighbours along the insertion column.
                expanded = np.float32(padded+xy)
                if any(p['top'] > z+1 and overlap(expanded,other)>0 for p,other,_ in scene):
                    continue
                score = (100 if z else 0) - (0 if z else area(shape)*.002) - .065*(z+height)
                score += .035*np.linalg.norm(xy-center)
                if code.startswith('HEX') and pose:
                    score -= 12
                if pose != item.get('pose',0):
                    score -= 1.
                found.append(dict(item, pose=pose,yaw=yaw,center=xy.tolist(),z=float(z),
                                  top=float(z+height),score=float(score)))
    return sorted(found,key=lambda p:-p['score'])


def priority(item):
    label = item['code'][0]
    return {'H':1,'N':2,'F':3}.get(label,0)


def batch(items, region, existing):
    """Compare orderings within equal priority groups, keeping a narrow beam."""
    if len(items)>3:
        raise ValueError('한 회차에 최대 3개')
    best = ((), [], [])
    for order in permutations(items):
        if list(map(priority,order)) != sorted(map(priority,order)):
            continue
        states = [([],[],0.)]
        for item in order:
            expanded = []
            for done,pending,score in states:
                plans = choices(item,region,existing+done)
                expanded += [(done+[p],pending,score+p['score']) for p in plans[:2]]
                expanded.append((done,pending+[item],score))
            states = sorted(expanded,key=lambda t:(len(t[0]),t[2]),reverse=True)[:3]
        for done,pending,score in states:
            rank = len(done),score
            if rank > best[0]:
                best = rank,done,pending
    return best[1],best[2]

