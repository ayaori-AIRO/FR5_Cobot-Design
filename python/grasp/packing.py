"""Millimetre geometry. Planning never sends a robot command."""
from itertools import permutations
from pathlib import Path
import json
import math

import cv2
import numpy as np

DEFAULT_TARGET = 22
MAX_NORMAL_LAYERS = 4
SIZES = dict(B1=(70,45,40), B2=(80,42,45), B3=(72,58,55), B4=(66,66,70),
             B5=(76,56,45), B6=(60,60,110), C1=(50,80), C2=(64,60),
             C3=(72,110), C4=(80,45), HEX1=(52,70), HEX2=(62,50), HEX3=(69,90))
ROOT = Path(__file__).resolve().parent
BOX = '적재함'
LOADING_GAP_MM = 2.  # Physical loading only. No inset at tray edges.
BUFFER = '버퍼'


def boundary(config):
    return np.float32(config['vertices_m'])[:, :2]*1000


def rotation(yaw):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return np.array([[c, s], [-s, c]])


def shape_key(item):
    return item['shape'] if isinstance(item,dict) else item


def dimensions(item):
    key = shape_key(item)
    if isinstance(item,dict) and key in ('BOX','CYL','HEX'):
        return tuple(item['size_mm'])
    return SIZES[key]  # legacy saved placements and simulated inventory


def has_geometry(item):
    if not item:
        return False
    if item.get('shape') in SIZES:
        return True
    key = item.get('shape')
    if key not in ('BOX','CYL','HEX'):
        return False
    size = np.asarray(item.get('size_mm',[]),float)
    return (size.shape == (3 if key=='BOX' else 2,) and np.isfinite(size).all()
            and np.all(size>0) and item.get('pose') in ((0,1) if key=='HEX' else (0,)))


def orientations(item):
    code = shape_key(item)
    size = dimensions(item)
    if code=='BOX':
        return [size]  # keep the measured support face
    if code.startswith('B'):
        return list(dict.fromkeys((min(x,y), max(x,y), h) for x,y,h in permutations(size)))
    d, length = size
    return [(d, d, length)] if code.startswith('C') else [
        (2*d/math.sqrt(3), d, length), (length, 2*d/math.sqrt(3), d)]


def footprint(item, pose=0, contact=False):
    code = shape_key(item)
    w, d, _ = orientations(item)[pose]
    if code.startswith('C') or (code.startswith('HEX') and not pose):
        n = 48 if code.startswith('C') else 6
        a = np.arange(n)*2*np.pi/n
        return np.float32(np.column_stack((np.cos(a), np.sin(a)))*w/2)
    if contact and code.startswith('HEX'):
        d /= 2
    return np.float32([[-w,-d], [w,-d], [w,d], [-w,d]])/2


def box_walls(local, z):
    """Coordinates are normalized to half widths along the fitted box axes."""
    low, high = np.percentile(z, [5, 95])
    sides = local[(z > low + 2) & (z < high - 10)]
    if len(sides) < 80:
        return False
    radius = np.max(abs(sides), axis=1)
    flat = abs(radius - 1) < .10
    if flat.mean() < .43:
        return False
    # A cylinder also touches four tangent planes, but lacks occupied corners.
    corners = faces = 0
    for x in (-1, 1):
        for y in (-1, 1):
            corner = (radius <= 1.12) & (sides[:, 0]*x > .75) & (sides[:, 1]*y > .75)
            corners += int(corner.sum() >= max(4, .0035*len(sides)))
        for axis in (0, 1):
            along = sides[:, 1-axis]
            wall = (abs(sides[:, axis]*x - 1) < .10) & (abs(along) < .75)
            bins = np.histogram(along[wall], bins=4, range=(-.75, .75))[0]
            faces += int(np.sum(bins >= 3) >= 3)
    return corners >= 3 and faces >= 3


def measure(points, plane):
    """Fit free dimensions to the fused surface in mm, independent of stock sizes."""
    from tilt_geometry import section
    pts = np.asarray(points,float)
    if pts.ndim!=2 or pts.shape[1]!=3 or len(pts)<80 or not np.isfinite(pts).all():
        raise ValueError('형상 측정에 필요한 점군 부족')
    xy = pts[:,:2]
    z = pts[:,2]-xy@plane[:2]-1000*plane[2]
    height = float(np.percentile(z,96))
    if not np.isfinite(height) or height<=0:
        raise ValueError('물체 높이 측정 불가')

    def result(key, size, center, yaw, pose=0):
        row = dict(shape=key, size_mm=list(map(float,size)), center=center.tolist(),
                   yaw=float(yaw), pose=pose, height=height, method='measured')
        if not has_geometry(row):
            raise ValueError('물체 치수 측정 불가')
        return row

    lying = section(pts,np.asarray(plane))
    if lying is not None:
        yaw,flats,length,_,center = lying
        return result('HEX',(flats,length),center,yaw,1)

    # Compare the measured silhouette over half a turn with each shape's
    # width profile. Fit scale from the points, never from the catalogue.
    angles = np.arange(0,180,3)
    radians = np.deg2rad(angles)
    axes = np.array([np.cos(radians),np.sin(radians)])
    lo,hi = np.percentile(xy@axes,[1,99],axis=0)
    span = hi-lo
    if np.min(span)<=0:
        raise ValueError('물체 폭 측정 불가')
    center = np.linalg.lstsq(axes.T,(hi+lo)/2,rcond=None)[0]
    # A rectangle has minimum combined width on its two face normals.
    i = int(np.argmin(span[:30]+span[30:]))
    pair = [i, i+30]
    local = (xy@axes[:, pair] - (lo+hi)[pair]/2)*2/span[pair]
    if span[i]>span[i+30]:
        i += 30
    w,d = span[i],span[(i+30)%60]
    yaw = angles[i]
    if np.ptp(span)>.19*np.median(span) or box_walls(local, z):
        return result('BOX',(w,d,height),center,yaw)

    # A regular hexagon has six periodic width maxima along its vertices.
    phase = (angles[None,:]-angles[:20,None]+30)%60-30
    profile = np.cos(np.deg2rad(phase))*2/np.sqrt(3)
    flats = np.median(span/profile,axis=1)
    error = np.mean(abs(span-profile*flats[:,None]),axis=1)
    j = int(np.argmin(error))
    diameter = np.median(span)
    if error[j] < .75*np.mean(abs(span-diameter)):
        # Measure across opposing flat faces directly. Trimmed projections
        # near a vertex systematically underestimate the corner radius.
        across = np.median(span[(j+10)%20::20])
        return result('HEX',(across,height),center,angles[j])
    return result('CYL',(diameter,height),center,0)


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


def circle_rim(center, diameter, height, plane, rgb, k, pose):
    """Match the projected top rim in the registered RGB frame, independent of colour."""
    edges = cv2.Canny(cv2.GaussianBlur(rgb,(3,3),0),20,50)
    distance = cv2.distanceTransform(255-edges,cv2.DIST_L2,5)
    angles = np.deg2rad(np.arange(0,360,3))
    rim = np.column_stack((np.cos(angles),np.sin(angles)))*diameter/2
    # Allow small RGB-depth registration errors only for scoring the rim.
    offsets = np.mgrid[-5:6,-5:6].reshape(2,-1).T
    xy = (center+offsets[:,None,:]+rim).reshape(-1,2)
    xyz = np.column_stack((xy,xy@plane[:2]+plane[2]*1000+height))
    uv = (xyz/1000-pose[:3,3])@pose[:3,:3]@k.T
    if np.any(uv[:,2]<=0):
        return False
    pixels = np.rint(uv[:,:2]/uv[:,2:]).astype(int)
    x,y = pixels.T
    visible = (x>=0)&(x<rgb.shape[1])&(y>=0)&(y<rgb.shape[0])
    hits = np.zeros(len(x),bool)
    hits[visible] = distance[y[visible],x[visible]]<=2
    quadrants = hits.reshape(len(offsets),4,-1).mean(axis=2)
    return bool(np.any((quadrants.min(1)>=.75)&(quadrants.mean(1)>=.90)))


def fit_scan(points, plane, frame, index):
    """Cross-check fused shape using only its matched overhead observation."""
    result = fit(points,plane)
    if frame is None or index not in frame[1]:
        return result
    xyz,matched,rgb,_,intrinsic,pose = frame[:6]
    view = xyz[matched[index].pixels]*1000
    view = view[np.isfinite(view).all(1)]
    if len(view)<180:
        return result
    z = view[:,2]-view[:,:2]@plane[:2]-plane[2]*1000
    roof = float(np.percentile(z,92))
    surface = view[z>=roof-4,:2]
    if len(surface)<120 or abs(roof-result['height'])>6:
        return result
    xy = points[:,:2]
    h = points[:,2]-xy@plane[:2]-plane[2]*1000
    a = np.deg2rad(np.arange(0,180,3))
    axes = np.array([np.cos(a),np.sin(a)])
    widths = np.ptp(np.percentile(view[:,:2]@axes,[1,99],axis=0),axis=0)
    diameter = float(np.median(widths))
    if (np.ptp(widths)<=.08*diameter and len(surface)>=len(view)*.6):
        center = np.percentile(xy,[1,99],axis=0).mean(0)
        for key,(d,height) in ((k,v) for k,v in SIZES.items() if k.startswith('C')):
            if (abs(roof-height)<=6 and abs(diameter-d)<=5
                    and np.linalg.norm(center-np.median(surface,axis=0))<=9
                    and circle_rim(np.median(surface,axis=0),d,roof,plane,rgb,
                                   intrinsic.intrinsic_matrix,pose)):
                return dict(shape=key,pose=0,yaw=0,center=center.tolist(),height=result['height'],
                            method='top_rgb_depth',diameter_mm=round(diameter,1))
    if result['shape'].startswith('HEX') and result['pose']==1:
        return result
    # A lying regular hexagon has a narrow flat roof. Require both sloped
    # shoulders across the middle of the merged cloud as independent evidence.
    rect = cv2.minAreaRect(np.float32(xy))
    for yaw in (rect[2],rect[2]+90):
        R = rotation(yaw)
        uv = xy@R.T
        lo,hi = np.percentile(uv,[2,98],axis=0)
        center = (lo+hi)/2
        x,y = (uv-center).T
        span = np.ptp(np.percentile(surface@R.T,[1,99],axis=0),axis=0)
        for key,(d,length) in ((k,v) for k,v in SIZES.items() if k.startswith('HEX')):
            if (abs(roof-d)>4 or abs(hi[0]-lo[0]-length)>10
                    or abs(hi[1]-lo[1]-2*d/math.sqrt(3))>7
                    or not .75*length<=span[0]<=1.1*length or not .42*d<=span[1]<=.83*d):
                continue
            def slope(sign):
                levels = []
                for radius in (.12,.38,.50):
                    band = h[(abs(x)<.28*length)&(abs(sign*y/d-radius)<.04)]
                    if len(band)<12:
                        return False
                    levels.append(np.median(band))
                flat,mid,outer = levels
                return (abs(flat-roof)<5 and flat-mid>2 and mid-outer>3
                        and .15*d<flat-outer<.56*d)
            if slope(-1) and slope(1):
                return dict(shape=key,pose=1,yaw=float(yaw),center=(center@R).tolist(),
                            height=result['height'],method='top_and_shoulders')
    # Side views may widen a merged box. Require the independent overhead
    # fit to pass the normal catalogue checks for the same face and size.
    if (result['shape']=='unknown' and result.get('candidate','').startswith('B')
            and result['separation'] >= .7 and len(surface) >= .6*len(view)):
        top = fit(view,plane)
        # The overhead segmentation can include side walls. For two
        # unambiguous but oversized envelopes, independently check the flat face.
        method = 'box_top_confirmed'
        if (top['shape']=='unknown' and top.get('candidate')==result['candidate']
                and top['pose']==result['pose'] and top['separation']>=.7
                and max(top['error'],result['error'])<=13
                and np.linalg.norm(np.subtract(top['center'],result['center']))<=5
                and abs((top['yaw']-result['yaw']+90)%180-90)<=6):
            face = np.float32(surface)
            center,(a,b),angle = cv2.minAreaRect(face)
            if a>b:
                a,b,angle = b,a,angle+90
            sizes = [(key,i) for key in SIZES if key.startswith('B')
                     for i,dims in enumerate(orientations(key))
                     if np.max(abs(np.subtract([a,b,roof],dims)))<=4]
            if (sizes==[(result['candidate'],result['pose'])]
                    and area(cv2.convexHull(face))>=.90*a*b):
                top = dict(top,shape=result['candidate'],center=center,yaw=angle%180,
                           error=round(float(np.linalg.norm(np.subtract(
                               [a,b,roof],orientations(result['candidate'])[result['pose']]))),2),
                           face_mm=[round(a,2),round(b,2)])
                method = 'box_flat_face'
        if top['shape']==result['candidate'] and top['pose']==result['pose']:
            w,d,h = orientations(top['shape'])[top['pose']]
            uv = (surface-result['center']) @ rotation(top['yaw']).T
            span = np.ptp(np.percentile(uv,[1,99],axis=0),axis=0)
            if (abs(result['height']-h)<=5 and np.max(abs(span-[w,d]))<=6
                    and np.linalg.norm(np.subtract(top['center'],result['center']))<=5
                    and abs((top['yaw']-result['yaw']+90)%180-90)<=6
                    and all(np.count_nonzero(np.linalg.norm(uv-[x,y],axis=1)<12)>=3
                            for x in (-w/2,w/2) for y in (-d/2,d/2))):
                return dict(top,center=result['center'],height=result['height'],
                            method=method,merged_error=result['error'])
    return result


def inside(poly, xy, margin=0):
    return cv2.pointPolygonTest(np.float32(poly), tuple(map(float, xy)), True) >= margin


def area(poly):
    return cv2.contourArea(np.float32(poly))


def overlap(a,b):
    return cv2.intersectConvexConvex(np.float32(a), np.float32(b))[0]


def outline(item, contact=False):
    return np.float32(footprint(item, item['pose'], contact) @ rotation(item['yaw']) + item['center'])


MIN_MARGIN = 10.  # mm
LEVEL_TOL = 2.  # mm
MASS_ERROR = .25  # assumed relative uncertainty, not a measured bound


def volume(shape):
    """Relative mass proxy in cubic mm. Label and orientation are irrelevant."""
    size = dimensions(shape)
    shape = shape_key(shape)
    if shape.startswith('B'):
        return math.prod(size)
    d,h = size
    return d*d*h*(math.pi/4 if shape.startswith('C') else math.sqrt(3)/2)


def patch(base, face):
    size, poly = cv2.intersectConvexConvex(np.float32(base), np.float32(face))
    if size > 0 and poly is not None and np.isfinite(poly).all():
        return cv2.convexHull(poly).reshape(-1,2)


def support_metrics(base, supports):
    patches = [part for face in supports if (part := patch(base,face)) is not None]
    if not patches:
        return 0., -np.inf
    hull = cv2.convexHull(np.vstack(patches))
    margin = cv2.pointPolygonTest(hull, tuple(map(float,np.mean(base,axis=0))), True)
    return sum(area(p) for p in patches)/area(base), margin


def support_ok(base, supports):
    return support_metrics(base,supports)[1] >= MIN_MARGIN


def contacts(rows, i, region):
    row = rows[i]
    base = outline(row,True)
    if not row['z']:
        part = patch(base,region)
        return {} if part is None else {None:part}
    parts = {}
    for j,lower in enumerate(rows):
        if (lower['z'] < row['z'] and lower['code'][0] in 'NH'
                and abs(lower['top']-row['z']) <= LEVEL_TOL):
            part = patch(base,outline(lower,True))
            if part is not None:
                parts[j] = part
    if parts and np.ptp([rows[j]['top'] for j in parts]) > LEVEL_TOL:
        return {}
    return parts


def split_load(parts, loads):
    """Preserve vertical force and XY moments, without counting a bridge twice."""
    if len(parts)==1:
        yield next(iter(parts)), loads
        return
    # A feasible compressive reaction for each independent load. Prefer
    # interior reactions using the contact centroids, then use the vertices.
    from scipy.optimize import linprog
    vertices = np.vstack(list(parts.values()))
    centers = np.array([p.mean(0) for p in parts.values()])
    sites = np.vstack((centers,vertices))
    owners = list(parts)+[j for j,p in parts.items() for _ in p]
    for mass,xy in loads:
        sol = linprog(np.r_[np.zeros(len(parts)),np.ones(len(vertices))],
                      A_eq=np.vstack((sites.T,np.ones(len(sites)))),b_eq=[*xy,1.],
                      method='highs')
        if not sol.success:
            raise ValueError('복수 지지면 하중 분배 불가')
        for j in parts:
            weights = sol.x*(np.asarray(owners)==j)
            share = weights.sum()
            if share > 1e-10:
                yield j, [(mass*share,weights@sites/share)]


def stack_report(rows, region, measured=None):
    """Top-down reactions. Index by row position, independent of object IDs."""
    loads = [[(volume(r),np.asarray(r['center'],float))] for r in rows]
    report = [None]*len(rows)
    for i in sorted(range(len(rows)),key=lambda k:rows[k]['z'],reverse=True):
        parts = measured if measured is not None and i==len(rows)-1 else contacts(rows,i,region)
        if not parts:
            raise ValueError(f"#{rows[i].get('id','?')} 지지면 없음")
        hull = cv2.convexHull(np.vstack(list(parts.values()))).reshape(-1,2)
        weights,xy = map(np.asarray,zip(*loads[i]))
        center = np.average(xy,axis=0,weights=weights)
        edges = np.roll(hull,-1,axis=0)-hull
        normals = np.column_stack((-edges[:,1],edges[:,0]))/np.linalg.norm(edges,axis=1)[:,None]
        distance = (xy@normals.T - np.sum(hull*normals,axis=1))
        # For each edge minimize the restoring moment around its 10 mm inset.
        # Positive contributions use low mass, negative ones use high mass.
        worst = weights[:,None]*np.where(distance<MIN_MARGIN,1+MASS_ERROR,1-MASS_ERROR)
        margin = float(np.min((worst*distance).sum(0)/worst.sum(0)))
        fraction = sum(area(p) for p in parts.values())/area(outline(rows[i],True))
        nominal = float(np.min(np.average(distance,axis=0,weights=weights)))
        report[i] = dict(center=center,margin=margin,nominal_margin=nominal,
                         hull=hull,parts=parts,fraction=fraction)
        if rows[i]['z'] and nominal>0:
            for j,transmitted in split_load(parts,loads[i]):
                loads[j].extend(transmitted)
    return report


class UnsupportedCenter(ValueError):
    pass


def checked_stack(rows, region, measured=None, *, post_release=False):
    report = stack_report(rows,region,measured)
    # Rows are appended in placement order. A bridge may load several bases.
    bases, columns = {}, {}
    for i in sorted(range(len(rows)), key=lambda j: rows[j]['z']):
        columns[i] = {i}
        # A bridge counts as one layer above its deepest supporting column.
        report[i]['layer'] = (1 + max(report[j]['layer'] for j in report[i]['parts'])
                              if rows[i]['z'] else 1)
        if rows[i]['z']:
            for j in report[i]['parts']:
                columns[i].update(columns[j])
        bases[i] = (set().union(*(bases[j] for j in report[i]['parts']))
                    if rows[i]['z'] else {i})
    locked, released = set(), set()
    for i,(row,state) in enumerate(zip(rows,report)):
        if bases[i] & locked or any(
                old.get('stack_locked') and overlap(outline(old),outline(row))>0
                for old in rows[:i]):
            raise ValueError(f"#{row.get('id','?')} 추가 적재 금지 기둥과 중첩")
        if row.get('stack_locked'):
            locked.update(bases[i])
        if row.get('stack_locked') or (post_release and i==len(rows)-1):
            released.update(columns[i])
    for i,(row,state) in enumerate(zip(rows,report)):
        state['column_margin'] = min(report[j]['margin'] for j in columns[i])
        if i in released:
            if not state['nominal_margin'] > 0:
                raise UnsupportedCenter(f"#{row.get('id','?')} 추정 중심 지지 여유 부족 | "
                                        f"{state['nominal_margin']:.2f} mm")
            continue
        if not state['margin'] >= MIN_MARGIN:
            raise ValueError(f"#{row.get('id','?')} 합성 중심 지지 여유 부족 | "
                             f"{state['margin']:.1f} mm / 기준 {MIN_MARGIN:g} mm")
    return report


def edge_centers(region, poly, *, refine=True):
    """Translate the footprint up to the actual edges of a convex loading area."""
    # The four calibrated edges need not form a perfect rectangle. Inset
    # each by the footprint extent along its own inward-facing normal.
    corners = np.asarray(region,float)
    edges = np.roll(corners,-1,axis=0)-corners
    normals = edges[:,::-1]*[-1,1]
    normals *= np.sign(np.sum((corners.mean(0)-corners)*normals,axis=1))[:,None]
    limits = np.sum(corners*normals,axis=1)-(normals@poly.T).min(axis=1)
    # Round toward the interior when converting the outline to float32.
    limits += 2*np.spacing(np.float32(np.max(abs(corners))))*np.linalg.norm(normals,axis=1)
    vertices = []
    for i in range(len(corners)):
        pair = [i-1,i]
        if abs(np.linalg.det(normals[pair]))<1e-9:
            return
        xy = np.linalg.solve(normals[pair],limits[pair])
        if np.any(normals@xy < limits-1e-7):
            return
        vertices.append(xy)
    for i, (a,b) in enumerate(zip(vertices,vertices[1:]+vertices[:1])):
        length = np.linalg.norm(a-b)
        sites = np.linspace(a,b,max(1,math.ceil(length/16)),endpoint=False)
        yield from sites
        if refine:
            # Fill the first grid interval inward along the entire edge.
            inward = normals[i] / np.linalg.norm(normals[i])
            for step in range(2, 16, 2):
                shifted = sites + step*inward
                yield from shifted[np.all(shifted@normals.T >= limits-1e-7, axis=1)]
        # Search either end of every edge before moving a full grid cell.
        for step in (2., 4., 6., 8., 10., 12., 14.):
            if step < length/2:
                delta = (b-a)*(step/length)
                yield a+delta
                yield b-delta


def insertion_blocked(poly, z, obstacles):
    # Integer enclosing rectangles conservatively retain touching neighbours.
    x, y, w, h = cv2.boundingRect(poly)
    return any(top > z+1 and x <= right and y <= high and left <= x+w and low <= y+h
               and overlap(poly, other) > 0
               for top, other, left, low, right, high in obstacles)


def choices(item, region, placed, *, buffer=False, fixed=False, gap=None, reject=None,
            floor_cache=None, normal_layers=MAX_NORMAL_LAYERS):
    """Enumerate ground positions and coplanar support centres, in base XY."""
    if gap is None:
        gap = 12. if buffer else 0.
    code, label = item['shape'], item['code']
    if not has_geometry(item) or (not buffer and label[:1] not in ('F','N','H')):
        return []
    region = np.float32(region)
    center = region.mean(0)
    rect = cv2.minAreaRect(region)
    axis = rotation(rect[2])
    bounds = (region-center)@axis.T
    scene = [(p,outline(p),outline(p,True)) for p in placed]
    obstacles = []
    for row, other, _ in scene:
        x, y, w, h = cv2.boundingRect(other)
        obstacles.append((row['top'], other, x, y, x+w, y+h))
    # Only the insertion test is independent of label, support and ranking.
    shared = None
    if floor_cache is not None and not buffer and label[:1] in ('H', 'N'):
        signature = tuple((top, other.tobytes()) for top, other, *_ in obstacles)
        shared = floor_cache.setdefault(signature, {})
    tops = [] if buffer or label.startswith('H') else [
        p for p in placed if p['code'][0] in 'NH']
    sites = [(np.array(p['center']),p['top']) for p in tops]
    if fixed:
        sites.extend((np.array(p['center'])+delta,p['top']) for p in tops
                     for delta in np.array([[8,0],[-8,0],[0,8],[0,-8]])@axis)
    refinements = []
    if fixed and label.startswith('N'):
        # Search along each actual support face when its centre is obstructed.
        # Stay within the support's 10 mm inset and the tray at the load centre.
        for base in tops:
            face = outline(base, True)
            origin = np.asarray(base['center'])
            for direction in np.vstack((np.eye(2), -np.eye(2))) @ rotation(base['yaw']):
                for step in (12., 16., 20., 24.):
                    xy = origin + step * direction
                    if not inside(face, xy, MIN_MARGIN) or not inside(region, xy, MIN_MARGIN):
                        break
                    refinements.append((xy, base['top']))
    for i,p in enumerate(tops):
        for q in tops[:i]:
            if abs(p['top']-q['top']) <= LEVEL_TOL:
                sites.append(((np.array(p['center'])+q['center'])/2,max(p['top'], q['top'])))
    if placed and not buffer:
        checked_stack(placed,region)
    found = []
    for pose, (_,_,height) in enumerate(orientations(item)):
        if (fixed or "size_mm" in item) and pose != item['pose']:
            continue
        angles = [0] if code.startswith('C') else ([0,30,60,90] if code.startswith('HEX') else [0,90])
        for angle in angles:
            yaw = rect[2]+angle
            local = footprint(item, pose)@rotation(angle)
            poly = local@axis
            bottom = footprint(item, pose, True)@rotation(yaw)
            edge_gap = gap+2 if buffer else 0.
            lo = bounds.min(0)-local.min(0)+edge_gap
            hi = bounds.max(0)-local.max(0)-edge_gap
            if buffer and np.any(lo>hi):
                continue
            grid = [np.linspace(a,b,1+math.ceil((b-a)/16)) if a<=b else np.array([(a+b)/2])
                    for a,b in zip(lo,hi)]
            if not buffer:
                # Keep the interior grid and add edge sites based on the actual
                # contact face, which is narrower on a horizontal hex prism.
                inset = np.minimum(MIN_MARGIN+2., .5*np.ptp(bottom@axis.T,axis=0))
                grid = [np.unique(np.r_[g,a,b]) for g,a,b in
                        zip(grid,bounds.min(0)+inset,bounds.max(0)-inset)]
            floor = [(xy@axis+center, 0.) for xy in np.array(np.meshgrid(*grid)).reshape(2,-1).T]
            if not buffer:
                floor.extend((xy,0.) for xy in edge_centers(region,poly,refine=fixed))
            padded = poly
            if gap:
                if buffer:
                    offsets = np.array([[gap,gap],[gap,-gap],[-gap,gap],[-gap,-gap]])
                else:
                    # Circumscribe a disk, keeping axial faces exactly gap mm away.
                    theta = (np.arange(16)+.5)*math.pi/8
                    offsets = np.column_stack((np.cos(theta),np.sin(theta))) @ axis
                    offsets *= gap/math.cos(math.pi/16)
                padded = cv2.convexHull(np.float32((poly[:,None,:]+offsets).reshape(-1,2))).reshape(-1,2)
            if not buffer:
                # Keep adjacent sites even when the 16 mm grid misses the gap.
                for _, other, _ in scene:
                    bounds_xy = (other-center) @ axis.T
                    low = bounds_xy.min(0)-local.max(0)-gap
                    high = bounds_xy.max(0)-local.min(0)+gap
                    mid = (low+high)/2
                    for dim in (0, 1):
                        for edge in (low, high):
                            pos = mid.copy()
                            pos[dim] = edge[dim]
                            floor.append((pos@axis+center, 0.))
            # A new off-centre option must not push the load beyond the tray.
            extra = [(xy,z) for xy,z in refinements if all(inside(region,pt) for pt in poly+xy)]
            for xy,z in sites+extra+floor:
                shape = np.float32(poly+xy)
                candidate = dict(item,pose=pose,yaw=yaw,center=xy.tolist(),z=float(z),
                                 top=float(z+height))
                if buffer and not all(inside(region,pt,gap) for pt in shape):
                    if reject:
                        reject(candidate, '버퍼 경계 여유 부족')
                    continue
                if z and any(p['code'].startswith('F') and overlap(shape,other)>0 for p,other,_ in scene):
                    if reject:
                        reject(candidate, '취급주의 위 적재 금지')
                    continue
                # Keep clearance to neighbours along the insertion column.
                expanded = np.float32(padded+xy)
                if shared is not None and not z:
                    key = expanded.tobytes()
                    if key not in shared:
                        shared[key] = insertion_blocked(expanded, z, obstacles)
                    blocked = shared[key]
                else:
                    blocked = insertion_blocked(expanded, z, obstacles)
                if blocked:
                    if reject:
                        reject(candidate, '주변 물체와 삽입 공간 중첩')
                    continue
                interior = buffer or all(inside(region,pt) for pt in shape)
                # Inradius of the centred contact face, including round and hexagonal roofs.
                fraction,margin = 1., cv2.pointPolygonTest(np.float32(bottom),(0.,0.),True)
                if z:
                    try:
                        state = checked_stack([*placed,candidate],region)[-1]
                    except ValueError as exc:
                        if reject:
                            reject(candidate, str(exc))
                        continue
                    if (label.startswith('N') and normal_layers is not None
                            and state['layer'] > normal_layers):
                        if reject:
                            reject(candidate, f'일반 물체 {normal_layers}단 한도 초과')
                        continue
                    fraction,margin = state['fraction'],state['margin']
                elif not interior:
                    fraction,margin = support_metrics(bottom+xy,[region])
                    if not margin >= MIN_MARGIN:
                        if reject:
                            reject(candidate, '바닥 지지 여유 부족')
                        continue
                if not buffer and margin < MIN_MARGIN:
                    if reject:
                        reject(candidate, '접촉면 여유 부족')
                    continue
                score = (100 if z else 0) - (0 if z else area(shape)*.002) - .065*(z+height)
                score += .035*np.linalg.norm(xy-center)
                if not buffer:
                    score += .12*margin
                    if not (z and (fixed or normal_layers is not None)):
                        score += (.001*area(bottom) if label[0]!='F' else 0.) + fraction
                    if 'center' in item:
                        score -= .001*np.linalg.norm(xy-item['center'])
                if not interior:
                    score -= 10.  # Prefer more tolerance when room is available.
                if code.startswith('HEX') and pose:
                    score -= 12
                if pose != item.get('pose',0):
                    score -= 1.
                found.append(dict(candidate,score=float(score)))
    if not buffer and label.startswith('N') and normal_layers is not None:
        return sorted(found, key=lambda p: (not p['z'], -p['score']))
    return sorted(found,key=lambda p:-p['score'])


def priority(item):
    label = item['code'][0]
    return {'H':1,'N':2,'F':3}.get(label,0)


def batch(items, region, existing, *, gap=None, normal_layers=MAX_NORMAL_LAYERS):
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
                plans = choices(item,region,existing+done,gap=gap,normal_layers=normal_layers)
                expanded += [(done+[p],pending,score+p['score']) for p in plans[:2]]
                expanded.append((done,pending+[item],score))
            states = sorted(expanded,key=lambda t:(len(t[0]),t[2]),reverse=True)[:3]
        for done,pending,score in states:
            rank = len(done),score
            if rank > best[0]:
                best = rank,done,pending
    return best[1],best[2]

