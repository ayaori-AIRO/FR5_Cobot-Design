"""Filter background spill around convex workpieces, retaining internal labels."""
import cv2
import numpy as np


def outline(rgb, pixels):
    """Return the filled external silhouette only for a dominant contrasting component."""
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[pixels] = 255
    outer = cv2.dilate(mask, np.ones((15,15), np.uint8))
    # Measure contrast against the local mat, independent of block color.
    ring = (outer > 0) & (mask == 0)
    if ring.sum() < 30:
        return None
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    contrast = np.linalg.norm(lab-np.median(lab[ring], axis=0), axis=2)
    body = np.median(contrast[pixels])
    noise = np.median(contrast[ring])
    if body < max(22, 3*noise):
        return None
    to_body = np.linalg.norm(lab-np.median(lab[pixels], axis=0), axis=2)
    fg = ((to_body < contrast) & (outer > 0)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    # Convex outlines retain stickers even when they touch a silhouette edge.
    border = np.zeros_like(mask)
    cv2.drawContours(border, [cv2.convexHull(max(contours, key=cv2.contourArea))], -1, 255, -1)
    if np.mean(border[pixels] > 0) < .6:
        return None
    return cv2.erode(border, np.ones((3, 3), np.uint8))


# Tolerances in metres for the aligned D435i scan data.
EDGE_DEPTH_SPAN = .012
FREE_SPACE_MARGIN = .010


def depth_evidence(depth):
    """Depth discontinuities in this view and conservative free space in metres."""
    valid = np.isfinite(depth) & (depth > 0)
    kernel = np.ones((5, 5), np.uint8)
    # A hole or image boundary cannot establish free space.
    near = cv2.erode(np.where(valid, depth, 0.), kernel,
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    far = cv2.dilate(np.where(valid, depth, 0.), kernel)
    return (near == 0) | (far-near > EDGE_DEPTH_SPAN), near


def project(xyz, k, pose, shape):
    cam = (xyz-pose[:3, 3]) @ pose[:3, :3]
    proj = cam @ k.T
    u, v = np.rint(proj[:, :2]/np.maximum(proj[:, 2:], 1e-6)).astype(int).T
    h, w = shape
    valid = (cam[:, 2] > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    uv = v[valid], u[valid]
    z = cam[valid, 2]
    return valid, uv, z


def filter_pixels(points, pixels, source, views, evidence=None, stats=None):
    """Check aligned silhouettes and visibility without voting through occlusions."""
    xyz = points[pixels]
    keep = np.ones(len(xyz), dtype=bool)
    votes = np.zeros(len(xyz), dtype=int)
    free = np.zeros(len(xyz), dtype=int)
    edge = np.zeros(len(xyz), dtype=bool)
    if evidence is not None:
        edge = evidence[source][0][pixels]
    for name, (mask, k, pose) in views.items():
        if name == source:
            if mask is not None:
                keep &= mask[pixels] != 0
                edge |= cv2.distanceTransform(mask, cv2.DIST_L2, 5)[pixels] <= 3
            continue
        if mask is None and evidence is None:
            continue
        shape = mask.shape if mask is not None else evidence[name][1].shape
        valid, uv, z = project(xyz, k, pose, shape)
        if mask is not None:
            distance = cv2.distanceTransform(255-mask, cv2.DIST_L2, 5)
            votes[valid] += distance[uv] > 1 + .006*max(k[0,0],k[1,1])/z
        if evidence is not None:
            # A farther observed surface contradicts the point. A nearer
            # one may hide it and must never count against it.
            free[valid] += evidence[name][1][uv] > z + FREE_SPACE_MARGIN
    keep &= votes < 2
    # Require two independent contradictions away from uncertain edges.
    reject = free >= np.where(edge, 1, 2)
    if stats is not None:
        stats.update(edge=int(np.sum(keep & reject & edge)),
                     interior=int(np.sum(keep & reject & ~edge)))
    keep &= ~reject
    return tuple(a[keep] for a in pixels)
