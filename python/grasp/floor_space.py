"""Approximate remaining usable floor for ranking only. Units are mm."""
import cv2
import numpy as np

from packing import SIZES, orientations, outline, rotation


CELL = 5
# The narrowest catalogue side is 40 mm. Opening removes thinner slivers.
MIN_SIDE = min(min(size) for size in SIZES.values())
KERNEL = np.ones((MIN_SIDE // CELL,)*2, np.uint8)


class FloorSpace:
    def __init__(self, region, existing, remaining):
        rect = cv2.minAreaRect(np.float32(region))
        self.axes = rotation(rect[2]).T
        corners = region @ self.axes
        self.origin = corners.min(0)
        shape = np.ceil(np.ptp(corners, axis=0)/CELL).astype(int)[::-1]
        self.free = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(self.free, self.grid(region), 1)
        occupied = np.zeros_like(self.free)
        for row in existing:
            # Include overhangs of higher layers in the vertical insertion column.
            cv2.fillConvexPoly(occupied, self.grid(outline(row)), 1)
        self.free[occupied != 0] = 0
        self.distance = cv2.distanceTransform(1-occupied, cv2.DIST_L2, 5)
        self.cache = {}
        self.remaining = remaining
        if remaining:
            # One rectangular envelope per allowed pose and in-plane rotation.
            sizes = set()
            for i, key in enumerate(SIZES):
                for w, h, _ in orientations(key):
                    a, b = np.ceil(np.array([w,h])/CELL).astype(int)
                    sizes.update(((i,a,b), (i,b,a)))
            self.ids, widths, self.heights = np.array(sorted(sizes)).T
            # Try rectangular groups of up to 'remaining' identical items.
            columns = np.arange(1,remaining+1)
            self.widths, self.lookup = np.unique(widths[:,None]*columns, return_inverse=True)
            self.lookup = self.lookup.reshape(len(widths),remaining)
            self.columns = columns

    def grid(self, poly):
        return np.int32(np.floor((poly @ self.axes - self.origin)/CELL))

    def capacity(self, free):
        if not self.remaining:
            return 0
        # At each cell, count the consecutive free cells ending in this row.
        y = np.arange(1,free.shape[0]+1)[:,None]
        runs = np.float32(y - np.maximum.accumulate(y*(free == 0),axis=0))
        # The shortest run in a horizontal window is its available height.
        heights = [cv2.erode(runs, np.ones((1,w),np.uint8), borderType=cv2.BORDER_CONSTANT,
                            borderValue=0).max() if w <= free.shape[1] else 0 for w in self.widths]
        rows = np.asarray(heights)[self.lookup] // self.heights[:,None]
        counts = (rows*self.columns).max(axis=1).clip(max=self.remaining)
        best = np.zeros(len(SIZES))
        np.maximum.at(best, self.ids, counts)
        return int(best.sum())

    def score(self, poly):
        cells = self.grid(poly)
        key = cells.tobytes()
        if key in self.cache:
            return self.cache[key]
        free = self.free.copy()
        cv2.fillConvexPoly(free, cells, 0)
        used = free != self.free
        gap = float(self.distance[used].min()) if used.any() else float('inf')
        # Match opposite anchors for even kernel sizes to avoid shifting the result.
        core = cv2.erode(free, KERNEL, anchor=(0,0), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        usable = cv2.dilate(core, KERNEL, anchor=(KERNEL.shape[1]-1,KERNEL.shape[0]-1),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
        count, _, stats, _ = cv2.connectedComponentsWithStats(usable, connectivity=4)
        areas = stats[1:,cv2.CC_STAT_AREA]
        largest = int(areas.max()) if len(areas) else 0
        # Group small raster differences before breaking ties by proximity.
        result = (-self.capacity(free), -(largest//16), -(int(areas.sum())//16), count-1, gap)
        self.cache[key] = result
        return result
