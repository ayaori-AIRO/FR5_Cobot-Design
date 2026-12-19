"""Reuse Cartesian solutions only during one stationary pre-pick search."""
import json
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from math import dist
from time import monotonic

import numpy as np


def remaining_branches(target, rows, batch):
    limits = {'H': 5, 'N': 12, 'F': 5}
    if target != sum(limits.values()):
        return list(limits)
    codes = {r['id']: r['code'] for r in batch}
    codes.update({r['id']: r['code'] for r in rows})
    counts = Counter(code[:1] for code in codes.values() if code)
    if any(counts[k] > limit for k, limit in limits.items()):
        raise ValueError('공급 라벨 수량 초과 | 적재 기록 확인 필요')
    return [k for k, limit in limits.items() if counts[k] < limit]


def diverse(plans):
    """Prioritize five distinct sites before trying nearby refinements."""
    sites, deferred = [], []
    plans = iter(plans)
    for plan in plans:
        if any(abs(plan['z']-p['z']) < 1 and dist(plan['center'], p['center']) < 10 for p in sites):
            deferred.append(plan)
        else:
            sites.append(plan)
            yield plan
            if len(sites) == 5:
                break
    yield from deferred
    yield from plans


class PartialPathError(ValueError):
    """MoveIt returned a valid response but only solved part of the path."""


class RouteSearch:
    def __init__(self, stop=None):
        self.stop = stop
        self.cache = {}
        self.stats = Counter()
        self.floor_cache = {}
        self.trees = {}
        self.floor_scene = None
        self.review = None
        self.floor_masks = {}

    def masks_for(self, scene):
        # A fresh Area is created for each capture and wrist merge.
        if scene is not self.floor_scene:
            self.floor_scene = scene
            self.floor_masks.clear()
        return self.floor_masks

    def obstacle_tree(self, points, released=False):
        from loading_collision import camera_tree
        if not len(points):
            return None
        tree = self.trees.get(released)
        if tree is None or not np.array_equal(tree.data, points):
            tree = camera_tree(points.copy())
            self.trees[released] = tree
        else:
            self.stats['tree_hits'] += 1
        return tree

    @contextmanager
    def stage(self, name):
        start = monotonic()
        try:
            yield
        finally:
            self.stats[name] += monotonic()-start

    def candidates(self, plans):
        # Exclude time in the caller while the generator is suspended.
        while True:
            with self.stage('candidate_s'):
                candidate = next(plans, None)
            if candidate is None:
                return
            yield candidate

    @contextmanager
    def measure(self, kind, zone, folder, number):
        start = monotonic()
        before = self.stats.copy()
        try:
            yield
        finally:
            delta = self.stats - before
            total = monotonic()-start
            # Review runs inside candidate enumeration.
            delta['candidate_s'] = max(0.,delta['candidate_s'] - delta['review_s'])
            record = dict(id=int(number), code=kind, zone=zone, total_s=total, **delta)
            for stage in ('candidate_s', 'collision_s', 'planning_s'):
                record.setdefault(stage, 0.)
            with (folder/'route_timing.jsonl').open('a', encoding='utf-8') as log:
                log.write(json.dumps(record, ensure_ascii=False)+'\n')
            print(f'{kind} → {zone} | 계획 {total:.2f}초 | '
                  f'후보 {delta["candidate_s"]:.2f}초, 외곽 검토 {delta["review_s"]:.2f}초, 간섭 {delta["collision_s"]:.2f}초, '
                  f'경로 계산 {delta["planning_s"]:.2f}초 | '
                  f'구간 계산 {delta["calls"]}회, 실패 {delta["errors"]}회 | '
                  f'성공 재사용 {delta["hits"]}회, 실패 중복 생략 {delta["skips"]}회', flush=True)

    def leg(self, fn, planner, joints, goal, angle, distance, *, transit):
        if self.stop is not None and self.stop.is_set():
            raise ValueError('중단 요청')
        key = (id(planner), tuple(joints), tuple(goal.flat), angle, distance, transit)
        if key in self.cache:
            value = self.cache[key]
            if isinstance(value, str):
                self.stats['skips'] += 1
                raise PartialPathError(value)
            self.stats['hits'] += 1
            return deepcopy(value)
        self.stats['calls'] += 1
        try:
            with self.stage('planning_s'):
                result = fn(planner, planner.cart, planner.fk, joints, goal, angle, distance, transit=transit)
        except ValueError as exc:
            self.stats['errors'] += 1
            if isinstance(exc, PartialPathError):
                self.cache[key] = str(exc)
            raise
        self.cache[key] = deepcopy(result)
        return result
