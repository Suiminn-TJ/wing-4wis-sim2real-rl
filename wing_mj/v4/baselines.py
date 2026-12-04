"""Matched public baseline controllers, including a reversible Mode 1 pose planner."""

from heapq import heappop, heappush
from itertools import count
import math

import numpy as np

from wing_mj.v3.route import body, wrap
from .control import CRAB, CRUISE, HOLD, OMNI, SPIN, TURN_RADIUS, integrate, safe_twist, twist
from .observation import reference_error
from .route import HALF

BASELINES = ("Mode-1-Shuffle", "Mode-1-Direct", "Mode-2-Only", "B2", "B3", "B4")
ARC = .10
STEER = np.array([-1., -.55, 0., .55, 1.]) / TURN_RADIUS
PLAN_MARGIN = .078


def _keys(poses, directions):
    xy = np.rint(poses[:, :2] / .047).astype(np.int32)
    angle = np.rint(poses[:, 2] / math.radians(7.5)).astype(np.int32) % 48
    return [(*p, t, d) for p, t, d in zip(xy, angle, directions, strict=True)]


def _clearances(poses, points):
    delta = points[None, ...] - poses[:, None, :2]
    x, y = delta[..., 0], delta[..., 1]
    c, s = np.cos(poses[:, 2, None]), np.sin(poses[:, 2, None])
    local_x = np.maximum(abs(x * c + y * s) - HALF[0], 0.)
    local_y = np.maximum(abs(-x * s + y * c) - HALF[1], 0.)
    return np.min(local_x ** 2 + local_y ** 2, axis=1)


def shuffle_path(fixture, start, goal, *, expansion_limit=18000):
    """Hybrid A* with reverse arcs, bounded curvature and an inflated swept box."""
    controls = np.array([(direction, direction * curvature) for direction in (1, -1) for curvature in STEER])
    controls = controls[:, [0, 0, 1]]
    controls[:, 1] = 0.
    offsets = np.array([[integrate(np.zeros(3), v, ARC * t) for t in (.25, .5, .75, 1.)] for v in controls])
    directions = controls[:, 0].astype(int)
    ticket = count()
    first = next(ticket)
    states = {first: (np.asarray(start), 0, None, 0., 0.)}
    known = {_keys(np.asarray(start)[None], [0])[0]: 0.}
    frontier = [(0., first)]
    for _ in range(expansion_limit):
        if not frontier:
            break
        _, current = heappop(frontier)
        pose, direction, parent, travelled, _ = states[current]
        if travelled > known[_keys(pose[None], [direction])[0]] + 1e-9:
            continue
        if math.dist(pose[:2], goal[:2]) < .033 and abs(wrap(pose[2] - goal[2])) < math.radians(3.5):
            path = []
            while parent is not None:
                pose, direction, parent, _, curvature = states[current]
                path.append((pose, direction, curvature))
                current = parent
                parent = states[current][2]
            return list(reversed(path))
        possible = offsets.copy()
        possible[..., :2] = body(possible[..., :2], -pose[2]) + pose[:2]
        possible[..., 2] = wrap(possible[..., 2] + pose[2])
        near_delta = fixture.boundary - pose[:2]
        near = fixture.boundary[np.sum(near_delta ** 2, axis=1) < .67 ** 2]
        if len(near):
            clearance_ok = (_clearances(possible.reshape(-1, 3), near) >= (PLAN_MARGIN + .005) ** 2).reshape(-1, 4).all(1)
        else:
            clearance_ok = np.ones(len(controls), dtype=bool)
        ends = possible[:, -1]
        for i, key in enumerate(_keys(ends, directions)):
            if not clearance_ok[i]:
                continue
            reversal = bool(direction and direction != directions[i])
            curvature = controls[i, 2] / directions[i]
            edge = ARC + .155 * reversal + .009 * abs(curvature * TURN_RADIUS) + .008 * (directions[i] < 0)
            distance = travelled + edge
            if distance >= known.get(key, float("inf")):
                continue
            known[key] = distance
            new_id = next(ticket)
            p = ends[i]
            states[new_id] = p, directions[i], current, distance, curvature
            remaining = max(math.dist(p[:2], goal[:2]), TURN_RADIUS * abs(wrap(p[2] - goal[2])))
            heappush(frontier, (distance + 1.70 * remaining, new_id))
    return None


class Mode1Shuffle:
    def __init__(self, cache):
        self.cache = cache
        self.leg = -1
        self.plan = None
        self.index = 0
        self.replans = 0

    def __call__(self, fixture, public, leg):
        pose, goal = public.pose, fixture.knots[leg + 1]
        if leg != self.leg:
            self.leg, self.index, self.replans = leg, 0, 0
            align = abs(wrap(fixture.tangent[leg] - goal[2]))
            self.plan = (None if fixture.travel[leg] and min(align, abs(math.pi - align)) < .10
                         else self._plan(fixture, pose, goal, leg))
        if self.plan is None:
            return twist(fixture, public, leg, CRUISE)
        if not self.plan:
            return np.zeros(3)
        p, direction, curve = self.plan[self.index]
        # Do not roll through the cusp between forward and reverse arcs.
        following = self.index + 1 < len(self.plan)
        cusp = following and self.plan[self.index + 1][1] != direction
        towards = body(p[:2] - pose[:2], p[2])
        if cusp:
            advance = towards[0] * direction < .026 and abs(public.twist[0]) < .050
        else:
            advance = towards[0] * direction < .040
        if advance and following:
            self.index += 1
            p, direction, curve = self.plan[self.index]
            following = self.index + 1 < len(self.plan)
            cusp = following and self.plan[self.index + 1][1] != direction
        approaching = math.dist(pose[:2], p[:2])
        if not following and approaching < .022:
            if (math.dist(pose[:2], goal[:2]) < .023 and abs(wrap(pose[2] - goal[2])) < math.radians(1.9)):
                return np.zeros(3)
            if self.replans < 2:
                self.plan = shuffle_path(fixture, pose, goal, expansion_limit=7000)
                self.index, self.replans = 0, self.replans + 1
                return np.zeros(3)
        if cusp or not following:
            speed = min(.21, max(.055, 1.8 * approaching))
            if cusp and body(p[:2] - pose[:2], p[2])[0] * direction < .018:
                return np.zeros(3)
        else:
            speed = .24
        along = p
        if following and not cusp:
            along = self.plan[self.index + 1][0]
        goal_body = body(along[:2] - pose[:2], pose[2])
        heading_error = wrap(p[2] - pose[2])
        if direction * goal_body[0] > .025:
            curvature = 2 * direction * goal_body[1] / max(.065 ** 2, float(goal_body @ goal_body))
            omega = speed * (curvature + .95 * heading_error)
        else:
            omega = speed * direction * curve
        omega = np.clip(omega, -min(.30, speed / TURN_RADIUS), min(.30, speed / TURN_RADIUS))
        return np.array([direction * speed, 0., omega])

    def _plan(self, fixture, pose, goal, leg):
        nominal = fixture.knots[leg]
        reusable = math.dist(pose[:2], nominal[:2]) < .045 and abs(wrap(pose[2] - nominal[2])) < .045
        if reusable and leg in self.cache:
            return self.cache[leg]
        path = shuffle_path(fixture, nominal if reusable else pose, goal)
        if reusable:
            self.cache[leg] = path or []
        return path or []


class Hysteresis:
    def __init__(self):
        self.last = CRUISE
        self.changed_s = 0.

    def __call__(self, plant):
        fixture, leg, pose = plant.fixture, plant.leg, plant.current.pose
        if fixture.travel[leg] == 0:
            chosen = SPIN if math.dist(pose[:2], fixture.knots[leg, :2]) < .033 else OMNI
        else:
            desired = fixture.knots[leg, 2]
            error = abs(wrap(desired - pose[2]))
            delta = abs(wrap(desired - fixture.tangent[leg]))
            sideways = min(delta, math.pi - delta)
            threshold = math.radians(25 if self.last == CRAB else 50)
            chosen = OMNI if error > math.radians(6) else CRAB if sideways > threshold else CRUISE
        if chosen != self.last and plant.elapsed - self.changed_s >= .70:
            self.last, self.changed_s = chosen, plant.elapsed
        return self.last


def forward_search(plant):
    fixture, public, leg = plant.fixture, plant.current, plant.leg
    start = fixture.project(public.pose, leg)
    scores = []
    for a in (CRUISE, CRAB, OMNI, SPIN, HOLD):
        u = twist(fixture, public, leg, a)
        u = safe_twist(fixture, public, u, plant.domain[2] / 1000)
        future = integrate(public.pose, u, .40)
        _, cross, yaw, next_station, _ = reference_error(fixture, future, leg)
        penalty = 0 if a == HOLD or (1, 2, 5, 3)[a] == public.mode else .045
        margin = fixture.clearance(future)
        score = 5 * (next_station - start) - 28 * cross ** 2 - 5 * yaw ** 2 - penalty
        score -= 9 * max(.088 - margin, 0.)
        scores.append(score)
    return int(np.argmax(scores))
