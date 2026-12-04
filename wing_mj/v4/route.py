"""Surveyed wing geometry and piecewise SE(2) references for W1–W5."""

from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
import math

import numpy as np

from wing_mj.v3.route import CONDITIONS, body, wrap

FAMILIES = ("W1", "W2", "W3", "W4", "W5")
FIT_SEEDS = (41001, 41002, 41003)
HOLDOUT_SEEDS = tuple(range(94101, 94107))
RESERVED_SEEDS = range(94000, 95000)
LEVELS = (0, 1, 2)
HALF = np.array([.25, .20])
FOOTPRINT_RADIUS = float(np.linalg.norm(HALF))
FLOOR = .050
POSITION_TOLERANCE = .050
YAW_TOLERANCE = math.radians(3)


def _outline(rectangles):
    """Return the exposed segments of an axis-aligned union of deck sections."""
    xs = sorted({rect[i] for rect in rectangles for i in (0, 2)})
    ys = sorted({rect[i] for rect in rectangles for i in (1, 3)})

    def occupied(x, y):
        return any(x0 < x < x1 and y0 < y < y1 for x0, y0, x1, y1 in rectangles)

    edges = []
    for x in xs:
        for a, b in zip(ys, ys[1:]):
            y = (a + b) / 2
            if occupied(x - 1e-7, y) != occupied(x + 1e-7, y):
                edges.append(((x, a), (x, b)))
    for y in ys:
        for a, b in zip(xs, xs[1:]):
            x = (a + b) / 2
            if occupied(x, y - 1e-7) != occupied(x, y + 1e-7):
                edges.append(((a, y), (b, y)))
    return np.array(edges, dtype=np.float64)


def _points(segments):
    points = [np.linspace(a, b, math.ceil(math.dist(a, b) / .010) + 1) for a, b in segments]
    return np.ascontiguousarray(np.unique(np.concatenate(points), axis=0), dtype=np.float64)


def _ray_distance(origins, directions, segments):
    """First intersections along arbitrary survey-frame rays."""
    start = segments[:, 0] - origins[:, None, :]
    edge = segments[:, 1] - segments[:, 0]
    heading = directions[:, None, :]
    cross = heading[..., 0] * edge[:, 1] - heading[..., 1] * edge[:, 0]
    denominator = np.where(abs(cross) > 1e-10, cross, 1.)
    ray = (start[..., 0] * edge[:, 1] - start[..., 1] * edge[:, 0]) / denominator
    segment = (start[..., 0] * heading[..., 1] - start[..., 1] * heading[..., 0]) / denominator
    valid = (abs(cross) > 1e-10) & (ray >= 0) & (segment >= -1e-9) & (segment <= 1 + 1e-9)
    return np.min(np.where(valid, ray, np.inf), axis=1)


@dataclass(frozen=True)
class Fixture:
    family: str
    seed: int
    knots: np.ndarray
    deck: np.ndarray
    obstacles: tuple[np.ndarray, ...]

    @cached_property
    def segments(self):
        edges = [self.deck, *(np.stack((p, np.roll(p, -1, axis=0)), axis=1) for p in self.obstacles)]
        return np.concatenate(edges)

    @cached_property
    def boundary(self):
        return _points(self.segments)

    @cached_property
    def wing_points(self):
        return _points(self.deck)

    @cached_property
    def deltas(self):
        return np.diff(self.knots, axis=0)

    @cached_property
    def travel(self):
        return np.linalg.norm(self.deltas[:, :2], axis=1)

    @cached_property
    def tangent(self):
        headings = np.arctan2(self.deltas[:, 1], self.deltas[:, 0])
        return np.where(self.travel > 0, headings, self.knots[1:, 2])

    @cached_property
    def station(self):
        # Keep position fixed while heading advances through a rotation.
        return np.r_[0., np.cumsum(self.travel + FOOTPRINT_RADIUS * abs(self.deltas[:, 2]))]

    @cached_property
    def fingerprint(self):
        canonical = self.transformed(-self.knots[0, 2], -body(self.knots[0, :2], self.knots[0, 2]))
        polygons = [canonical.knots, canonical.deck, *canonical.obstacles]
        return sha256(b"".join(np.rint(p * 100000).astype("<i4").tobytes() for p in polygons)).hexdigest()

    def transformed(self, yaw, shift):
        knots = self.knots.copy()
        knots[:, :2] = body(knots[:, :2], -yaw) + shift
        knots[:, 2] += yaw
        return Fixture(self.family, self.seed, knots, body(self.deck, -yaw) + shift,
                       tuple(body(p, -yaw) + shift for p in self.obstacles))

    def sample(self, stations):
        """Return xyz-heading pairs as [x, y, desired yaw, tangent, is translating]."""
        raw = np.asarray(stations)
        s = np.clip(raw, 0., self.station[-1])
        i = np.clip(np.searchsorted(self.station, s, side="right") - 1, 0, len(self.deltas) - 1)
        portion = (s - self.station[i]) / np.diff(self.station)[i]
        pose = self.knots[i] + portion[..., None] * self.deltas[i]
        return np.concatenate((pose, self.tangent[i][..., None], (self.travel[i] > 0)[..., None]), axis=-1)

    def project(self, pose, leg):
        """Project within the active leg so return lanes and rotations stay ordered."""
        start, delta = self.knots[leg], self.deltas[leg]
        length = self.travel[leg]
        if length > 0:
            fraction = (pose[:2] - start[:2]) @ delta[:2] / length**2
        else:
            fraction = wrap(pose[2] - start[2]) / delta[2]
        fraction = float(np.clip(fraction, 0, 1))
        return self.station[leg] + fraction * (self.station[leg + 1] - self.station[leg])

    def clearance(self, pose, *, wing_only=False):
        """Conservative footprint margin, with a 5 mm curve-sampling bound."""
        points = self.wing_points if wing_only else self.boundary
        xy = np.maximum(abs(body(points - pose[:2], pose[2])) - HALF, 0.)
        return float(np.min(np.hypot(xy[:, 0], xy[:, 1])) - .005)

    def width(self, sections):
        sections = np.atleast_2d(sections)
        directions = np.column_stack((-np.sin(sections[:, 3]), np.cos(sections[:, 3])))
        return _ray_distance(sections[:, :2], directions, self.segments) + _ray_distance(
            sections[:, :2], -directions, self.segments)

    def wing_margin(self, sections):
        sections = np.atleast_2d(sections)
        delta = self.wing_points[None, :, :] - sections[:, None, :2]
        c, s = np.cos(sections[:, 2, None]), np.sin(sections[:, 2, None])
        x = np.maximum(abs(delta[..., 0] * c + delta[..., 1] * s) - HALF[0], 0.)
        y = np.maximum(abs(-delta[..., 0] * s + delta[..., 1] * c) - HALF[1], 0.)
        return np.min(np.hypot(x, y), axis=1) - .005


def _pillar(x0, y0, x1, y1):
    return np.array(((x0, y0), (x1, y0), (x1, y1), (x0, y1)), dtype=np.float64)


def _wing(family, seed, level):
    rng = np.random.default_rng(seed)
    xscale = rng.uniform(.91, 1.14)
    mirror = rng.choice((-1, 1))
    pad = (2 - level) * .045
    h = rng.uniform(.280, .300) + pad
    pocket = .425 + pad
    pole = rng.uniform(.14, .21)
    start = rng.uniform(1.35, 1.70)
    yaw = math.pi / 2
    obstacles = ()
    if family == "W1":
        edge = rng.uniform(.53, .61)
        stride = rng.uniform(.56, .71)
        passes = int(rng.integers(2, 4))
        path = [(0, 0, 0), (start, 0, 0)]
        for lane in range(passes):
            x = start + lane * stride
            if lane:
                path.append((x, path[-1][1], 0))
            path.append((x, edge if lane % 2 == 0 else -edge, 0))
        far_x, final_lane, _ = path[-1]
        path.append((.42, final_lane, 0))
        deck = [(-.55, -edge - .32 - pad, far_x + .62, edge + .32 + pad)]
    elif family == "W2":
        path = [(0, 0, 0), (start, 0, 0), (start, 0, yaw), (start, 1.50, yaw)]
        deck = [(-.55, -h, start, h), (start - pocket, -pocket, start + pocket, pocket),
                (start - h, 0, start + h, 2.03)]
    elif family == "W3":
        bypass, bay = .62 + rng.uniform(0, .07), .30
        path = [(0, 0, 0), (start, 0, 0), (start, bypass, 0), (start + 1.30, bypass, 0),
                (start + 1.30, bay, 0), (start + 2.30, bay, 0)]
        obstacles = (_pillar(start + .48, -pole, start + .72, pole),
                     _pillar(start + 1.82, -.14, start + 2.77, bay - h),
                     _pillar(start + 1.82, bay + h, start + 2.77, 1.06 + pad))
        deck = [(-.55, -.36 - pad, start + 2.82, 1.12 + pad)]
    elif family == "W4":
        start += 1.20
        turn = start + 2.06
        edge = .54 + rng.uniform(-.045, .045)
        dock_y = 1.60
        path = [(0, 0, 0), (start, 0, 0), (start, -edge, 0), (start + .61, -edge, 0),
                (start + .61, 0, 0), (turn, 0, 0), (turn, 0, yaw),
                (turn, dock_y, yaw), (turn + .57, dock_y, yaw)]
        deck = [(-.55, -edge - .32 - pad, turn, pocket),
                (turn - pocket, -pocket, turn + pocket, pocket),
                (turn - h, 0, turn + h, dock_y + .37 + pad),
                (turn, dock_y - .37 - pad, turn + .91 + pad, dock_y + .37 + pad)]
    else:
        start += .48
        bay = rng.uniform(.53, .60)
        bay_half = rng.uniform(.56, .63) + pad
        path = [(0, 0, 0), (start, 0, 0), (start, bay, 0)]
        deck = [(-.55, -.56 - pad, start + 1.30, bay + .33 + pad)]
        obstacles = (_pillar(start - bay_half - pole, .34 + pad, start - bay_half, bay + .30 + pad),
                     _pillar(start + bay_half, .34 + pad, start + bay_half + pole, bay + .30 + pad))

    # W2 and W4 preserve the registered transverse channel width in both legs.
    if family in ("W2", "W4"):
        xscale = 1.
    scale = np.array([xscale, mirror])
    knots = np.array(path, dtype=np.float64)
    knots[:, :2] *= scale
    knots[:, 2] *= mirror
    return Fixture(family, seed, knots, _outline(deck) * scale, tuple(p * scale for p in obstacles))


def source_fixture(family, seed, level):
    if family not in FAMILIES or seed < 0 or seed in RESERVED_SEEDS or level not in LEVELS:
        raise ValueError("fixture is outside the registered training distribution")
    return _wing(family, seed, level)


def heldout_fixture(family, seed):
    if family not in FAMILIES or seed not in HOLDOUT_SEEDS:
        raise ValueError("fixture is outside the held-out manifest")
    return _wing(family, seed, LEVELS[-1])


def source_domain(seed, level):
    if seed < 0 or seed in RESERVED_SEEDS or level not in LEVELS:
        raise ValueError("domain is outside the registered training distribution")
    rng = np.random.default_rng(seed)
    lo_mu, lo_rpm, max_delay = ((.65, 42, 20), (.44, 32, 40), (.30, 25, 80))[level]
    return float(rng.uniform(lo_mu, 1)), float(rng.uniform(lo_rpm, 50)), int(rng.integers(max_delay // 20 + 1)) * 20
