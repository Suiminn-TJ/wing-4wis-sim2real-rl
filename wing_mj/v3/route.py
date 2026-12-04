"""Source route generator, held-out fixtures and the public body-frame observation."""
from dataclasses import dataclass
from functools import cached_property
import hashlib
import math

import numpy as np

from gate_b.observations import ANGLE_LIMIT, RPM_LIMIT

HORIZON = 3.5
POINTS = 12
STRIDE = .04
WIDTH = 213
DURATION = 135.
FLOOR = .050
GUARD = .053
SURVEY_INSET = .020
FIT_SEEDS = (31001, 31002, 31003)
TARGET_SEEDS = (91001, 91002, 91003, 91004, 91005, 91006)
CONDITIONS = {
    "nominal": (1., 50., 0),
    "friction": (.30, 50., 0),
    "steer": (1., 25., 0),
    "extreme": (.30, 25., 80),
}
LEVELS = (
    (.60, 40., 20, 1.10, 45),
    (.42, 30., 40, .86, 90),
    (.28, 25., 80, .67, 120),
)


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


@dataclass(frozen=True)
class Reference:
    # x, y, unwrapped tangent, signed curvature, left and right half-width.
    samples: np.ndarray
    length: float
    closed_end: bool = False

    @property
    def ds(self):
        return self.length / (len(self.samples) - 1)

    @cached_property
    def fingerprint(self):
        points = self.samples.astype(np.float64, copy=True)
        points[:, :2] -= points[0, :2]
        theta = points[0, 2]
        points[:, :2] = body(points[:, :2], theta)
        points[:, 2] -= theta
        points = np.rint(points * 10000).astype("<i4")
        return hashlib.sha256(points.tobytes() + bytes([self.closed_end])).hexdigest()

    def sample(self, station):
        stations = np.clip(np.asarray(station) / self.ds, 0, len(self.samples) - 1)
        index = np.minimum(stations.astype(int), len(self.samples) - 2)
        blend = np.expand_dims(stations - index, -1)
        return self.samples[index] * (1 - blend) + self.samples[index + 1] * blend

    def project(self, pose, cursor):
        # Restrict the search to continuous progress. Nearby return lanes do not
        # compete with the active route after the first localization.
        lo = max(0, int((cursor - .30) / self.ds))
        hi = min(len(self.samples) - 1, int((cursor + .85) / self.ds) + 1)
        ends = self.samples[lo:hi + 1, :2]
        chords = np.diff(ends, axis=0)
        shift = np.asarray(pose[:2]) - ends[:-1]
        fraction = np.clip(np.sum(shift * chords, axis=1) /
                           np.maximum(1.e-12, np.sum(chords * chords, axis=1)), 0, 1)
        error = shift - fraction[:, None] * chords
        best = np.argmin(np.sum(error * error, axis=1))
        s = (lo + best + fraction[best]) * self.ds
        return min(self.length, float(s))

    @cached_property
    def boundary(self):
        # Sample actual fixture walls at <=20 mm intervals for the native
        # footprint examiner. This array never enters a policy observation.
        p = self.samples
        tangent = np.column_stack((np.cos(p[:, 2]), np.sin(p[:, 2])))
        normal = tangent[:, ::-1] * [-1, 1]
        parts = []
        extension = .44 if self.closed_end else .75
        for side in (1, -1):
            wall = p[:, :2] + side * normal * p[:, (4 if side == 1 else 5), None]
            parts.append(np.vstack((wall[0] - tangent[0] * .75, wall, wall[-1] + tangent[-1] * extension)))
        if self.closed_end:
            parts.append(np.stack((parts[0][-1], parts[1][-1])))
        walls = []
        for part in parts:
            for a, b in zip(part[:-1], part[1:], strict=True):
                count = max(1, math.ceil(np.linalg.norm(b - a) / .020))
                walls.append(np.linspace(a, b, count, endpoint=False))
            walls.append(part[-1][None])
        return np.ascontiguousarray(np.concatenate(walls), dtype=np.float64)


def make_reference(xy, left, right, closed_end=False):
    xy = np.asarray(xy, dtype=np.float64)
    chord = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    keep = np.r_[True, chord > 1.e-7]
    xy = xy[keep]
    if len(xy) < 3 or not np.isfinite(xy).all():
        raise ValueError("a reference requires at least three finite, distinct samples")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    lengths = np.linspace(0, arc[-1], max(3, math.ceil(arc[-1] / STRIDE) + 1))
    space = np.column_stack([np.interp(lengths, arc, dim) for dim in xy.T])
    dx, dy = np.gradient(space, lengths, axis=0).T
    tangent = np.unwrap(np.arctan2(dy, dx))
    curvature = np.gradient(tangent, lengths)
    widths = [np.interp(lengths, arc, np.broadcast_to(w, keep.shape)[keep]) for w in (left, right)]
    samples = np.ascontiguousarray(np.column_stack((space, tangent, curvature, *widths)), dtype=np.float32)
    if not np.isfinite(samples).all() or (samples[:, 4:] <= 0).any():
        raise ValueError("invalid surveyed corridor")
    samples.setflags(write=False)
    return Reference(samples, float(arc[-1]), closed_end)


def _curve(segments, width, skew, closed_end=False, taper=False):
    point = np.zeros(2)
    yaw = 0.
    xy = [point.copy()]
    for distance, degrees in segments:
        ticks = max(2, math.ceil(distance / .014))
        for k in range(ticks):
            frac = (k + .5) / ticks
            heading = yaw + math.radians(degrees) * (.5 - .5 * math.cos(math.pi * frac))
            point += (distance / ticks) * np.array((math.cos(heading), math.sin(heading)))
            xy.append(point.copy())
        yaw += math.radians(degrees)
    xy = np.asarray(xy)
    phase = np.linspace(0, 1, len(xy))
    if taper:
        area = np.clip((phase - .45) / .25, 0, 1)
        whole = width + .26 * (1 - area)
    else:
        whole = width + .22 * np.sin(2 * np.pi * phase) ** 2
    bias = skew * np.sin(3 * np.pi * phase)
    return make_reference(xy, whole / 2 + bias, whole / 2 - bias, closed_end)


def training_route(seed, level):
    if seed in TARGET_SEEDS or not 0 <= level < len(LEVELS):
        raise ValueError("source seed or curriculum level outside the registered split")
    rng = np.random.default_rng(seed)
    _, _, _, width, limit = LEVELS[level]
    sign = int(rng.choice((-1, 1)))
    bend = float(rng.uniform(20, 38))
    turn = sign * float(rng.uniform(45, max(45.00001, limit)))
    turn_length = 1.2 + abs(turn) * .012
    source = [
        (float(rng.uniform(1., 1.7)), 0),
        (1.0, -sign * bend),
        (float(rng.uniform(.7, 1.5)), 0),
        (turn_length, turn),
        (1.0, -sign * bend),
        (1.0, sign * bend),
        (float(rng.uniform(1.0, 2.1)), 0),
    ]
    return _curve(source, width + float(rng.uniform(0, .14)), float(rng.uniform(-.025, .025)))


def target_route(topology, seed):
    if topology not in ("A", "B", "C") or seed not in TARGET_SEEDS:
        raise ValueError("target route outside the registered split")
    rng = np.random.default_rng(seed)
    sign = int(rng.choice((-1, 1)))
    jitter = float(rng.uniform(-.18, .18))
    if topology == "A":
        segments = [(1.2, 0), (1.25, 36 * sign), (1.3, -65 * sign),
                    (1.3, 65 * sign), (1.25, -36 * sign), (1.5 + jitter, 0)]
        return _curve(segments, .76 + jitter * .12, .012)
    if topology == "B":
        direction = sign if seed % 2 else -sign
        segments = [(1.3, 0), (1.75, 90 * sign), (1.05 + jitter, 0),
                    (1.75, 90 * direction), (1.65, 0)]
        return _curve(segments, .93 + jitter * .12, .015)
    segments = [(1.15, 0), (1.2, 34 * sign), (1.2, -34 * sign), (3.5 + jitter, 0)]
    return _curve(segments, .70 + jitter * .12, .016, closed_end=True, taper=True)


def domain(seed, level, native=False):
    if seed in TARGET_SEEDS:
        raise ValueError("held-out seeds are excluded from domain randomization")
    rng = np.random.default_rng(seed)
    lo, rpm, delay, _, _ = LEVELS[level]
    return float(rng.uniform(max(.30, lo) if native else lo, .90)), float(rng.uniform(rpm, 50)), int(rng.integers(delay // 20 + 1)) * 20


def body(world, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray(world) @ np.array(((c, -s), (s, c)))


def telemetry_row(old, new, tau):
    if not 1 <= new.mode <= 5 or not (0 < tau <= DURATION + 1.e-6):
        raise ValueError("invalid confirmed feedback history")
    row = np.zeros(16, dtype=np.float32)
    row[:4] = (new.angles - old.angles) / (2 * ANGLE_LIMIT)
    row[4:8] = (new.rpm - old.rpm) / (2 * RPM_LIMIT)
    row[7 + new.mode] = 1
    row[15] = tau / DURATION
    return np.clip(row, -1, 1)


@dataclass(frozen=True)
class Public:
    pose: np.ndarray
    twist: np.ndarray
    angles: np.ndarray
    rpm: np.ndarray
    mode: int
    valid: bool = True
    side_limit: tuple[float, float] | None = None


def corridor(ref, pose, station, *, surveyed):
    section = ref.sample(station)
    error = body(np.asarray(pose[:2]) - section[:2], section[2])[1]
    heading = wrap(pose[2] - section[2])
    support = .20 * abs(math.cos(heading)) + .25 * abs(math.sin(heading))
    gap = section[4:6] - [error, -error] - support
    if ref.closed_end:
        longitudinal = body(ref.samples[-1, :2] - pose[:2], ref.samples[-1, 2])[0]
        nose = .25 * abs(math.cos(heading)) + .20 * abs(math.sin(heading))
        gap = np.minimum(gap, longitudinal + .44 - nose)
    if surveyed:
        gap -= SURVEY_INSET
    return error, gap


def observation(ref, public, cursor, history):
    if not public.valid or not np.isfinite(np.r_[public.pose, public.twist, public.angles, public.rpm]).all():
        return np.zeros(WIDTH, np.float32), cursor
    station = ref.project(public.pose, cursor)
    section = ref.sample(station)
    error, sides = corridor(ref, public.pose, station, surveyed=True)
    if public.side_limit is not None:
        sides = np.minimum(sides, public.side_limit)
    offsets = np.linspace(HORIZON / POINTS, HORIZON, POINTS)
    stations = station + offsets
    ahead = ref.sample(stations)
    delta = body(ahead[:, :2] - public.pose[:2], public.pose[2])
    valid = stations <= ref.length
    widths = ahead[:, 4:6] - .20 - SURVEY_INSET
    sight = np.ones((POINTS, 2), dtype=bool)
    if public.side_limit is not None:
        sight[:] = np.asarray(public.side_limit) > 0
    guide = np.column_stack((delta / HORIZON, wrap(ahead[:, 2] - public.pose[2]) / np.pi,
                             ahead[:, 3] / 3., np.where(sight, widths, 0.), sight, valid))
    guide[~valid, 4:8] = 0.
    peak = float(np.max(np.abs(ahead[valid, 3]), initial=0.))
    state = np.array((error, wrap(section[2] - public.pose[2]) / np.pi,
                      public.twist[0] / 2.52, public.twist[1] / 2.52, public.twist[2] / .30,
                      (ref.length - station) / ref.length, peak / 3., min(sides), 1.))
    tail = np.zeros((6, 16), dtype=np.float32)
    if len(history):
        tail[-len(history):] = history
    actor = np.concatenate((state, guide.ravel(), tail.ravel()))
    return np.clip(actor, -1, 1).astype(np.float32), station
