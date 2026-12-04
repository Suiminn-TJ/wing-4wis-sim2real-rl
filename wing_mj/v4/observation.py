"""Route-local survey observations and the SE(2) reward shared by V4 rollouts."""

import math

import numpy as np

from wing_mj.v3.route import HORIZON, POINTS, SURVEY_INSET, WIDTH as V3_WIDTH, body, wrap
from .route import FLOOR, YAW_TOLERANCE, _ray_distance

WIDTH = V3_WIDTH + 4 * (POINTS + 1) + 5
ADVANCE_M = .035
SPEED_LIMIT = .62


def advance_leg(fixture, pose, leg, *, tolerance=ADVANCE_M):
    end = fixture.knots[leg + 1]
    if leg == len(fixture.deltas) - 1:
        return leg
    if fixture.travel[leg] > 0:
        if math.dist(pose[:2], end[:2]) <= tolerance:
            return leg + 1
    elif abs(wrap(pose[2] - end[2])) < YAW_TOLERANCE and math.dist(pose[:2], end[:2]) <= tolerance:
        return leg + 1
    return leg


def reference_error(fixture, pose, leg):
    station = fixture.project(pose, leg)
    start, end = fixture.station[leg:leg + 2]
    # Sampling just before a joint preserves the incoming direction at its end.
    section = fixture.sample(np.clip(station, start, np.nextafter(end, start)))
    delta = body(np.asarray(pose[:2]) - section[:2], section[3])
    signed = delta[1]
    distance = math.hypot(*delta) if not section[4] else abs(signed)
    return float(signed), distance, float(wrap(section[2] - pose[2])), station, section


def decoupling(sections):
    return np.where(sections[..., 4] > 0, abs(wrap(sections[..., 2] - sections[..., 3])), 0.)


def observation(fixture, public, leg, history):
    if not public.valid or not np.isfinite(np.r_[public.pose, public.twist, public.angles, public.rpm]).all():
        return np.zeros(WIDTH, dtype=np.float32)
    lateral, _, yaw, station, section = reference_error(fixture, public.pose, leg)
    lookahead = station + np.linspace(HORIZON / POINTS, HORIZON, POINTS)
    ahead = fixture.sample(lookahead)
    valid = lookahead <= fixture.station[-1]
    delta = body(ahead[:, :2] - public.pose[:2], public.pose[2])
    footprint_gap = fixture.clearance(public.pose) - SURVEY_INSET

    # Preserve V3's state, lookahead and six feedback row slots as the prefix.
    tangent_delta = wrap(ahead[:, 3] - public.pose[2])
    preview_curvature = np.r_[wrap(ahead[0, 3] - section[3]), wrap(np.diff(ahead[:, 3]))] / (HORIZON / POINTS)
    preview_curvature[ahead[:, 4] == 0] = 0.
    normal = np.column_stack((-np.sin(ahead[:, 3]), np.cos(ahead[:, 3])))
    sides = np.column_stack([_ray_distance(ahead[:, :2], sign * normal, fixture.segments)
                             for sign in (1, -1)])
    sight = np.isfinite(sides) & valid[:, None]
    clearance = np.where(sight, sides - .20 - SURVEY_INSET, 0.)
    guide = np.column_stack((delta / HORIZON, tangent_delta / np.pi, preview_curvature / 3,
                             clearance, sight, valid))
    state = (lateral, wrap(section[3] - public.pose[2]) / np.pi,
             public.twist[0] / 2.52, public.twist[1] / 2.52, public.twist[2] / .30,
             (fixture.station[-1] - station) / fixture.station[-1],
             np.max(abs(preview_curvature[valid]), initial=0.) / 3, footprint_gap, 1.)
    tail = np.zeros((6, 16), dtype=np.float32)
    if history:
        tail[-len(history):] = history

    sections = np.vstack((section, ahead))
    widths = np.r_[fixture.width(section), np.sum(sides, axis=1)]
    desired = np.r_[yaw, wrap(ahead[:, 2] - public.pose[2])]
    wing = fixture.wing_margin(sections) - SURVEY_INSET
    wing[0] = fixture.clearance(public.pose, wing_only=True) - SURVEY_INSET
    extension = np.column_stack((wing, widths / 2.5, desired / np.pi, decoupling(sections) / np.pi))
    extension[1:][~valid] = 0.
    goal = fixture.knots[leg + 1]
    active = np.r_[body(goal[:2] - public.pose[:2], public.pose[2]) / HORIZON,
                   wrap(goal[2] - public.pose[2]) / np.pi, not bool(fixture.travel[leg]),
                   leg == len(fixture.deltas) - 1]
    actor = np.concatenate((state, guide.ravel(), tail.ravel(), extension.ravel(), active))
    return np.clip(actor, -1., 1.).astype(np.float32)


def reward(*, gap, distance, yaw, progress, duration, switches, outcome, stalled=False):
    risk = min(1., max(0., (.080 - gap) / (.080 - FLOOR)))
    # Time is lower priority than a material error (50 mm or 3 degrees).
    fidelity = 2.4 * (distance / .050) ** 2 + 2.4 * (yaw / YAW_TOLERANCE) ** 2
    reward_rate = -.20 - min(fidelity, 240.) - 38. * risk ** 2 - 2.4 * stalled
    terminal = {"success": 45., "timeout": -45., "dock_miss": -65., "protection": -350.,
                "collision": -500., "off_wing": -500., "handover_fault": -350.}
    return 5. * progress + duration * reward_rate - .045 * switches + terminal.get(outcome, 0.)
