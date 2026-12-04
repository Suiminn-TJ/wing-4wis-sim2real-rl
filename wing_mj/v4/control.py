"""Public SE(2) tracking primitives and a shared short-horizon motion envelope."""

import math

import numpy as np

from wing_mj.v3.route import body, wrap
from .observation import reference_error

MODES = (1, 2, 5, 3, None)
CRUISE, CRAB, OMNI, SPIN, HOLD = range(len(MODES))
YAW_RATE = .30
TURN_RADIUS = .46
CONTROL_PERIOD = .020
ENVELOPE_GAP = .069
CAPTURE_POS = .022
CAPTURE_YAW = math.radians(2.)


def _limit(vector, max_speed):
    return vector * min(1., max_speed / max(math.hypot(*vector), 1e-9))


def integrate(pose, command, duration):
    """Constant body twist integrated on SE(2)."""
    vx, vy, yaw_rate = command
    angle = yaw_rate * duration
    if abs(angle) < 1e-6:
        delta = np.array([vx, vy]) * duration
    else:
        s, c = math.sin(angle), math.cos(angle)
        delta = np.array([s * vx - (1 - c) * vy, (1 - c) * vx + s * vy]) / yaw_rate
    return np.r_[pose[:2] + body(delta, -pose[2]), wrap(pose[2] + angle)]


def terminal_corridor(fixture):
    """Return surveyed centerline clearance for a tight, straight terminal run."""
    if not fixture.travel[-1]:
        return None
    start, end = fixture.knots[-2:]
    if max(abs(wrap(p[2] - fixture.tangent[-1])) for p in (start, end)) > math.radians(5):
        return None
    margin = min(fixture.clearance(p) for p in np.linspace(start, end, 9))
    return margin if margin < .100 else None


def action_mask(fixture, public, leg, *, corridor_margin=None):
    """Authorize options from the current public leg before inference and dispatch."""
    hold = np.array([False, False, False, False, True])
    if not public.valid or not np.isfinite(np.r_[public.pose, public.twist, public.angles, public.rpm]).all():
        return hold

    goal = fixture.knots[leg + 1]
    position = math.dist(public.pose[:2], goal[:2])
    yaw_error = abs(wrap(goal[2] - public.pose[2]))
    terminal = leg == len(fixture.deltas) - 1
    if terminal and position <= CAPTURE_POS and yaw_error <= CAPTURE_YAW:
        return hold
    if terminal and corridor_margin is not None:
        return np.array([False, False, True, False, False])

    if fixture.travel[leg] == 0:
        spin_radius = .040 if public.mode == MODES[SPIN] else .026
        spin = position <= spin_radius and yaw_error > CAPTURE_YAW
        # A confirmed recentering spin stays selected until it reaches the
        # heading gate or moves outside the wider exit band.
        return np.array([False, False, not (spin and public.mode == MODES[SPIN]), spin, True])

    heading = fixture.tangent[leg]
    decoupling = abs(wrap(goal[2] - heading))
    lateral = abs(body(public.pose[:2] - goal[:2], heading)[1])
    entry_limit = .036 if public.mode == MODES[CRUISE] else .024
    trim = terminal and position < .060 and yaw_error > CAPTURE_YAW
    cruise = decoupling <= math.pi / 4 and lateral <= entry_limit and yaw_error <= math.radians(12) and not trim
    crab = yaw_error <= math.radians(5) and not trim
    return np.array([cruise, crab, True, False, True])


def legal_action(mask, proposed):
    if mask[proposed]:
        return proposed
    if mask[OMNI]:
        return OMNI
    if mask[SPIN]:
        return SPIN
    return HOLD


def twist(fixture, public, leg, action, *, corridor_margin=None):
    pose = public.pose
    goal = fixture.knots[leg + 1]
    terminal = leg == len(fixture.deltas) - 1
    capture = CAPTURE_POS if terminal else .012
    gap = goal[:2] - pose[:2]
    distance = math.hypot(*gap)
    yaw = float(wrap(goal[2] - pose[2]))
    if action == HOLD or (terminal and distance <= capture and abs(yaw) <= CAPTURE_YAW):
        return np.zeros(3)
    if terminal and action == OMNI and corridor_margin is not None:
        heading = fixture.tangent[leg]
        along, lateral = body(gap, heading)
        alignment = np.clip(.4 * (corridor_margin - ENVELOPE_GAP), .004, .010)
        forward = np.clip(1.65 * along, -.33, .33) if abs(lateral) <= alignment and abs(yaw) <= .015 else 0.
        planar = np.array([forward, np.clip(2.15 * lateral, -.070, .070)])
        return np.r_[body(planar, wrap(pose[2] - heading)), np.clip(1.6 * yaw, -.16, .16)]
    if fixture.travel[leg] == 0:
        if action == CRUISE:
            return np.zeros(3)
        translation = body(_limit(1.5 * gap, .15), pose[2]) if action != SPIN else (0., 0.)
        omega = np.clip(1.35 * yaw, -YAW_RATE, YAW_RATE) if action in (OMNI, SPIN) else 0.
        return np.array((*translation, omega))

    _, _, _, station, _ = reference_error(fixture, pose, leg)
    u = fixture.deltas[leg, :2] / fixture.travel[leg]
    projection = fixture.knots[leg, :2] + (station - fixture.station[leg]) * u
    velocity = body(1.7 * (gap if distance < .24 else projection - pose[:2] + .43 * u), pose[2])
    if action == OMNI:
        return np.r_[(_limit(velocity, .33) if distance > capture else np.zeros(2)),
                     np.clip(1.6 * yaw, -YAW_RATE, YAW_RATE)]
    if action == CRAB:
        return np.r_[(_limit(velocity, .37) if distance > capture else np.zeros(2)), 0.]
    if action == SPIN:
        return np.array([0., 0., np.clip(1.45 * yaw, -YAW_RATE, YAW_RATE)])

    target = projection + min(.32, math.dist(projection, goal[:2])) * u
    forward, left = body(target - pose[:2], pose[2])
    bearing = math.atan2(left, forward)
    direction = -1. if abs(bearing) > math.pi / 2 else 1.
    steering = wrap(bearing - (math.pi if direction < 0 else 0.))
    speed = min(.53, 1.65 * distance) * max(.14, math.cos(steering) ** 2)
    if distance <= capture:
        return np.zeros(3)
    curvature = 2 * math.sin(steering) / max(.14, math.hypot(forward, left))
    if abs(steering) < .11:
        curvature += 1.35 * yaw / max(.16, speed)
    omega = np.clip(speed * np.clip(curvature, -1 / TURN_RADIUS, 1 / TURN_RADIUS), -YAW_RATE, YAW_RATE)
    return np.array([direction * speed, 0., omega])


def safe_twist(fixture, public, requested, delay_s):
    """Use surveyed public geometry, measured residual motion and a braking rollout."""
    if not np.any(requested):
        return requested
    pose = public.pose
    current = np.array(public.twist, copy=True)
    current[:2] = _limit(current[:2], .65)
    current[2] = np.clip(current[2], -.36, .36)
    latency = delay_s + .06
    if fixture.clearance(pose) > (.38 + latency) * .77 + ENVELOPE_GAP:
        return requested
    for scale in (1., .55, .25):
        aim = scale * requested
        coasting = integrate(pose, current, latency)
        projected = (coasting, integrate(coasting, aim, .16), integrate(coasting, aim, .32))
        if all(fixture.clearance(p) >= ENVELOPE_GAP for p in projected):
            return aim
    return np.zeros(3)


def expert(fixture, public, leg):
    if fixture.travel[leg] == 0:
        if math.dist(public.pose[:2], fixture.knots[leg, :2]) > .030:
            return OMNI
        return SPIN
    yaw = abs(wrap(fixture.knots[leg, 2] - public.pose[2]))
    delta = abs(wrap(fixture.knots[leg, 2] - fixture.tangent[leg]))
    if yaw > math.radians(4.):
        return OMNI
    if math.radians(36) < delta < math.radians(144):
        return CRAB
    if leg == len(fixture.deltas) - 1 and math.dist(public.pose[:2], fixture.knots[-1, :2]) < .16:
        return OMNI
    return CRUISE
