"""Duration-aware return estimation and continuous route potential (metres, radians, sim seconds)."""
import math
import numpy as np

GAMMA = .99
LAMBDA = .95
REFERENCE_S = 1.
ROUTE_LIMIT_S = 135.
LOCAL_LIMIT_S = 35.
TERMINAL_BONUS = {"success": 40., "collision": -50., "off_wing": -50.,
                  "timeout": -20., "safety_stop": -20., "handover_fsm_fault": 0., "early_finish": 0.}


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def route_terms(xy, yaw, points, leg, p1_heading, patrol_heading):
    """Unwrap the two mission phases at the same physical pose for finite P1 tolerance."""
    p = np.asarray(points, dtype=float)[:, :2]
    xy = np.asarray(xy, dtype=float)
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if not 0 <= leg < len(p) or np.any(lengths <= 0):
        raise ValueError("bad leg or repeated planned waypoint")
    dock_dist = float(np.linalg.norm(xy - p[0]))
    approach = float(lengths.sum()) + dock_dist
    if leg == 0:
        return approach, wrap(p1_heading-yaw)
    segment = p[leg]-p[leg-1]
    along = np.clip(float((xy-p[leg-1]) @ segment) / lengths[leg-1], 0., lengths[leg-1])
    remaining = float(lengths[leg-1:].sum()-along)
    if leg == 1:
        # The accepted P1 pose can be anywhere inside 30 mm. Both phase expressions
        # coincide throughout this disk. Fade out that boundary correction over 100 mm.
        fraction = min(1., max(0., (dock_dist-.030)/.100))
        blend = fraction*fraction*(3.-2.*fraction)
        remaining = (1-blend)*approach+blend*remaining
        patrol_heading = p1_heading + blend*wrap(patrol_heading-p1_heading)
    return remaining, wrap(patrol_heading-yaw)


def potential(remaining_m, heading_rad):
    if not math.isfinite(remaining_m) or remaining_m < 0 or not math.isfinite(heading_rad):
        raise ValueError("invalid potential input")
    return -remaining_m/.22-abs(wrap(heading_rad))/.30


def transition_reward(tau_s, before_phi, after_phi, min_clearance_m, p1_first, outcome):
    if tau_s <= 0 or not all(math.isfinite(x) for x in (tau_s,before_phi,after_phi,min_clearance_m)):
        raise ValueError("nonpositive duration or nonfinite score")
    if outcome is not None and outcome not in TERMINAL_BONUS:
        raise ValueError(f"unknown terminal reason {outcome!r}")
    discount = GAMMA**(tau_s/REFERENCE_S)
    shaping = discount*(after_phi if outcome is None else 0.)-before_phi
    components = {"time": -tau_s, "shaping": shaping,
                  "clearance": -1000.*max(0., .050-min_clearance_m)**2,
                  "p1": 15.*bool(p1_first), "terminal": TERMINAL_BONUS.get(outcome, 0.)}
    return sum(components.values()), components


def smdp_gae(rewards, values, next_values, durations, terminated, episode_ends,
             gamma=GAMMA, lam=LAMBDA, reference_s=REFERENCE_S):
    """All arrays have shape [time, env] (or [time]); last next_value is explicit."""
    r,v,v1,t = [np.asarray(x,dtype=np.float64) for x in (rewards,values,next_values,durations)]
    term,end = [np.asarray(x,dtype=bool) for x in (terminated,episode_ends)]
    if any(x.shape != r.shape for x in (v,v1,t,term,end)) or r.ndim not in (1,2) or not len(r):
        raise ValueError("GAE arrays must share a nonempty time axis")
    if not all(np.all(np.isfinite(x)) for x in (r,v,v1,t)) or np.any(t<=0) or np.any(term & ~end):
        raise ValueError("invalid SMDP data or inconsistent boundaries")
    if not (0 < gamma <= 1 and 0 <= lam <= 1 and reference_s>0):
        raise ValueError("invalid discount parameters")
    exponent = t/reference_s
    delta = r + np.power(gamma,exponent)*(~term)*v1-v
    trace = np.power(gamma*lam,exponent)*(~end)
    adv = np.empty_like(r)
    next_adv = np.zeros_like(r[-1])
    for k in reversed(range(len(r))):
        next_adv = delta[k]+trace[k]*next_adv
        adv[k] = next_adv
    return adv, adv+v
