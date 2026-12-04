"""Seven event-aligned Mode-Switch & Handover FSM options. Body x forward, y left; sector 0 faces forward."""
from functools import lru_cache
import math
import numpy as np

from .observations import vector
from .onboard_pose import LINE_LATERAL_M, LINE_YAW, MODE1_TRANSLATION_DEADBAND_M, RUN_IN_M

MODE = (1,2,3,4,4,5,None)
ROTATION = (2,3,4)
ROTATION_LIMIT_S = 3.
ROTATION_END_RAD = math.radians(3)
MOVE_LIMIT_S = 1.5
OMEGA_MAX = .30
PIVOT_EDGE_MARGIN_M = .0092
_HALF = (.25,.20)
_CORNERS = ((.25,.20),(.25,-.20),(-.25,.20),(-.25,-.20))


def turn_error(public):
    if public["phase"]==0:
        return float(public["p1"][2])
    return float(public["heading_rad"])


def _sector_gain(x,y,i):
    """Maximum support increase over every direction in a 45-degree lidar sector."""
    lo=(i-.5)*math.pi/4
    hi=(i+.5)*math.pi/4
    mid=i*math.pi/4
    intervals=((lo,mid),(mid,hi))
    gain=0.
    for a,b in intervals:
        c=(a+b)/2
        dx=x-math.copysign(_HALF[0],math.cos(c))
        dy=y-math.copysign(_HALF[1],math.sin(c))
        best=math.atan2(dy,dx)
        best+=round((c-best)/(2*math.pi))*2*math.pi
        candidates=(a,b,best) if a<=best<=b else (a,b)
        gain=max(gain,*(dx*math.cos(q)+dy*math.sin(q) for q in candidates))
    return gain


@lru_cache(maxsize=1024)
def _sweep(pivot,angle_deg):
    px,py=pivot[0]*.185,pivot[1]*.130
    delta=math.radians(angle_deg)
    n=max(1,math.ceil(abs(angle_deg)/2))
    gains=np.zeros(8,dtype=float)
    for j in range(n+1):
        a=delta*j/n
        c,s=math.cos(a),math.sin(a)
        for cx,cy in _CORNERS:
            x=px+c*(cx-px)-s*(cy-py)
            y=py+s*(cx-px)+c*(cy-py)
            gains=np.maximum(gains,[_sector_gain(x,y,i) for i in range(8)])
    turn_radius=max(math.hypot(x-px,y-py) for x,y in _CORNERS)
    return gains+turn_radius*abs(delta)/(2*n)


def pivot_candidates(action,theta):
    if action not in (3,4):
        return ((0,0),)
    primary=((1,1) if theta>=0 else (-1,-1)) if action==3 else ((1,-1) if theta>=0 else (-1,1))
    return primary,(primary[0],0)


def pivot_options(public, grid, now, pose):
    """Compute mask inputs inside the public sensor broker, separately from the 52 actor slots."""
    requested = turn_error(public)
    arc = math.copysign(min(abs(requested),ROTATION_LIMIT_S*OMEGA_MAX),requested)
    options = {}
    for action in (3,4):
        candidates = [(p,grid.sweep(now,pose,p,arc)) for p in pivot_candidates(action,requested)]
        # Keep a corner unless only its axle midpoint has observable clearance.
        choice = next(((p,r) for p,r in candidates if r["authorized"] and r["observable"]),None)
        if choice is None:
            choice = max(candidates,key=lambda item:item[1]["covered_fraction"])
        pivot,check = choice
        options[str(action)] = dict(pivot=list(pivot),authorized=check["authorized"] and check["observable"],
                                    margin_m=check["margin_m"],detail=check,
                                    candidates=[dict(pivot=list(p),**r) for p,r in candidates])
    return options


def pivot_and_margin(public,action,options=None):
    if options is not None:
        option=options[str(action)]
        return tuple(option["pivot"]),float(option["margin_m"] if option["authorized"] else -1.)
    requested=turn_error(public)
    sweep=math.copysign(min(abs(requested),ROTATION_LIMIT_S*OMEGA_MAX),requested)
    deg=int(math.copysign(math.ceil(abs(math.degrees(sweep))),sweep))
    available=vector(public["sectors"],8)
    choices=pivot_candidates(action,requested)
    margins=[float(np.min(available-_sweep(p,deg))) for p in choices]
    # Keep the specified corner by default; a mid-axle is a deterministic fallback.
    for p,m in zip(choices,margins):
        if m>=PIVOT_EDGE_MARGIN_M:
            return p,m
    best=int(np.argmax(margins))
    return choices[best],margins[best]


def progress_mask(mask, error_rad, final, distance_m, settled):
    """Intersect motion/clearance permissions with public option stopping conditions."""
    if abs(error_rad)<ROTATION_END_RAD:
        mask[2:5]=False
    mode1_dead_zone=final and distance_m<MODE1_TRANSLATION_DEADBAND_M
    if mode1_dead_zone:
        mask[0]=False
    # The longitudinal reserve is approached asymptotically. Use the existing
    # docking line tolerance so measured jitter outside 60 mm cannot reopen A1.
    if final and distance_m<=RUN_IN_M+LINE_LATERAL_M and abs(error_rad)>LINE_YAW:
        mask[1]=False
    # A settled chassis may hold only when its controller has no legal motion.
    mask[6]=not settled or not mask[:6].any()
    return mask


def actor_progress_mask(actor, mask):
    """Apply the public stopping conditions to a recorded fixed-scale actor frame."""
    x=np.asarray(actor)
    legal=np.asarray(mask,dtype=bool).copy()
    if x.shape!=(100,) or legal.shape!=(7,):
        raise ValueError("expected actor[100] and mask[7]")
    if x[27]>.5:
        last=bool(np.array_equal(x[34:36],x[36:38]))
        return progress_mask(legal,math.atan2(x[38],x[39]),last,
                             math.hypot(float(x[34]),float(x[35]))*8,x[19]>.5)
    return progress_mask(legal,math.atan2(x[30],x[31]),False,0.,x[19]>.5)


def action_mask(public,options=None,*,fixed_action=None):
    mask=np.ones(7,dtype=bool)
    for act in (3,4):
        _,margin=pivot_and_margin(public,act,options)
        mask[act]=margin>=PIVOT_EDGE_MARGIN_M
    if fixed_action is not None:
        if fixed_action not in (0,5):
            raise ValueError("fixed modes provide only A0 or A5")
        mask[:6] &= np.arange(6)==fixed_action
    # Only P5 repeats its waypoint in both lookahead slots; at P1 the
    # unused lookahead slots can be identical as well.
    near_x,near_y,next_x,next_y=public["lookahead"]
    final=bool(public["phase"] and near_x==next_x and near_y==next_y)
    return progress_mask(mask,turn_error(public),final,math.hypot(near_x,near_y),public["settled"])


def stop_event(action,active_s,*,error_rad,waypoint=False,corner=False,alert=False,
               p1_qualified=False,settled_duration_s=0.,executing=True):
    """active_s covers only execution in the selected mode. Total SMDP tau includes Mode-Switch & Handover FSM."""
    if action not in range(7) or not math.isfinite(active_s) or active_s<0:
        raise ValueError("events require a valid option and a nonnegative active duration")
    if action==6:
        return "settled" if settled_duration_s>=.2-1e-8 else None
    if alert:
        return "clearance_alert"
    if not executing:
        return None
    if action in ROTATION:
        if abs(error_rad)<ROTATION_END_RAD:
            return "heading"
        return "rotation_limit" if active_s>=ROTATION_LIMIT_S-1e-8 else None
    if executing and p1_qualified:
        return "p1_dwell"
    if executing and waypoint:
        return "waypoint"
    if executing and corner:
        return "corner_window"
    return "translation_limit" if active_s>=MOVE_LIMIT_S-1e-8 else None
