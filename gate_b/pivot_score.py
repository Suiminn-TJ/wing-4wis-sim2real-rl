"""Private post-run CAD scoring. No actor, planner or training job imports this module."""
import math

from gate_a.policy import turn2
from gate_scene.geometry import projected_box
from .actions import OMEGA_MAX, PIVOT_EDGE_MARGIN_M, ROTATION_LIMIT_S, pivot_candidates


def _arc_clearance(surface, route_angle_deg, pose, pivot, arc):
    x,y,_,roll,pitch,yaw=pose
    px,py=.185*pivot[0],.130*pivot[1]
    wx,wy=turn2(px,py,yaw)
    anchor_x,anchor_y=x+wx,y+wy
    # Fixed measured tilt, moving the exact projected collision rectangle around the
    # selected rigid pivot. Bound distance from any unsampled pose to its nearest sample.
    ox,oy,_,_,hx,hy=projected_box(0.,0.,0.,roll,pitch)
    radius=max(math.hypot(ox+sx*hx-px,oy+sy*hy-py) for sx in (-1,1) for sy in (-1,1))
    intervals=max(1,math.ceil(abs(math.degrees(arc))/.25))
    allowance=2*radius*math.sin(abs(arc)/(4*intervals))
    edge=post=math.inf
    for i in range(intervals+1):
        a=yaw+arc*i/intervals
        dx,dy=turn2(-px,-py,a)
        c=surface.clearance(anchor_x+dx,anchor_y+dy,a,route_angle_deg,roll,pitch)
        if not math.isfinite(c["obstacle_m"]) or not math.isfinite(c["edge_m"]):
            raise ValueError("nonfinite independent CAD clearance")
        post=min(post,c["obstacle_m"])
        edge=min(edge,c["edge_m"])
    upper=min(edge,post)
    return dict(clearance_lower_m=upper-allowance,clearance_sampled_m=upper,
                post_lower_m=post-allowance,edge_lower_m=edge-allowance,
                sampled_post_m=post,sampled_edge_m=edge,interval_allowance_m=allowance,samples=intervals+1)


def score_candidates(surface,route_angle_deg,native_pose_xyz_rpy,public_options,turn_rad,masks):
    """Score the two publicly chosen axes at one decision; turn_rad is the *public* target error."""
    pose=tuple(map(float,native_pose_xyz_rpy))
    if (len(pose)!=6 or route_angle_deg not in (-30,-40) or not all(map(math.isfinite,pose))
            or not math.isfinite(turn_rad) or abs(turn_rad)>math.pi+1e-7 or len(masks)!=7
            or any(bit not in (False,True) for bit in masks)):
        raise ValueError("invalid registered pose, route, public target or seven-action mask")
    arc=math.copysign(min(abs(turn_rad),OMEGA_MAX*ROTATION_LIMIT_S),turn_rad)
    out={}
    for action in (3,4):
        opt=public_options[str(action)]
        pivot=tuple(opt["pivot"])
        if pivot not in pivot_candidates(action,turn_rad):
            raise ValueError("recorded axis differs from the public pivot rule")
        margin=float(opt["margin_m"])
        if not math.isfinite(margin):raise ValueError("nonfinite public candidate margin")
        legal=bool(masks[action]) and bool(opt["authorized"]) and margin>=PIVOT_EDGE_MARGIN_M
        row=dict(pivot=list(pivot),arc_rad=arc,public_target_error_rad=float(turn_rad),mask=bool(masks[action]),
                 public_authorized=bool(opt["authorized"]),public_margin_m=margin,legal=legal,
                 geometry_positive=None,safe=False,clearance_lower_m=None)
        if legal:
            row.update(_arc_clearance(surface,route_angle_deg,pose,pivot,arc))
            row["geometry_positive"]=row["clearance_lower_m"]>0.
            row["safe"]=row["geometry_positive"]
        out[str(action)]=row
    return out


def summarize(rows):
    """Rows already belong to the registered P4 window. A candidate and an executed option are distinct units."""
    counters={str(a):dict(candidates=0,legal=0,legal_and_positive=0,positive_target_at_least_1deg=0,
                           positive_target_at_least_3deg=0,selected_action=0,active_matched_axis=0,
                           active_matched_and_cad_positive=0,native_option_yaw_covered=0,native_option_at_least_1deg=0,
                           native_active_yaw_covered=0,native_active_at_least_1deg=0) for a in (3,4)}
    decisions=any_safe=any_nontrivial=0
    for row in rows:
        opts=row["candidates"];decisions+=1
        any_safe+=int(any(opt["safe"] for opt in opts.values()))
        any_nontrivial+=int(any(opt["safe"] and abs(opt["arc_rad"])>=math.radians(3) for opt in opts.values()))
        for action in (3,4):
            r=opts[str(action)];n=counters[str(action)];positive=r["safe"]
            n["candidates"]+=1;n["legal"]+=int(r["legal"]);n["legal_and_positive"]+=int(positive)
            for deg in (1,3):
                n[f"positive_target_at_least_{deg}deg"]+=int(positive and abs(r["arc_rad"])>=math.radians(deg))
            if row["executed_action"]!=action:continue
            n["selected_action"]+=1
            axis=row.get("actual_pivot");active=float(row["option_active_s"])
            if not math.isfinite(active) or active<0.:raise ValueError("invalid Mode-Switch & Handover FSM active duration")
            if axis is None or list(axis)!=r["pivot"] or active<=0.:continue
            n["active_matched_axis"]+=1
            n["active_matched_and_cad_positive"]+=int(positive)
            for stage,key in (("option","native_delta_yaw_rad"),("active","native_active_delta_yaw_rad")):
                delta=row.get(key)
                if delta is None:continue
                if not math.isfinite(delta) or abs(delta)>math.pi+1e-6:raise ValueError("invalid signed native net yaw")
                n[f"native_{stage}_yaw_covered"]+=1
                n[f"native_{stage}_at_least_1deg"]+=int(abs(delta)>=math.radians(1.))
    return dict(decisions=decisions,decisions_with_legal_positive=any_safe,
                decisions_with_legal_positive_target_at_least_3deg=any_nontrivial,by_action=counters,
                source="private native pose with fixed roll/pitch; CAD grid edge and cylinder at <=0.25 degree spacing; subtract intersample footprint displacement. Whole-option net yaw can include Mode-Switch & Handover FSM transitions; active-only yaw is reported with its own coverage.")
