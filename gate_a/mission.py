"""Run predeclared H16 closed-loop comparisons with a separate unprivileged policy."""
import csv
import gzip
import json
import math
import random
from pathlib import Path
import time

from gate_scene.camera import TagCamera
from gate_scene.geometry import TAG, TAG_YAW, route, entry
from .policy import wrap
from .design import shifted

TRACE = ("t,x,y,z,roll,pitch,yaw,est_x,est_y,est_yaw,stage,waypoint,edge_m,obstacle_m,mask,"
         "fl_rad,fr_rad,rl_rad,rr_rad,rpm_max,policy_done,truth_ok,h16_phase,mode,tag_valid,"
         "gyro_present,dx_goal,dy_goal,yaw_err").split(",")


def reset_and_claim(sim,surface,start,angles,mode,rolling=False):
    row=sim.read()
    # Release just our session before placing the next experimental snapshot.
    for _ in range(650):
        if row.stopped and not row.owner and not sim.bus.owner and sim.control.phase=="idle":
            break
        sim.tick(switch="stop")
        row=sim.read()
    else:
        raise RuntimeError(f"previous session did not return ownership: {sim.control.phase}, {row}")
    x,y,yaw=start
    if rolling:
        x,y=shifted((x,y),yaw,-.12,0)
    # Correct the pre-release drop offset using measured pose only while no session owns the plant.
    # This aligns the physical decision plane across treatments, including pitches on a swept wing.
    fixture_x,fixture_y,fixture_yaw=x,y,yaw
    for _attempt in range(4):
        z=surface.height(fixture_x,fixture_y)+.074
        sim.reset_pose(fixture_x,fixture_y,z,fixture_yaw,angles)
        row=sim.read()
        settle_start=row.t
        for _ in range(350):
            if row.t-settle_start>=.8 and row.stopped: break
            sim.tick(switch="stop",mode=mode)
            row=sim.read()
        else:
            raise RuntimeError(f"new fixture never settled: {row}")
        dx,dy=x-row.pose[0],y-row.pose[1]
        dyaw=wrap(yaw-row.pose[5])
        if math.hypot(dx,dy)<.0005 and abs(dyaw)<math.radians(.05): break
        fixture_x+=dx
        fixture_y+=dy
        fixture_yaw+=dyaw
    sim.tick(switch="stop",mode=mode)
    row=sim.read()
    for _ in range(160):
        if sim.control.phase=="drive": break
        sim.tick(mode=mode)
        row=sim.read()
    else:
        raise RuntimeError(f"claim did not reach drive: {sim.control.phase} {sim.control.status}")
    if rolling:
        for _ in range(240):
            if ((row.pose[0]-start[0])*math.cos(yaw)+(row.pose[1]-start[1])*math.sin(yaw))>=-.0005:
                break
            sim.tick(mode=mode,forward=.06/2.52)
            row=sim.read()
        else: raise RuntimeError("preroll failed to cross the frozen decision plane")
    return row


def spec_for(design,kind,method,deg):
    if kind=="route":
        points=route(deg)
        start=[*entry(deg),TAG_YAW]
        return start,dict(kind=kind,method=method,points=points,goal_yaw=math.radians(deg),
                          prior=start,tag=list(TAG),pivot=[0,0])
    case=design["cases"][kind]
    start=case["start"]
    geom=next(m for m in case["methods"] if m["method"]==method)
    return start,dict(kind=kind,method=method,points=[case["goal"][:2]],goal_yaw=case["goal"][2],
                      prior=start,tag=list(TAG),pivot=geom["pivot"])


def tick_option(sim, action):
    mode=action["mode"]
    pivot=tuple(action["pivot"])
    selected=(mode,pivot if mode==4 else None)
    moving=sim.control.phase=="drive" and sim.control.selection==selected
    sim.tick(mode=mode,pivot=pivot,forward=action["forward"] if moving else 0.,
             left=action["left"] if moving else 0.,turn=action["turn"] if moving else 0.)


def drive(sim,policy,sensors,surface,root,design,kind,method,condition,seed,deg):
    wall_begin=time.monotonic()
    start,spec=spec_for(design,kind,method,deg)
    angles=list(map(math.radians,design["steer_deg"][condition]))
    # Both candidates share the same pre-existing selection and idle stream.
    # Common map prior with a bounded seed-indexed error, independent of the post-drop truth.
    prior_rng=random.Random(97131+seed)
    spec["prior"]=[start[0]+prior_rng.uniform(-.012,.012),start[1]+prior_rng.uniform(-.012,.012),
                   wrap(start[2]+prior_rng.uniform(-math.radians(1),math.radians(1)))]
    row=reset_and_claim(sim,surface,start,angles,5,condition=="rolling")
    t0=row.t
    initial_h16=dict(phase=sim.control.phase, selection=sim.control.selection, stopped=row.stopped,
                     stream_active=sim.control.stream is not None, owner_present=bool(row.owner),generation=row.generation)
    initial_pose=row.pose
    initial_angles=row.angles
    initial_rpm=row.rpm
    initial_err=math.hypot(row.pose[0]-start[0],row.pose[1]-start[1])
    same_angles=all(abs(a-b)<=math.radians(1) for a,b in zip(angles,row.angles))
    stationary=max(map(abs,row.rpm))<=.5
    valid=(initial_err<=.002 and abs(wrap(row.pose[5]-start[2]))<=math.radians(.25)
           and same_angles and stationary==(condition!="rolling") and row.fault==False)
    uid=f"{kind}-{abs(deg)}-{method}-{condition}-{seed}"
    trace=Path("traces")/(uid+".csv.gz")
    (root/trace).parent.mkdir(exist_ok=True,parents=True)
    policy.request({"init":spec})
    camera=TagCamera(seed,burst=(t0+1,t0+1.3) if kind=="route" and seed==102 else None)
    start_event=len(sim.events)
    limit_s=135. if kind=="route" else 35.
    samples=0
    minedge=minobs=1e3
    support=[0,0]
    bad=False
    reason="timeout"
    success=False
    truth_since=None
    dock_since=None
    good_dock=False
    switch_t=None
    dock_error=None
    phases=[]
    cloud0=sensors.cloud_frames
    gyro_count=0
    tag_count=0
    windows=[]
    phase_start=t0
    previous_stage=None
    wall_active=time.monotonic()
    deadline=wall_active+max(150.,limit_s*8)
    with gzip.open(root/trace,"xt",compresslevel=2,newline="") as out:
        writer=csv.writer(out)
        writer.writerow(TRACE)
        while True:
            x,y,z,roll,pitch,yaw=row.pose
            packets=camera.tick(row.t,row.pose,surface,deg)
            gyro=sensors.gyro(row.t)
            gyro_count+=gyro is not None
            tag_count+=sum(p["valid"] for p in packets)
            obs=dict(t=row.t,angles=row.angles,rpm=row.rpm,gyro=gyro,tag_samples=packets)
            action=policy.request(obs)
            clr=surface.clearance(x,y,yaw,deg,roll,pitch)
            minedge=min(minedge,clr["edge_m"])
            minobs=min(minobs,clr["obstacle_m"])
            samples+=1
            support[0]+=sum(m==15 for m in row.contact_masks)
            support[1]+=len(row.contact_masks)
            vmax=max(map(abs,row.rpm))
            gx,gy=spec["points"][-1]
            dyaw=wrap(spec["goal_yaw"]-yaw)
            truth_ok=math.hypot(x-gx,y-gy)<=.03 and abs(dyaw)<=math.radians(3) and vmax<=.5
            truth_since=(row.t if truth_since is None else truth_since) if truth_ok else None
            if kind=="route" and switch_t is None:
                dx,dy=x-spec["points"][0][0],y-spec["points"][0][1]
                dock_now=math.hypot(dx,dy)<=.03 and abs(wrap(yaw-TAG_YAW))<=math.radians(3) and vmax<=.5
                dock_since=(row.t if dock_since is None else dock_since) if dock_now else None
                if action["dock_event"]:
                    switch_t=row.t
                    good_dock=dock_since is not None and row.t-dock_since>=.5-1e-7
                    dock_error=[math.hypot(dx,dy),math.degrees(abs(wrap(yaw-TAG_YAW))),
                                0 if dock_since is None else row.t-dock_since]
            point=action["waypoint"]
            stage=f"leg-{point}" if kind=="route" else action["phase"]
            if previous_stage!=stage:
                if previous_stage is not None and phase_start<row.t:
                    windows.append(dict(label=previous_stage,start_t=phase_start,end_t=row.t))
                previous_stage,phase_start=stage,row.t
            if not phases or phases[-1][1]!=sim.control.phase:
                phases.append((row.t,sim.control.phase))
            mask=sum(int(v)<<i for i,v in enumerate(row.contacts))
            writer.writerow([round(row.t,5),*row.pose,*action["estimate"],action["phase"],point,
                             clr["edge_m"],clr["obstacle_m"],mask,*row.angles,vmax,int(action["done"]),
                             int(truth_ok),sim.control.phase,action["mode"],sum(p["valid"] for p in packets),
                             int(gyro is not None),gx-x,gy-y,dyaw])
            if clr["min_m"]<=0: reason="clearance_violation"; bad=True; break
            if row.fault or sim.control.phase in ("blocked","fault_hold","control_lost"):
                reason="control_failure:"+sim.control.phase; bad=True; break
            if action["done"]:
                endpoint=truth_since is not None and row.t-truth_since>=.5-1e-7
                success=endpoint and (kind!="route" or good_dock)
                reason="success" if success else "estimator_termination_failed_truth_gate"
                break
            if row.t-t0>=limit_s or time.monotonic()>deadline: break
            tick_option(sim,action)
            row=sim.read()
    if previous_stage is not None and phase_start<row.t:
        windows.append(dict(label=previous_stage,start_t=phase_start,end_t=row.t))
    sim.tick(switch="stop")
    return dict(id=uid,kind=kind,method=method,seed=seed,condition=condition,route_angle=deg,
                initial_map_prior=spec["prior"],initial_h16=initial_h16,valid_start=valid,start_error_m=initial_err,start_pose=initial_pose,start_angles=initial_angles,
                start_rpm=initial_rpm,start_t=t0,end_t=row.t,elapsed_s=row.t-t0,
                active_wall_s=time.monotonic()-wall_active,episode_wall_s=time.monotonic()-wall_begin,
                geometry_choice=design["cases"].get(kind,{}).get("geometry_choice","route"),
                success=success,reason=reason,min_edge_m=minedge,min_obstacle_m=minobs,
                min_clearance_m=min(minedge,minobs),trace=str(trace),samples=samples,tag_received=tag_count,
                gyro_samples=gyro_count,clouds=sensors.cloud_frames-cloud0,last_cloud_xyz=sensors.valid_points,
                scored_h16_masks=support,fault_or_breach=bad,dock_t=switch_t,dock_error=dock_error,
                final_pose=row.pose,est_final=action["estimate"],final_rpm=row.rpm,phase_times=phases,
                stages=windows,events=[event for event in sim.events[start_event:] if "completed" in event or "command" in event])
