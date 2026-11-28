"""Independent one-corner exit test. All other steer angles start at zero."""
import argparse
import json
import math
from pathlib import Path
import time
from .selftest import CloudObserver, Run, SPAWN
from .session import Session


def measure(run, degree, pace):
    s=run.sim
    run.group=f"single_FR_{degree}deg_{pace}x"
    run.stage="fixture"
    run.pacing=None
    run.until(lambda r:r.stopped and not r.owner,switch="stop")
    s.test_rate(0);run.read()
    ordered=(0.,math.radians(degree),0.,0.)
    s.reset_pose(*SPAWN,ordered);run.read()
    run.until(lambda r:r.stopped and not r.fault,switch="stop")
    run.advance(switch="stop");run.until(lambda _:s.control.phase=="drive")
    run.stage="settle"
    hold_t=s.row.t
    run.until(lambda r:r.t-hold_t>=.30)
    initial=list(s.row.angles)
    if max(abs(a-b) for a,b in zip(initial,ordered))>math.radians(.15):
        raise RuntimeError(("measured precondition",initial,ordered))
    wall_start=time.monotonic();t0=s.row.t
    run.pacing=(t0,wall_start,pace) if pace else None
    first_z=None
    peak_rpm=peak_rate=0.
    not_stopped_at=None
    event0=len(s.events)
    run.stage="normal_exit"
    while s.control.phase!="idle":
        if s.row.t-t0>7: raise TimeoutError(s.control.status)
        active=s.control.phase=="set_steering"
        row=run.advance(exiting=True)
        if active:
            peak_rpm=max(peak_rpm,max(map(abs,row.rpm)))
            peak_rate=max(peak_rate,max(map(abs,row.steer_rates)))
            if max(map(abs,row.rpm))>.5 and not_stopped_at is None:
                not_stopped_at=dict(t=row.t,rpm=row.rpm)
        if row.z_active and first_z is None:first_z=row.t
    wall=time.monotonic()-wall_start
    events=s.events[event0:]
    z_start=next((e["t"] for e in events if e.get("command")=="set_steering"),None)
    z_end=next((e["t"] for e in events if e.get("completed")=="Z"),None)
    completed=bool(s.control.centered and not s.row.owner and s.row.stopped and
                   max(map(abs,s.row.angles))<=math.radians(1))
    confirmed=bool(completed and first_z is not None and z_end is not None and
                   first_z-z_start>=.2-1e-8 and z_end-first_z>=.2-1e-8 and max(map(abs,initial))>math.radians(1))
    return dict(corner="FR",initial_deg=degree,pacing_rate=pace,actual_rtf=(s.row.t-t0)/wall,
                initial_angles_rad=initial,final_angles_rad=s.row.angles,completed=completed,confirmed=confirmed,
                considered_stopped_at_entry=True,exit_s=s.row.t-t0,center_command_cap_radps=.5,
                peak_measured_steer_radps=peak_rate,peak_drives_rpm=peak_rpm,
                first_physical_limit_crossing=not_stopped_at,sim_t_center_request=z_start,
                sim_t_physical_steering_enabled=first_z,sim_t_center_complete=z_end,
                reason=s.control.status,events=events)


def lateral(run, label, angle_deg):
    """Pure body-left motion from exactly two prescribed real steering patterns."""
    s=run.sim
    run.pacing=None
    run.group="lateral_"+label;run.stage="fixture"
    run.until(lambda r:r.stopped and not r.owner,switch="stop")
    s.test_rate(0);run.read()
    initial=[math.radians(v) for v in angle_deg]
    s.reset_pose(*SPAWN,initial);run.read()
    run.until(lambda r:r.stopped and not r.fault,switch="stop")
    run.advance(switch="stop")
    run.until(lambda _:s.control.phase=="drive" and s.control.selection==(5,None),mode=5)
    settle_t=s.row.t
    run.until(lambda r:r.t-settle_t >= .30,mode=5)
    if max(abs(a-b) for a,b in zip(s.row.angles,initial))>math.radians(.15):
        raise RuntimeError("initial lateral-test geometry out of tolerance")
    start=s.row
    x,y,_,_,_,yaw=start.pose
    def displacement(row):
        dx,dy=row.pose[0]-x,row.pose[1]-y
        return (math.cos(yaw)*dx+math.sin(yaw)*dy,-math.sin(yaw)*dx+math.cos(yaw)*dy)
    event0=len(s.events)
    first_drive=None
    common=None
    run.stage="pure_left"
    row=start
    while displacement(row)[1]<.10 and row.t-start.t<5.:
        row=run.advance(**run.units.encode(5,left_mps=.1008))
        if s.control.phase!="drive" or row.fault:
            raise RuntimeError(("H16 stream interrupted",s.control.status))
        if first_drive is None and max(map(abs,row.rpm))>.5:
            first_drive=row.t-start.t
        if common is None and row.t-start.t>=.60-1e-8:
            common=dict(t=row.t-start.t,angles=row.angles,targets=row.angle_targets,
                        drive_rpm=row.rpm,target_rpm=row.drive_targets,
                        displacement_body_xy_m=displacement(row))
    goal_met=displacement(row)[1]>=.10
    goal_t=row.t-start.t
    goal_delta=displacement(row)
    run.stage="brake"
    run.advance(mode=1)
    run.until(lambda r:r.stopped and s.control.phase=="drive" and s.control.selection==(1,None),mode=1)
    end=s.row
    if common is None: raise RuntimeError("common-time sample missing")
    run.advance(switch="stop")
    run.until(lambda r:s.control.phase=="idle" and not r.owner and not s.bus.owner and r.stopped,switch="stop")
    return dict(label=label,preset_angle_deg=angle_deg,initial_pose=start.pose,
                measured_initial_angle_rad=start.angles,initial_drive_rpm=start.rpm,
                initial_drive_target_rpm=start.drive_targets,measured_initial_contacts=start.contacts,
                commanded_twist_ref=(0.,.04*s.tuning[0],0.,0.,0.),mode=5,
                common_time=common,first_drive_s=first_drive,goal_met=goal_met,
                time_to_0p10m_lateral_s=goal_t,body_xy_at_goal_m=goal_delta,
                stop_time_from_first_command_s=end.t-start.t,stopped_displacement_body_xy_m=displacement(end),
                stopped_yaw_change_rad=math.atan2(math.sin(end.pose[5]-yaw),math.cos(end.pose[5]-yaw)),
                stop_confirmed=end.stopped,events=s.events[event0:])


def compare_lateral(results):
    a,b=results
    def projected(trial):
        r=trial["common_time"]
        return [(v*math.cos(q),v*math.sin(q)) for q,v in zip(r["targets"],r["target_rpm"])]
    va,vb=projected(a),projected(b)
    signs=(-1,1,1,-1)
    ta,tb=a["common_time"]["target_rpm"],b["common_time"]["target_rpm"]
    ma,mb=a["common_time"]["drive_rpm"],b["common_time"]["drive_rpm"]
    projection_error=max(math.dist(x,y) for x,y in zip(va,vb))
    return dict(n_pairs=1,physical_goal_lateral_m=.10,common_elapsed_sim_s=.60,
                max_target_wheel_xy_difference_rpm=projection_error,
                same_commanded_wheel_vectors=projection_error<1e-7,
                expected_target_rpm_sign_flips=all(sign*aa*bb>0 for sign,aa,bb in zip(signs,ta,tb)),
                expected_actual_rpm_sign_flips=all(sign*aa*bb>0 for sign,aa,bb in zip(signs,ma,mb)),
                largest_measured_rpm_magnitude_difference=max(abs(abs(x)-abs(y)) for x,y in zip(ma,mb)),
                flip_indices=[0,3],goal_b_minus_a_s=b["time_to_0p10m_lateral_s"]-a["time_to_0p10m_lateral_s"],
                stop_b_minus_a_s=b["stop_time_from_first_command_s"]-a["stop_time_from_first_command_s"],
                common_measured_lateral_b_minus_a_m=b["common_time"]["displacement_body_xy_m"][1]-a["common_time"]["displacement_body_xy_m"][1],
                goal_met_both=all(t["goal_met"] and t["stop_confirmed"] for t in results))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("socket");ap.add_argument("output",type=Path)
    args=ap.parse_args()
    cloud=CloudObserver()
    data=dict(plan="FR-only +15 deg and +2 deg; all other angles 0. At rest without a previous velocity stream. All three real clock regimes for both angles.", trials=[])
    try:
        with Session(args.socket) as s:
            run=Run(s,args.output)
            try:
                run.read()
                for degree in (15.,2.):
                    for pace in (.5,1.,0.):
                        r=measure(run,degree,pace)
                        data["trials"].append(r)
                        print(json.dumps({k:v for k,v in r.items() if k!="events"},ensure_ascii=False),flush=True)
                data["lateral_negative_control"]=[
                    lateral(run,"all_plus_90",[90.,90.,90.,90.]),
                    lateral(run,"diagonal_flips",[-90.,90.,90.,-90.])]
                data["lateral_comparison"]=compare_lateral(data["lateral_negative_control"])
            finally:run.trace.close()
    finally:
        cloud.close()
        data["ray_valid_frames"]=cloud.valid_frames
        (args.output/"results.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    if not cloud.valid_frames:raise RuntimeError("no valid CPU ray samples")


if __name__=="__main__":main()
