"""Replay a sealed development smoke using its public stream and the incident P5 heading law."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from ..onboard_pose import ROUTE_FINAL_TURN_RAD, terminal_fraction
from .fit import save_json
from .fsm import goal
from .model import FULL_S, estimate_time, option, project, wrap
from .policy import load_policy, sha


def archived_fraction(d):
    # Smoke01 capture was made before the reference change.
    u=min(1.,max(0.,(.20-d)/(.20-.03)))
    return u*u*(3.-2.*u)


def yaw_corrected(x):
    current=x.copy()
    gx,gy,e=goal(current)
    d=math.hypot(gx,gy)
    delta=ROUTE_FINAL_TURN_RAD*(terminal_fraction(d,ROUTE_FINAL_TURN_RAD)-archived_fraction(d))
    err=wrap(e+delta)
    current[38:40]=math.sin(err),math.cos(err)
    return current


def replay(folder,p):
    sources=folder/"decisions.jsonl"
    records=[json.loads(line) for line in sources.open()]
    engine=next(f for f in folder.glob("engine-*") if f.is_dir())
    public_pose=engine/"public-pose.csv"
    with public_pose.open() as f:
        poses=np.array([(float(v["sim_s"]),float(v["nav_yaw"])) for v in csv.DictReader(f)])
    t0=records[0]["sim_t"]
    pivots=[]; final=[]; action_times=Counter()
    for req,ans in zip(records[::2],records[1::2],strict=True):
        x=np.asarray(req["public"],dtype=np.float32)
        mask=np.asarray(req["masks"],dtype=bool)
        d=math.hypot(*goal(x)[:2])
        a=req["executing"]
        action_times[a]+=ans["tau"]
        last=x[27]>.5 and max(abs(x[34:36]-x[36:38]))<.001
        if a in (3,4):
            i,j=[np.argmin(abs(poses[:,0]-r["sim_t"])) for r in (req,ans)]
            pivots.append(dict(elapsed_s=req["sim_t"]-t0,tau_s=ans["tau"],action=a,d_to_current_m=d,final_leg=bool(last),
                        heading_error_deg=math.degrees(goal(x)[2]),nav_yaw_change_deg=math.degrees(wrap(poses[j,1]-poses[i,1])),
                        event=ans["option_end"],recorded_mask=mask.tolist()))
        if not last or d>.11:
            continue
        z=yaw_corrected(x)
        chosen=p.act(z,mask)
        old=option(z,a)
        q=option(z,chosen)
        tau=estimate_time(q,p.coefficients)
        end,_=project(z,mask,q,tau)
        new_d=math.hypot(*goal(end)[:2])
        # The candidate heading increment must use *its own* endpoint rather
        # than the recorded endpoint of the historic action.
        expected=ROUTE_FINAL_TURN_RAD*(terminal_fraction(new_d,ROUTE_FINAL_TURN_RAD)-terminal_fraction(d,ROUTE_FINAL_TURN_RAD))
        final.append(dict(elapsed_s=req["sim_t"]-t0,d_to_p5_m=d,recorded_error_deg=math.degrees(goal(x)[2]),
                     current_schedule_error_deg=math.degrees(goal(z)[2]),recorded_action=a,recorded_duration_s=ans["tau"],
                     current_forecast_of_recorded_action_s=estimate_time(old,p.coefficients),current_choice=chosen,
                     current_predicted_d_m=new_d,current_predicted_error_deg=math.degrees(goal(end)[2]),
                     scheduled_yaw_increment_deg=math.degrees(expected)))
    native=json.loads((folder/"terminal.json").read_text())
    return dict(seed=int(folder.parent.name),sources={p.name:sha(p) for p in (sources,public_pose,folder/"terminal.json")},
                reason=native["reason"],actual_extra_stops=native["physics"]["extra_stops"],actual_A6_s=action_times[6],
                actual_macro_durations={str(a):s for a,s in sorted(action_times.items())},actual_pivots=pivots,within_11cm=final)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke",type=Path,required=True)
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    p=load_policy(args.model)
    cases=[replay(args.smoke/"attempts"/str(seed)/"attempt-01",p) for seed in range(381001,381004)]
    lock=[r for r in cases[0]["within_11cm"] if r["d_to_p5_m"]<.017 and r["recorded_action"]==1 and abs(r["recorded_error_deg"])>80]
    assert lock and all(r["current_choice"]!=1 for r in lock)
    assert all(r["current_forecast_of_recorded_action_s"]>=min(1.4,FULL_S-r["elapsed_s"])-.021 for r in lock)
    report=dict(scope="closed historical development records. Re-evaluated choices and times are open-loop model forecasts; only the original recorded requests physically ran.",
         model_sha256=sha(args.model),smoke_model_sha256=sha(args.smoke/"bundles/B4/static/model.json"),
         capture_assumption="Smoke01 used original 0.20m→0.03m smoothstep; recompute only public heading per new route schedule at exactly the same recorded position.",
         locked_snapshots=len(lock),changed_from_A1=sum(r["current_choice"]!=1 for r in lock),cases=cases)
    save_json(args.out,report)
    print(json.dumps({k:v for k,v in report.items() if k in ("model_sha256","locked_snapshots","changed_from_A1")}))


if __name__=="__main__":
    main()
