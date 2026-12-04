"""Audit sealed early_finish episodes against the private P1 and P5 gates without rerunning either simulator."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

from gate_b.reward import GAMMA, potential, route_terms
from gate_b.terminal_score import within_truth_tolerance
from gate_scene.geometry import TAG_YAW, route
from .protocol import OUT, RUN

TICK=20_000_000
DWELL=500_000_000


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_frames(path,periods,end):
    # A complete native archive is already validated by the sealed scorer. Retain only the relevant control instants.
    keep=set()
    for first,last in periods:
        keep.update(range(first,last+TICK,TICK))
    keep.add(end)
    values={}
    with gzip.open(path,"rt") as f:
        reader=csv.reader(f)
        header=next(reader)
        ti,xi,yi,ai=(header.index(k) for k in ("sim_ns","x","y","yaw"))
        for row in reader:
            t=int(row[ti])
            if t in keep:
                if t in values:raise ValueError("duplicate native timestamp")
                values[t]=(float(row[xi]),float(row[yi]),float(row[ai]))
    if keep!=set(values):
        raise ValueError(f"missing control instants in native scorer: {sorted(keep-set(values))[:3]}")
    return values


def geometry(xy_yaw,goal,heading):
    x,y,yaw=xy_yaw
    return math.hypot(x-goal[0],y-goal[1]),abs(math.remainder(yaw-heading,math.tau))


def gate_window(rows,last,goal,heading,*,p1):
    measures=[geometry(rows[t],goal,heading) for t in range(last-DWELL,last+TICK,TICK)]
    dist,yaw=map(max,zip(*measures))
    return dict(ok=within_truth_tolerance(dist,yaw,p1=p1),max_mm=1000*dist,max_deg=math.degrees(yaw),
                min_mm=1000*min(x for x,_ in measures))


def p1_bonus(row,poses,points,begin,end,angle,tau,reward):
    phi=[]
    for leg,t in enumerate([begin,end]):
        x,y,yaw=poses[t]
        dist,error=route_terms((x,y),yaw,points,leg,TAG_YAW,angle)
        phi.append(potential(dist,error))
    residual=reward+tau-(GAMMA**tau*phi[1]-phi[0])
    # The global minimum bounds this option's unknown clearance penalty from below.
    lower=-1000.*max(0.,.05-min(row["online_min_clearance_m"],row["min_clearance_m"]))**2
    # Allow 0.10 reward units for the sub-control-period difference between ODE disk and Mode-Switch & Handover FSM reads.
    matches=[bonus for bonus in (0.,15.) if lower-.10 <= residual-bonus <= .10]
    if len(matches)!=1:
        raise ValueError(f"ambiguous P1 business reward {residual} given lower clearance bound {lower}")
    return matches[0],residual,lower


def inspect(root,record):
    trial=(root/record["trace"]).parent
    proof=read(trial/"native-window.json")
    native=trial/proof["source"]
    if sha(native)!=proof["source_sha256"]:
        raise ValueError("native evidence SHA mismatch")
    seal,=[read(x) for x in native.parent.glob("terminal-*.json") if read(x)["generation"]==record["generation"]]
    if seal["outcome"]!=record["reason"] or seal["seed"]!=record["seed"]:
        raise ValueError("terminal identity mismatch")
    source,=[v for v in map(json.loads,(native.parent/"dr-transport.jsonl").read_text().splitlines())
             if v["generation"]==record["generation"]]
    if record["p5_exit_result"]!="centered_and_released":raise ValueError("unexpected early-finish ownership state")
    p1_request=None;p1_end=None
    with (root/record["decisions_log"]).open() as f:
        for item in map(json.loads,f):
            if item["op"]=="request":p1_request=item
            elif item["phase"]==1:p1_end=item;break
    if p1_request is None or p1_end is None:raise ValueError("missing public P1 phase change")
    t0,t1=(round(v["sim_t"]*1e9) for v in (p1_request,p1_end))
    p5=source["delivered_commands"]["exit"]["source_ns"]
    terminal=proof["end_inclusive_ns"]
    ps=native_frames(native,[(t0-DWELL,t1),(p5-DWELL,p5)],terminal)
    points=route(record["route_angle"]); angle=math.radians(record["route_angle"])
    bonus,residual,lower=p1_bonus(record,ps,points,t0,t1,angle,p1_end["tau"],p1_end["reward"])
    p1_pass=bonus==15
    last1=gate_window(ps,t1,points[0],TAG_YAW,p1=True)
    # The option may end after the actual P1 handoff, for example while a delayed command arrives.
    candidates=[gate_window(ps,t,points[0],TAG_YAW,p1=True) for t in range(t0+TICK,t1+TICK,TICK)]
    no_geom=not any(w["ok"] for w in candidates)
    if p1_pass and no_geom:raise ValueError("P1 qualified despite no feasible native geometry window")
    g5=gate_window(ps,p5,points[-1],angle,p1=False)
    final_m,final_yaw=geometry(ps[terminal],points[-1],angle)
    post_ok=within_truth_tolerance(final_m,final_yaw,p1=False)
    sealed_post_ok=within_truth_tolerance(seal["score"]["true_p5_mm"]/1000,seal["score"]["heading_error_rad"],p1=False)
    if post_ok!=sealed_post_ok:raise ValueError("native final pose disagrees with native session check")
    if source["observation"]["min_ns"]!=source["observation"]["max_ns"] or source["observation"]["min_ns"]!=record["delay_ms"]*1_000_000:
        raise ValueError("wrong observation delay")
    rpm_max=None
    if record["controls"]:
        rpm=[]
        with gzip.open(root/record["controls"],"rt") as f:
            for tick in map(json.loads,f):
                t=round(tick["end_s"]*1e9)
                if p5-DWELL<=t<=p5:rpm.append(max(map(abs,tick["measured_rpm"])))
                if t>=p5:break
        if len(rpm)!=26:raise ValueError("incomplete P5 real-wheel-speed window")
        rpm_max=max(rpm)
    if not g5["ok"]:
        dwell=False;rule="native geometry out of bounds within the P5 dwell"
    elif rpm_max is not None:
        dwell=rpm_max<=.5;rule="native geometry and 26 measured wheel-speed frames"
    elif record["delay_ms"]==0:
        # The public 0.5 s hold reads the very same native feedback at zero transport delay.
        dwell=True;rule="native geometry plus mandatory public RPM hold at zero sensor delay"
    elif p1_pass and post_ok:
        dwell=record["reason"]=="success";rule="sealed terminal conjunction resolves dwell after P1 and final pose passed"
    else:
        dwell=None;rule="last delayed RPM samples not retained; geometry alone is insufficient"
    p5_pass=False if not post_ok or dwell is False else dwell
    if record["reason"]=="success":
        if not p1_pass or p5_pass is not True:raise ValueError("reconstruction contradicts successful terminal")
        label="success_positive_control"
    elif record["reason"]!="early_finish":
        raise ValueError("unrecognized audit request")
    elif p1_pass:
        if p5_pass is not False:raise ValueError("early finish without a failing predicate")
        label="P5_only"
    elif p5_pass is True:label="P1_only"
    elif p5_pass is False:label="P1_and_P5"
    else:label="P1_failed_P5_unresolved"
    return dict(method=record["method"],train_seed=record["train_seed"],scenario_seed=record["seed"],
        condition=record["condition"],route_angle=record["route_angle"],layout=record["layout"],delay_ms=record["delay_ms"],
        reason=record["reason"],classification=label,p1_qualified=p1_pass,p1_bonus=bonus,
        p1_reward_residual=round(residual,6),clearance_penalty_lower=round(lower,6),
        p1_start_request_ns=t0,p1_first_patrol_transition_ns=t1,p1_macro_end=p1_end.get("option_end"),
        p1_transition_window_min_mm=last1["min_mm"],p1_transition_window_max_mm=last1["max_mm"],
        p1_transition_window_max_deg=last1["max_deg"],p1_geometry_impossible_in_macro=no_geom,
        p5_public_dwell_complete_ns=p5,p5_native_dwell_geometry_ok=g5["ok"],
        p5_dwell_max_mm=g5["max_mm"],p5_dwell_max_deg=g5["max_deg"],p5_dwell_max_observed_rpm=rpm_max,
        p5_dwell_qualified=dwell,p5_dwell_evidence=rule,p5_handoff_geometry_ok=post_ok,p5_qualified=p5_pass,
        final_true_p5_mm=record["true_p5_mm"],final_yaw_error_deg=math.degrees(final_yaw),
        native_source=str(native.relative_to(root)),native_sha256=proof["source_sha256"],generation=record["generation"])


def run(root,dest,partial=False):
    records=[read(f) for f in root.glob("*/*/attempts/*/attempt-*/sim2sim.json")]
    if not partial and len(records)!=176:raise ValueError(f"waiting for all 176 sealed trials, found {len(records)}")
    early=[r for r in records if r["reason"]=="early_finish"]
    samples=sorted(early,key=lambda r:(r["seed"],r["condition"],r["method"],r["train_seed"] or 0))
    result=[inspect(root,r) for r in samples]
    # Per-case internal positive controls for the diagnosed nominal diagonal scene.
    positives=[inspect(root,r) for r in records if r["seed"]==1617404133 and r["condition"]=="nominal" and r["reason"]=="success"]
    dest.mkdir(parents=True,exist_ok=True)
    groups=Counter(x["classification"] for x in result)
    summary=dict(finalized=len(records),registration=176,complete=len(records)==176,early_finish=len(result),groups=dict(groups),
                 confirmed_p1_misses=sum(not x["p1_qualified"] for x in result),confirmed_p5_misses=sum(x["p5_qualified"] is False for x in result),
                 p5_unresolved=sum(x["p5_qualified"] is None for x in result),nominal_diagonal_positive_controls=positives,
                 evidence="P1 uses raw transition reward minus native SMDP time and shaping with bounded clearance. P5 uses the first exit command source clock, 26 native control instants over 500 ms, release pose, and measured RPM or the frozen terminal conjunction where identifiable. Unobservable delayed RPM tails remain unresolved.",
                 rows=result)
    if result:
        csvp=dest/"early-finish-audit.csv"
        tmp=csvp.with_suffix(".csv.tmp")
        with tmp.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=result[0].keys());writer.writeheader();writer.writerows(result)
        os.replace(tmp,csvp)
    path=dest/"early-finish-audit.json";tmp=path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");os.replace(tmp,path)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("rows","evidence","nominal_diagonal_positive_controls")}))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-root",type=Path,default=RUN/"fast-target")
    p.add_argument("--out",type=Path,default=OUT/"fast")
    p.add_argument("--partial",action="store_true")
    args=p.parse_args();run(args.run_root,args.out,args.partial)
