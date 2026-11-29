"""Read sealed P1 decisions and replay only the camera clock, with every exposure accepted."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from gate_scene.camera import TagCamera
from gate_scene.geometry import P1, TAG_YAW

PERIOD_NS=20_000_000
FRESH_NS=220_000_000
HORIZON_S=135
ROOT=Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class FlatSurface:
    """Geometry is unused for the all-hit timing bound. Keep the camera RNG untouched."""
    def normal(self,*args):
        return np.array([0.,0.,1.])

    def height(self,*args):
        return 0.

    def occluded(self,*args):
        return False


@lru_cache(maxsize=None)
def captures(seed):
    camera=TagCamera(seed)
    surf=FlatSurface()
    frames=[]
    # Use the production 10 Hz scheduler, processing jitter, drop and Gaussian RNG draws.
    # Ignore valid below to obtain an optimistic, geometry-independent arrival schedule.
    for tick in range(HORIZON_S*50+16):
        now_ns=tick*PERIOD_NS
        for packet in camera.tick(now_ns/1e9,(0.,0.,0.,0.,0.,0.),surf,-30):
            sample=round(packet["sample_t"]*1e9)
            frames.append((sample,now_ns))
    if not frames or any(t!=i*100_000_000 or (received-t) not in (80_000_000,100_000_000)
                         for i,(t,received) in enumerate(frames)):
        raise ValueError("unexpected camera acquisition or quantized processing grid")
    return frames


def timing(seed,delay,origin_ns,mission_start_ns,end_ns):
    latest=None
    schedule={ready+delay*1_000_000:stamp for stamp,ready in captures(seed)}
    by_stamp={}
    best=[0,0]
    begin=[None,None]
    durations=set()
    for now in range(origin_ns,end_ns+1,PERIOD_NS):
        offset=now-origin_ns
        if offset in schedule:
            latest=origin_ns+schedule[offset]
            durations.add((now-latest)//1_000_000)
        if now<mission_start_ns:
            continue
        first=latest is not None
        # Both arithmetic forms are included: the frozen implementation uses float
        # seconds; the upper bound grants the threshold tick in exact nanoseconds.
        same=first and now/1e9-latest/1e9<=.22
        ideal=first and now-latest<=FRESH_NS
        if same and not ideal:
            raise ValueError("optimistic integer bound failed")
        by_stamp[now]=latest
        for i,flag in enumerate((same,ideal)):
            if not flag:
                begin[i]=None
                continue
            if begin[i] is None:
                begin[i]=now
            best[i]=max(best[i],now-begin[i])
    return dict(max_all_hit_production_ms=best[0]//1_000_000,
                max_all_hit_inclusive_ms=best[1]//1_000_000,
                sample_to_board_ms=sorted(durations)),by_stamp


def scenario(root,group,r,delay):
    trial=(root/group/r["trace"]).parent
    proof=json.loads((trial/"native-window.json").read_bytes())
    engine=(trial/proof["source"]).parent
    d,=[json.loads(l) for l in (engine/"dr-transport.jsonl").read_text().splitlines()
        if json.loads(l)["generation"]==r["generation"]]
    origin=d["observation"]["first_pairs_ns"][0][0]
    start,end=proof["start_exclusive_ns"],proof["end_inclusive_ns"]
    if d["observation"]["min_ns"]!=delay*1_000_000 or d["observation"]["max_ns"]!=delay*1_000_000:
        raise ValueError("wrong delivered one-way transport")
    clock,latest=timing(r["seed"],delay,origin,start,end)
    journal=trial/"decisions.jsonl"
    frames=[]
    transition_s=None
    for line in journal.read_bytes().splitlines():
        q=json.loads(line)
        if q["op"]=="transition" and q["phase"]==1 and transition_s is None:
            transition_s=q["sim_t"]-start/1e9
        if q["op"]!="request" or q["public"][27]>.5:
            continue
        x=q["public"]
        now=round(q["sim_t"]*1e9)
        tag=bool(x[32]>.5)
        newest=latest[now]
        if tag and (newest is None or now-newest>FRESH_NS):
            raise ValueError("observed valid tag contradicts the all-hit upper bound")
        age=x[33]*500
        if newest is not None and age<499.999 and age+1e-3<(now-newest)/1e6:
            raise ValueError("recorded tag newer than the fastest possible packet")
        frames.append((6000*math.hypot(x[28],x[29]),abs(math.degrees(math.atan2(x[30],x[31]))),
                       max(abs(v)*450 for v in x[8:12]),tag,age))
    if r["p1_reached"]!=(transition_s is not None) or not frames:
        raise ValueError("public mission phase does not match native ledger")
    geom=[s for s in frames if s[0]<=30 and s[1]<=1.5]
    rest=[s for s in geom if s[2]<=.5]
    last=frames[-1]
    endpoint=proof["clearance"]["terminal_p5"]["native_xy_m"]
    true_dist=1000*math.dist(endpoint,P1)
    terminal,=[p for p in engine.glob("terminal-*.json") if json.loads(p.read_bytes())["generation"]==r["generation"]]
    truth=json.loads(terminal.read_bytes())
    if truth["seed"]!=r["seed"] or truth["outcome"]!=r["reason"]:
        raise ValueError("wrong sealed terminal identity")
    # route_terms uses TAG_YAW minus native yaw while still on the approach.
    yaw=abs(math.degrees(truth["score"]["heading_error_rad"])) if transition_s is None else None
    return dict(group=group,delay_ms=delay,method=r["method"],angle=r["route_angle"],seed=r["seed"],layout=r["layout"],
         outcome=r["reason"],p1_transition_s=transition_s,p1_decisions=len(frames),public_geometry_frames=len(geom),
         geometry_stopped_frames=len(rest),fresh_geometry_stopped_frames=sum(s[3] for s in rest),
         stale_geometry_stopped_frames=sum(not s[3] for s in rest),fresh_decisions=sum(s[3] for s in frames),
         public_min_p1_mm=min(s[0] for s in frames),public_last_p1_mm=last[0],public_last_p1_yaw_deg=last[1],
         terminal_true_p1_mm=true_dist,terminal_true_p1_yaw_deg_while_on_approach=yaw,
         production_clock_origin_ns=origin,mission_start_ns=start,clock=clock,
         journal_sha256=sha(journal),native_window_sha256=sha(trial/"native-window.json"),native_terminal_sha256=sha(terminal))


def extent(values):
    return dict(min=min(values),median=median(values),max=max(values))


def summarize(rows):
    fail=[r for r in rows if r["p1_transition_s"] is None]
    def both(r):
        return r["terminal_true_p1_mm"]<=30 and r["terminal_true_p1_yaw_deg_while_on_approach"]<=3
    return dict(cases=len(rows),p1_transitions=len(rows)-len(fail),outcomes=dict(Counter(q["outcome"] for q in rows)),
        p1_decisions=sum(r["p1_decisions"] for r in rows),cases_with_geometry_and_stopped=sum(r["geometry_stopped_frames"]>0 for r in rows),
        cases_with_fresh_geometry_and_stopped=sum(r["fresh_geometry_stopped_frames"]>0 for r in rows),
        cases_with_stale_geometry_and_stopped=sum(r["stale_geometry_stopped_frames"]>0 for r in rows),
        fresh_geometry_stopped_frames=sum(r["fresh_geometry_stopped_frames"] for r in rows),
        stale_geometry_stopped_frames=sum(r["stale_geometry_stopped_frames"] for r in rows),
        terminal_true_p1_mm_without_transition=extent([r["terminal_true_p1_mm"] for r in fail]) if fail else None,
        end_within_true_30mm_and_3deg_without_transition=sum(both(r) for r in fail),
        longest_all_hit_ms_in_measured_window=extent([r["clock"]["max_all_hit_production_ms"] for r in rows]),
        inclusive_upper_ms_in_measured_window=extent([r["clock"]["max_all_hit_inclusive_ms"] for r in rows]))


def report(root):
    plan=json.loads((root/"registration.json").read_bytes())
    rows=[]
    groups=defaultdict(list)
    for group in ("delay","extreme"):
        for line in (root/group/"ledger.jsonl").read_bytes().splitlines():
            r=json.loads(line)
            if r["reason"]=="infrastructure_error":
                continue
            delay=plan["conditions"][group][str(r["seed"])][2]
            evidence=scenario(root,group,r,delay)
            rows.append(evidence)
            groups[f"{group}_{delay}ms"].append(evidence)
    reference=[]
    # Compare all eight seeds at both doses on the same 135 s horizon and source clock.
    # These are optimistic timing-only counterfactuals, separate from each physical episode above.
    for _,_,seed in plan["scenarios"]:
        for delay in (40,80):
            clock,_=timing(seed,delay,0,0,HORIZON_S*1_000_000_000)
            reference.append(dict(seed=seed,delay_ms=delay,**clock))
    if len(rows)!=112 or len(reference)!=16 or any(r["max_all_hit_inclusive_ms"]>=500 for r in reference if r["delay_ms"]==80):
        raise ValueError("incomplete or contradictory P1 timing evidence")
    return dict(scope="Post hoc read-only P1 analysis. Simulator and learned weights remain offline.",
        registration_sha256=sha(root/"registration.json"),checks=dict(public_xy_mm=30,public_yaw_deg=1.5,true_yaw_deg=3,
        max_wheel_rpm=.5,tag_freshness_ms=220,continuous_dwell_ms=500,control_tick_ms=20,exposure_period_ms=100),
        interpretation="An inclusive 220 ms grants every threshold tie. A freshness run measures last tick minus first tick, "
        "matching the dwell timer. All-hit runs assume every exposure is accepted regardless of visibility, occlusion or drop. "
        "Timing replay retains the original seed, jitter and random draws. Actual decision samples are event-spaced, not all 20 ms frames. "
        "Terminal native XY is the final location; after leaving P1 its distance to P1 no longer measures docking error. "
        "The exact continuous physical/estimator trajectories at other doses and their finish rates are not inferred here.",
        canonical_135s=reference,groups={k:summarize(v) for k,v in groups.items()},cases=rows,source_sha256={
        k:sha(ROOT/k) for k in ("gate_scene/camera.py","gate_a/policy.py","gate_b/plant.py","gate_b/observations.py","gate_b/onboard_pose.py")})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",type=Path,default=Path.home()/"wing_tournament_runs/m3-dr-final")
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    data=report(args.run)
    args.out.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps(data["groups"],ensure_ascii=False))
