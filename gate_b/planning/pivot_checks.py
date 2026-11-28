"""Offline attribution of pivot availability, white-box rankings and signed P4 microtest snapshots."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

from gate_scene.geometry import route
from ..observations import History
from . import model
from .fit import save_json
from .fsm import goal
from .policy import load_policy, sha
from .route_checks import legacy


def stage(x):
    if x[27]<.5:
        return "ingress"
    length=math.dist(route(-30)[3],route(-30)[4])
    d=math.hypot(*goal(x)[:2])
    suffix=float(np.linalg.norm(x[34:36]-x[36:38])*8)
    if abs(suffix-length)<.03 and d<=.5:
        return "p4_in"
    if suffix<.008 and d>length-.65:
        return "p4_out"
    return "other"


def count(files,policies=None):
    counts=defaultdict(Counter)
    paths=list(files)
    for f in paths:
        with np.load(f,allow_pickle=False) as z:
            actor,masks,executed=z["actor"],z["mask"],z["action"]
            label=z["label"] if "label" in z.files else None
            for i,(x,m,a) in enumerate(zip(actor,masks,executed,strict=True)):
                phase=stage(x)
                r=counts[phase]
                r["decisions"]+=1
                r["a3_or_a4_available"]+=int(m[3:5].any())
                r["actually_requested_pivot"]+=int(a in (3,4))
                r["heading_ge_3deg"]+=abs(goal(x)[2])>=math.radians(3)
                if label is not None:
                    r["b4_label_pivot"]+=int(label[i] in (3,4))
                if phase.startswith("p4"):
                    r["under_3s"]+=int(x[51]*135<3.)
                    r["all_sectors_zero"]+=not x[43:51].any()
                if not policies or not phase.startswith("p4") or abs(goal(x)[2])<math.radians(3):
                    continue
                for name,policy in policies.items():
                    for action in (3,4):
                        test=m.copy()
                        test[action]=True
                        choice=policy.act(x,test)
                        r[f"{name}_if_A{action}_only_open_choose_A{choice}"]+=1
    return dict(episodes=len(paths),phases={k:dict(v) for k,v in counts.items()})


def traced_choice(policy,x,m):
    # Capture the actual production return and its final beam in this CPU audit.
    code=type(policy).act.__code__
    found={}
    def capture(frame,event,arg):
        if frame.f_code is code and event=="return":
            node=frame.f_locals["beam"][0]
            found["path"]=list(node[4])
            found["estimated_objective_s"]=float(-node[2]-node[3]*policy.terminal_value(node[0],frame.f_locals["root"]))
    original=sys.getprofile()
    try:
        sys.setprofile(capture)
        found["action"]=policy.act(x,m)
    finally:
        sys.setprofile(original)
    return found


def controls(policy,data):
    with np.load(data/"episodes/0000.npz",allow_pickle=False) as z:
        i=next(i for i,x in enumerate(z["actor"]) if stage(x)=="p4_out")
        root=z["actor"][i]; mask=z["mask"][i]
    # Synthetic cases vary only a public sector envelope and one authenticated-bit input.
    # Use the actual quantization of a 40 mm grid. These values cannot certify a real scene.
    quantum=lambda n:max(0.,.04*n-math.sqrt(2.)*.04)
    counts=defaultdict(Counter)
    first={}
    for background in (6,3,2,0):
        for single in (2,3,4,9):
            for direction in range(8):
                x=root.copy()
                x[51]=.7
                x[43:51]=quantum(background)/5
                x[43+direction]=quantum(single)/5
                for a in (3,4):
                    m=mask.copy();m[a]=True
                    aa=policy.act(x,m)
                    counts[str(a)][str(aa)]+=1
                    if a==aa and str(a) not in first:
                        offered=traced_choice(policy,x,m)
                        denied=traced_choice(policy,x,mask)
                        first[str(a)]=dict(geometry_episode=0,decision=i,sector_m=(x[43:51]*5).tolist(),
                             authorized=offered,denied=denied,estimated_objective_gain_s=denied["estimated_objective_s"]-offered["estimated_objective_s"])
    assert set(first)=={"3","4"} and all(v["denied"]["action"] not in (3,4) for v in first.values())
    return dict(scope="synthetic one-bit and support-range counterfactual; objective differences are model seconds, not measured time savings",
                cases_per_single_grant=128,fixed_remaining_s=.7*135,counts={k:dict(v) for k,v in counts.items()},first_by_iteration=first)


def microtests(policy):
    base=model.ROOT/"evidence/tournament/upstream-5d324254/p4"
    cases=json.loads((base/"release.json").read_text())["cases"]
    evidence=[]
    for case in cases:
        folder=model.ROOT/case["run"]
        path=folder/"summary.json"
        if not case["passed"] or sha(path)!=case["summary_sha256"]:
            raise ValueError(f"invalid registered P4 trial {folder.name}")
        event=json.loads(path.read_text())["turn_decisions"][0]
        public_path=folder/"onboard.jsonl.gz"
        with gzip.open(public_path,"rt") as f:
            row=next(r for r in map(json.loads,f) if abs(r["t"]-event["begin"])<1.e-8)
        ox,oy,yaw=row["pose"]
        px,py=route(-30)[4]
        x,y=model.rotate(px-ox,py-oy,-yaw)
        m=np.asarray([1,1,1,event["choices"]["3"]["authorized"],event["choices"]["4"]["authorized"],1,not row["stopped"]],bool)
        vx,vy=np.array([[math.cos(a),math.sin(a)] for a in row["angles"]]).T@np.array(row["rpm"])*.0535*math.tau/60/4
        public=dict(t=row["t"],angles=row["angles"],rpm=row["rpm"],mode=row["selection"][0],pivot=row["selection"][1] or (0,0),
                    settled=row["stopped"],since_switch_s=0.,twist=[vx,vy,row["imu"][0]],attitude=row["imu"][1:],
                    phase=1,p1=(0,0,0,0,0),lookahead=(x,y,x,y),heading_rad=event["target_error"],corner_m=math.hypot(x,y),
                    corner_rad=0.,sectors=event["public_sectors_m"])
        decisions={}
        for stream in (False,True):
            public["stream_active"]=stream
            for remaining in (5.,15.,35.,100.):
                actor=History().actor(public,remaining,135.)
                decisions[f"stream={stream},remaining_s={remaining:g}"]=traced_choice(policy,actor,m)
        evidence.append(dict(run=folder.name,summary_sha256=sha(path),onboard_sha256=sha(public_path),available=m.tolist(),
                      sectors_m=event["public_sectors_m"],outgoing_error_deg=math.degrees(event["target_error"]),
                      historical_scripted_request=event["requested"],historical_active_s=event["active_s"],
                      historical_measured_yaw_deg=math.degrees(event["yaw_change_rad"]),model_choices=decisions))
    return dict(scope="offline reconstruction from previously signed P4 physical development fixtures; no B4 policy was driving those recorded motion segments",
                timing="non-business fixture has no full-route deadline and no recorded stream handle; bracket both. B4 ignores historical action slots and switch age.",
                trials=evidence)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--previous-run",required=True,type=Path)
    ap.add_argument("--model",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    args=ap.parse_args()
    prev=args.previous_run
    data=prev/"calibration"
    current=load_policy(args.model)
    old=prev/"planning-models/b4/model.json"
    signed=json.loads((prev/"teacher-release.json").read_text())["teacher_sha256"]
    files=sorted((data/"episodes").glob("*.npz"))
    if len(files)!=12:raise ValueError("all twelve calibration routes are required")
    train=sorted((prev/"learning/b5/primary/7321/episodes").glob("*/trajectory.npz"))
    if len(train)!=250:raise ValueError("expected the completed first B5 primary training seed")
    with legacy(old,revision="ed4b36a1",expected_sha=signed) as (v2,_):
        dev=count(files,{"legacy":v2,"revised":current})
    report=dict(scope="12 reserved calibration routes + previously sealed B5 primary seed 7321 (250 training episodes); no held-out data, simulator or training",
                previous_sha256=signed,new_sha256=sha(args.model),nominal_route_classification="distance to P4 <=0.5m on incoming public leg; outgoing last leg with <0.65m progress in distance-to-P5",
                calibration=dev,training=count(train),counterfactuals=controls(current,data),signed_snapshot_replay=microtests(current))
    save_json(args.out,report)
    print(json.dumps(dict(sha256=sha(args.out),dev=dev["episodes"],training=len(train),signed_cases=len(report["signed_snapshot_replay"]["trials"]))))


if __name__=="__main__":
    main()
