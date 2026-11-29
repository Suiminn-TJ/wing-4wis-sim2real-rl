"""Offline regressions for the shared public progress mask and fixed-mode baselines."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import math

import numpy as np

from gate_b.actions import action_mask, actor_progress_mask, progress_mask, stop_event
from gate_b.observations import frame
from gate_b.tournament_eval.server import resident


def packet(distance, heading, *, final=True, ingress=False, tag=True, settled=True):
    angle=math.radians(heading)
    target=[distance,0.]
    following=target if final else [1.,.2]
    return dict(phase=int(not ingress),p1=[distance,0.,angle,tag,0.],heading_rad=angle,
                lookahead=target+following,sectors=[1.]*8,settled=settled,angles=[0.]*4,
                rpm=[0.]*4,mode=1,pivot=[0,0],stream_active=False,since_switch_s=2.,
                twist=[0.]*3,attitude=[0.]*2,corner_m=distance,corner_rad=0.,t=10.)


def check():
    b1,b2=(resident(m,"fixed") for m in ("B1","B2"))
    approved={str(a):dict(pivot=[1,1],margin_m=.05,authorized=True) for a in (3,4)}
    rejected={str(a):dict(pivot=[1,1],margin_m=.05,authorized=False) for a in (3,4)}
    counter=0
    for d in (.007,.0229,.0231,.0599,.0601,.0639,.0641,.22):
        for err in (-3.1,-2.9,-1.1,-.9,0.,.9,1.1,2.9,3.1):
            for stage in ("P1-no-tag","P1-tag","P4","P5"):
                for options in (approved,rejected):
                    for stopped in (True,False):
                        final=stage=="P5"
                        raw=packet(d,err,final=stage!="P4",ingress=stage.startswith("P1"),
                                   tag=stage!="P1-no-tag",settled=stopped)
                        old=np.array([True,True,True,options is approved,options is approved,True,not stopped])
                        m=action_mask(raw,options)
                        expected=np.array([not(final and d<.023),
                            not(final and d<=.064 and abs(err)>1),abs(err)>=3,
                            abs(err)>=3 and old[3],abs(err)>=3 and old[4],True,
                            not stopped])
                        np.testing.assert_array_equal(m,expected)
                        x=np.concatenate([frame(raw,10.,135.),np.zeros(48,dtype=np.float32)])
                        np.testing.assert_array_equal(actor_progress_mask(x,old),m)
                        for policy,action in ((b1,0),(b2,5)):
                            fixed=action_mask(raw,options,fixed_action=action)
                            expected_fixed=np.zeros(7,dtype=bool)
                            expected_fixed[action]=m[action]
                            expected_fixed[6]=not stopped or not m[action]
                            np.testing.assert_array_equal(fixed,expected_fixed)
                            assert policy(x,fixed)==(action if m[action] else 6)
                        counter+=1
    ones=lambda:np.ones(7,dtype=bool)
    assert progress_mask(ones(),math.radians(3),True,.023,True)[[0,2,3,4]].all()
    assert progress_mask(ones(),math.radians(1),True,.06,True)[1]
    assert not progress_mask(ones(),math.radians(1.01),True,.064,True)[1]
    assert progress_mask(ones(),math.radians(1.01),True,math.nextafter(.064,math.inf),True)[1]
    for settled in (True,False):
        empty=np.zeros(7,dtype=bool)
        assert progress_mask(empty,0.,False,0.,settled).tolist()==[False]*6+[True]
    assert stop_event(6,.02,error_rad=0.,settled_duration_s=.02) is None
    assert stop_event(6,.2,error_rad=0.,settled_duration_s=.2)=="settled"
    return dict(passed=True,public_mask_cases=counter,matching_recorded_mask=True,
                fixed_modes_unchanged=True,a6_confirm_s=.2)


def archived_requests(run):
    """Replay the old requests; these are mask checks, not counterfactual trajectories."""
    area=run/"paired-evaluation"
    data=area/"per-scenario.csv"
    counts=Counter()
    reserve=Counter()
    examples={}
    cases=steps=0
    with data.open() as stream:
        for case in csv.DictReader(stream):
            decisions=(area/case["trace"]).parent/"decisions.jsonl"
            log=decisions.read_bytes()
            for no,line in enumerate(log.splitlines(),1):
                event=json.loads(line)
                if event["op"]!="request":
                    continue
                x,old,a=event["public"],event["masks"],event["requested"]
                m=actor_progress_mask(x,old)
                assert m.any() and m[5] and m[6]==(x[19]<=.5 or not m[:6].any())
                assert not np.any(m[3:5] & ~np.array(old[3:5]))
                steps+=1
                if (case["method"] in ("B5","M2") and a==1 and x[27]>.5 and x[34:36]==x[36:38]
                        and abs(math.atan2(x[38],x[39]))>math.radians(1)):
                    dx,dy=x[34]*8,x[35]*8
                    if abs(abs(dx)-.060)<=.004 and abs(dy)<=.004:
                        reserve[case["method"],"requests"]+=1
                        reserve[case["method"],"strict_60mm_blocked"]+=math.hypot(dx,dy)<=.060
                        reserve[case["method"],"public_rule_blocked"]+=not m[1]
                if m[a]:
                    continue
                counts[(case["method"],a)]+=1
                if a not in examples:
                    terminal=bool(x[27]>.5 and x[34:36]==x[36:38])
                    pos=(x[28]*6,x[29]*6) if x[27]<.5 else (x[34]*8,x[35]*8)
                    yaw=math.atan2(*(x[30:32] if x[27]<.5 else x[38:40]))
                    examples[a]=dict(method=case["method"],angle=int(case["route_angle"]),
                        layout=case["layout"],seed=int(case["seed"]),sim_t=event["sim_t"],
                        phase=int(x[27]),final=terminal,public_distance_m=math.hypot(*pos),
                        public_heading_deg=math.degrees(yaw),old_action=a,old_mask=old,
                        updated_mask=m.tolist(),public=x,log=str(decisions.relative_to(run)),
                        log_sha256=hashlib.sha256(log).hexdigest(),line_number=no)
            cases+=1
    if cases!=72 or not all(a in examples for a in (0,1,2)):
        raise ValueError("expected all 72 archived business episodes and three witnessed failures")
    for method in ("B5","M2"):
        assert reserve[method,"public_rule_blocked"]==reserve[method,"requests"]>reserve[method,"strict_60mm_blocked"]
    return dict(input=str(run),reserve_replay={method:{key:reserve[method,key] for key in
                    ("requests","strict_60mm_blocked","public_rule_blocked")} for method in ("B5","M2")},per_scenario_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                scenarios=cases,requests=steps,removed_old_requests=[
                    dict(method=k[0],action=k[1],count=v) for k,v in sorted(counts.items())],
                examples=[examples[a] for a in sorted(examples)])


def parked_m2(run):
    """Compare actual old A6 decisions against the new public mask at the same instant."""
    area=run/"paired-evaluation"
    cases=[]
    for case in csv.DictReader((area/"per-scenario.csv").read_text().splitlines()):
        if case["method"]!="M2":
            continue
        path=(area/case["trace"]).parent/"decisions.jsonl"
        counts=Counter()
        for line in path.read_bytes().splitlines():
            event=json.loads(line)
            if event["op"]!="request" or event["requested"]!=6:
                continue
            x=event["public"]
            counts["A6_requests"]+=1
            mask=actor_progress_mask(x,event["masks"])
            stopped=x[19]>.5
            if not stopped:
                assert mask[6]
                continue
            assert event["masks"][6] and mask[5] and not mask[6]
            counts["settled_A6_removed"]+=1
            distance=math.hypot(x[34],x[35])*8
            if x[27]>.5 and x[34:36]==x[36:38] and .008<=distance<.023:
                counts["P5_8_to_23mm_removed"]+=1
        cases.append(dict(angle=int(case["route_angle"]),seed=int(case["seed"]),
                          log_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**counts))
    removed=sum(c.get("settled_A6_removed",0) for c in cases)
    band=sum(c.get("P5_8_to_23mm_removed",0) for c in cases)
    assert len(cases)==8 and removed==band==712
    return dict(source=str(run),cases=cases,settled_A6_removed=removed,P5_8_to_23mm_removed=band)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-run",type=Path)
    parser.add_argument("--parked-run",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    result=check()
    if args.previous_run:
        result["archived_replay"]=archived_requests(args.previous_run.resolve(strict=True))
    if args.parked_run:
        result["parked_replay"]=parked_m2(args.parked_run.resolve(strict=True))
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("x") as dst:
            json.dump(result,dst,indent=2,allow_nan=False)
            dst.write("\n")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
