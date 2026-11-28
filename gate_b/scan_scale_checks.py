"""Replay recorded prior command/sensor samples for ordinary-speed certificates; no ROS or physics."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .scan import SectorMap


def public_replay(root):
    with gzip.open(root/"onboard.jsonl.gz","rt") as log:
        onboard=[json.loads(line) for line in log]
    onboard=[r for r in onboard if "pose" in r]
    with gzip.open(root/"cloud-index.jsonl.gz","rt") as log:
        index=[json.loads(line) for line in log]
    grid=SectorMap();trace=SectorMap();trace.enable_witness_trace()
    count=Counter();examples=[];per_speed=Counter();at=-1;last_code=None;idx=0
    with gzip.open(root/"clouds.npy.gz","rb") as clouds:
        for prev,row in zip(onboard,onboard[1:]):
            if row['stage']!='approach':continue
            t=prev["t"];pose=prev["pose"];motion=row["requested_h16_reference"]
            while idx<len(index) and index[idx]["t"]<=t-.02:
                meta=index[idx];raw=np.load(clouds,allow_pickle=False);idx+=1
                if meta["aligned"] and meta["generation"]==prev["generation"]:
                    for g in (grid,trace):g.observe(meta["t"],raw,meta["pose"],meta["attitude"])
            if motion is None or row["command"]["mode"] not in (1,2,5):continue
            vx,vy,w=motion[:3];speed=math.hypot(vx,vy)
            if speed<=.080001:continue
            def sweep(g,scale=1.,**kw):
                return g.sweep(t,pose,(0,0),.30*w*scale,dx=.30*vx*scale,dy=.30*vy*scale,**kw)
            full=sweep(grid);q=sweep(trace)
            assert json.dumps(full,sort_keys=True,allow_nan=False)==json.dumps(q,sort_keys=True,allow_nan=False)
            count["recorded_moving_commands"]+=1
            if full["authorized"]:count["full_already_authorized"]+=1;continue
            if full["reason"] not in ("unknown_support","unknown_hull") or full.get("occluded_cells",0):
                count["original_hard_or_other_reason"]+=1;continue
            count["full_missing"]+=1
            if t-at>=.5:
                z=sweep(trace,witness_debug=True)
                assert all(z[k]==v for k,v in q.items())
                assert len(z["missing_support"])==q["unknown_support"] and len(z["missing_hull"])==q["unknown_hull"]
                for layer in ("missing_support","missing_hull"):
                    assert all("last_positive_age_s" in c and "since_positive_motion_m" in c for c in z[layer])
                count["instrumented_equivalence_snapshots"]+=1;at=t
            for fraction in (.9,.8,.7,.6,.5,.4):
                if speed*fraction<=.080001:break
                candidate=sweep(grid,fraction)
                if not (candidate["authorized"] and candidate["observable"]):continue
                assert candidate["unknown_support"]==candidate["unknown_hull"]==candidate["drop_cells"]==candidate["obstacle_cells"]==0
                count["smaller_complete_above_008"]+=1
                per_speed[str(fraction)]+=1
                if len(examples)<12:
                    examples.append(dict(t=t,source_seq=row["seq"],pose=pose,requested_motion=motion[:3],fraction=fraction,
                        full_missing=[full["unknown_support"],full["unknown_hull"]],certified_translation_mps=speed*fraction,
                        certified_yaw_radps=w*fraction,certified_required=[candidate["support_required"],candidate["hull_required"]],
                        certified_margin_m=candidate["margin_m"]))
                break
    return dict(source=root.name,counts=dict(count),fractions=dict(per_speed),examples=examples,
                sources={k:hashlib.sha256((root/k).read_bytes()).hexdigest() for k in ("onboard.jsonl.gz","clouds.npy.gz","cloud-index.jsonl.gz")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path);a=p.parse_args()
    src=Path(__file__).resolve().parents[1]/"evidence/tournament/upstream-5d324254/p4"
    results=[public_replay(src/r) for r in ("nominal-d-a3-01","nominal-p-a3-02","danger-d-a4-02")]
    data=dict(scope="offline command-sweep comparison only, at previous publicly recorded pose, using aligned actual scans at least one prior control tick old; no counterfactual timed trajectories",
              original_clear_and_original_hard_vetoes_never_changed=True,scale_candidates=[.9,.8,.7,.6,.5,.4],horizon_s=.30,runs=results)
    if a.out:a.out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(json.dumps({r['source']:r['counts'] for r in results},indent=2))
