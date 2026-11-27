"""Audit held-out Gate A wheel-support and P4 matched runs using the original 1 ms clock."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import shutil

import numpy as np
from gate_a.statistics import check_pair, geom_gap
from gate_scene.camera import body_rotation
from gate_scene.geometry import WingSurface, WHEELS
from gate_scene.score_runs import score_run


def raw_metrics(path, episodes):
    source=path/"contacts.csv"
    if not source.exists():
        source=path/"contacts.csv.gz"
    opener=gzip.open if source.suffix==".gz" else open
    mechanical=["epoch","step","sim_ns","mask","body_wing","x","y","z","roll","pitch","yaw"]
    for measure in ("depth","up","travel"):
        mechanical.extend(f"{measure}_{wheel}" for wheel in ("fl","fr","rl","rr"))
    with opener(source,"rt") as f:
        indexes=f.readline().strip().split(",")
        data=np.loadtxt(f,delimiter=",",usecols=[indexes.index(c) for c in mechanical],ndmin=2)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite contact or pose in raw stream")
    index={name:i for i,name in enumerate(mechanical)}
    surface=WingSurface()
    out={}
    for case in episodes:
        lo,hi=round(case["start_t"]*1e9),round(case["end_t"]*1e9)
        q=data[(data[:,index["sim_ns"]]>lo)&(data[:,index["sim_ns"]]<=hi)]
        if (len(q)!=(hi-lo)//1_000_000 or (np.diff(q[:,index["sim_ns"]])!=1_000_000).any()
                or np.ptp(q[:,index["epoch"]]) or (np.diff(q[:,index["step"]])!=1).any()):
            raise ValueError("Uncovered or nonmonotone episode "+case["id"])
        def wheels(measure):
            return q[:,[index[f"{measure}_{w}"] for w in ("fl","fr","rl","rr")]]
        depth,travel,load=wheels("depth"),wheels("travel"),wheels("up")
        # Symmetric high-pass residual removes the gradual height change on the wing slope.
        z=q[:,index["z"]]
        smooth=np.convolve(z,np.ones(41)/41,mode="valid")
        vertical_residual=abs(z[20:-20]-smooth)
        above=[z0-surface.height(x,y) for x,y,z0 in q[::20,[index["x"],index["y"],index["z"]]]]
        min_hub_above=[float("inf")]*4
        for row,stroke in zip(q[::20],travel[::20]):
            rotation=body_rotation(*row[[index[k] for k in ("roll","pitch","yaw")]])
            base=row[[index[k] for k in ("x","y","z")]]
            for i,(dx,dy) in enumerate(WHEELS):
                x,y,z_hub=base+rotation@np.array([dx,dy,stroke[i]])
                min_hub_above[i]=min(min_hub_above[i],float(z_hub-surface.height(x,y)))
        out[case["id"]]=dict(physics_steps=len(q),endpoints_exclusive_start_inclusive_end=True,
            coverage_valid=True, wheel_order=["FL","FR","RL","RR"],
            four_wheels=int(np.count_nonzero(q[:,index["mask"]]==15)),
            four_wheel_fraction=float(np.mean(q[:,index["mask"]]==15)),
            body_wing_contact_steps=int(sum(q[:,index["body_wing"]]!=0)),
            max_depth_mm_per_wheel=(depth.max(axis=0)*1000).tolist(),
            depth_p99_mm_per_wheel=(np.quantile(depth,.99,axis=0)*1000).tolist(),
            max_abs_travel_mm_per_wheel=(abs(travel).max(axis=0)*1000).tolist(),
            median_upward_force_N_per_wheel=np.median(load,axis=0).tolist(),
            fraction_all_upward_forces_gt_1N=float(np.mean(np.all(load>1.,axis=1))),
            min_base_origin_above_CAD_at_20ms_m=min(above),
            min_wheel_hub_above_CAD_at_20ms_m=min_hub_above,
            vertical_residual_41ms_p99_mm=float(1000*np.quantile(vertical_residual,.99)),
            vertical_residual_41ms_peak_mm=float(1000*max(vertical_residual)))
    return out


def compress_trace(path):
    src=path/"contacts.csv"
    dest=src.with_suffix(".csv.gz")
    if src.exists():
        with src.open("rb") as f,gzip.open(dest,"xb",compresslevel=3) as g:
            shutil.copyfileobj(f,g)
        with gzip.open(dest,"rb") as g:
            if digest_file(src)!=digest_stream(g):
                raise ValueError("Archive hash mismatch")
        src.unlink()
    with gzip.open(dest,"rb") as g:
        return dict(file=dest.name,gzip_sha256=digest_file(dest),original_sha256=digest_stream(g))


def digest_stream(stream):
    h=hashlib.sha256()
    for chunk in iter(lambda:stream.read(1024*1024),b""):
        h.update(chunk)
    return h.hexdigest()


def digest_file(file):
    with file.open("rb") as stream:
        return digest_stream(stream)


def review(base):
    jobs=json.loads((base/"jobs.json").read_text())["runs"]
    recovery_file=base/"recovery.json"
    if recovery_file.exists():
        rec=json.loads(recovery_file.read_text())
        prior=base/"mission/runs"/rec["predecessor"]/"episodes.jsonl"
        if prior.exists() and prior.read_text().strip():
            raise ValueError("Cannot replace a completed trial with a reset retry")
        matches=[j for j in jobs if j["label"]==rec["predecessor"] and j["exit"]!=0]
        if rec.get("intermediate"):
            middle=base/"mission/runs"/rec["intermediate"]/"episodes.jsonl"
            if middle.exists() and middle.read_text().strip():
                raise ValueError("Intermediate recovery contains a real episode")
        if len(matches)!=1:
            raise ValueError("Unexpected recovery predecessor")
        jobs=[rec if j is matches[0] else j for j in jobs]
    if len(jobs)!=3 or any(j["exit"]!=0 for j in jobs):
        raise ValueError("Incomplete or failed formal jobs")
    audit={}
    cases=[]
    for j in jobs:
        run=(base/"mission/runs"/j["label"]).resolve()
        score_run(run)
        scores={s["window"]["id"]:s for s in json.loads((run/"score/contact-windows.json").read_text())}
        episodes=[json.loads(l) for l in (run/"episodes.jsonl").read_text().splitlines()]
        mechanical=raw_metrics(run,episodes)
        for case in episodes:
            uid=case["id"];score=scores[uid];m=mechanical[uid]
            if m["four_wheels"]!=score["four_wheel_steps"] or not score["coverage_valid"]:
                raise ValueError("Two per-step score paths disagree: "+uid)
            case.update(min_edge_m=score["clearance"]["edge_min_bracket_m"][0],
                        min_obstacle_m=score["clearance"]["post_min_m"],
                        physical_obstacle_contact=score["any_chassis_post_contact_s"]>0,
                        coverage_valid=True,four_wheel_fraction=m["four_wheel_fraction"])
            case["min_clearance_m"]=min(case["min_edge_m"],case["min_obstacle_m"])
            case["mechanics"]=m
            case["checkpoint_contact"]={key:dict(steps=v["steps"],four=v["four_wheel_steps"])
                                        for key,v in score["checkpoints"].items()}
            cases.append(case)
        audit[j["label"]]=compress_trace(run)
        logs=run/"roslog"
        if logs.is_dir() and not logs.is_symlink() and logs.resolve().parent==run:
            shutil.rmtree(logs)
    routes=[c for c in cases if c["kind"]=="route"]
    p4=[c for c in cases if c["kind"]=="turn"]
    if sorted(c["seed"] for c in routes)!=[101,102] or len(p4)!=4 or any(c["seed"]!=202 for c in p4):
        raise ValueError("Unexpected held-out matrix")
    pairs={}
    for state in ("parallel","diagonal"):
        opts={c["method"]:c for c in p4 if c["condition"]==state}
        a,b=opts["pivot"],opts["center"]
        exclusion,gaps=check_pair(a,b,state)
        pairs[state]=dict(exclusion=exclusion,matching=gaps,gain_s=b["elapsed_s"]-a["elapsed_s"],
                          pivot_min_clearance_m=a["min_clearance_m"],center_min_clearance_m=b["min_clearance_m"],
                          pivot_s=a["elapsed_s"],center_s=b["elapsed_s"])
    gaps=[geom_gap(a,b) for a,b in itertools.combinations(p4,2)]
    max_xy,max_yaw=max(a for a,b in gaps),max(b for a,b in gaps)
    flips=(not any(p["exclusion"] for p in pairs.values())
           and max_xy<=.002 and max_yaw<=.25 and pairs["parallel"]["gain_s"]>.02000001
           and pairs["diagonal"]["gain_s"]<-.02000001)
    routes_pass=all(r["success"] and r["min_clearance_m"]>0 and not r["physical_obstacle_contact"]
                    and r["mechanics"]["four_wheel_fraction"]>=.95 for r in routes)
    physical=all(c["mechanics"]["body_wing_contact_steps"]==0
                 and c["mechanics"]["min_base_origin_above_CAD_at_20ms_m"]>0
                 and min(c["mechanics"]["min_wheel_hub_above_CAD_at_20ms_m"])>0
                 and max(c["mechanics"]["max_depth_mm_per_wheel"])<53.5 for c in cases)
    out=dict(routes_supported_and_completed=routes_pass,p4_flip_reproduced=flips,
             no_body_penetration_or_axle_under_surface=physical,qualified=bool(routes_pass and flips and physical),
             profile=json.loads((base/"frozen.json").read_text()),pairs=pairs,
             four_way_initial_matching=dict(max_xy_diff_m=max_xy,max_yaw_diff_deg=max_yaw),
             runs=cases,contact_archives=audit)
    (base/"joint-patch-review.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(base,[(r["id"],r["success"],round(r["four_wheel_fraction"],5)) for r in routes],
          {k:round(v["gain_s"],3) for k,v in pairs.items()},out["qualified"],flush=True)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root",type=Path)
    args=parser.parse_args()
    review(args.run_root.resolve())
