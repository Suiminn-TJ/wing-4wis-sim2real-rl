"""CPU-only replay of archived public scans and explicit negative controls for bounded local mapping."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import subprocess
import types

import numpy as np

from .actions import pivot_options
from .motion_guard import guarded_command
from .scan import SectorMap, MEMORY_DISTANCE_M, MEMORY_MAX_S
from .scan_checks import regress

ROOT=Path(__file__).resolve().parents[1]
BASELINE="ed4b36a1e25425a53f3584080aa595900d1a9e8b"


def negative():
    def floor(stamp,pose):
        g=SectorMap()
        g._center(pose)
        g.last=stamp;g.last_pose=pose
        g.layers[:2].fill(0.)
        return g
    p=(0.,0.,0.);g=floor(15.,p)
    g.motion_history.extend([(0.,0.),(15.,1.2)]);g.travel=1.2
    assert g.sweep(15.,p,(0,0),0.,dx=.05)["authorized"]
    assert g.sweep(15.26,p,(0,0),0.,dx=.05)["reason"]=="stale_cloud"
    assert g.sweep(15.,(.6,0.,0.),(0,0),0.,dx=.05)["reason"]=="unregistered_pose"
    g.last=26.;g.motion_history.append((26.,1.2))
    assert not g.sweep(26.,p,(0,0),0.,dx=.05)["authorized"]
    g.last=15.;g.travel=2.01;g.motion_history.clear();g.motion_history.extend([(0.,0.),(15.,2.01)])
    assert not g.sweep(15.,p,(0,0),0.,dx=.05)["authorized"]
    g=floor(15.,p);g.travel=1.2;g.motion_history.extend([(0.,0.),(15.,1.2)])
    g.occupied_history.append((0.,np.array([[65,0]],int)))
    assert g.sweep(15.,p,(0,0),0.,dx=.05)["reason"]=="obstacle"
    g.occupied_history.clear();g.obstacle_cache=None
    g.layers[4].fill(12.)
    q=g.sweep(15.,p,(0,0),0.,dx=.05)
    assert q["reason"]=="occluded_sweep"
    zero,reason=guarded_command(5,dict(mode=5,forward=1.,left=0.,turn=0.),(.22,0.,0.),q,True)
    assert zero["forward"]==0 and reason=="occluded_sweep"
    g.layers[4].fill(-np.inf);g.layers[3].fill(1.)
    assert g.sweep(15.,p,(0,0),0.,dx=.05)["reason"]=="below_surface"
    g=SectorMap()
    assert not g.observe(1.,np.array([[.85,0.,-.05]]),p,(0.,0.))
    assert not g.sweep(1.,p,(0,0),0.,dx=.05)["authorized"]
    return dict(near_blind_preserved=True,out_of_range_age_unknown=True,
                path_limit_unknown=True,stale_stream_denied=True,pose_jump_denied=True,
                archived_obstacle_veto=True,occlusion_blocks_partial_caution=True,drop_veto=True)


def straight_blind_zone(baseline):
    """Analytic flat-deck ray returns at the real scan angles, while crossing the blind zone at .08 m/s."""
    az=np.linspace(-math.pi,math.pi,440)[None,:]
    el=np.linspace(-math.pi/12,math.pi/12,32)[:,None]
    rays=np.stack(np.broadcast_arrays(np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)),axis=-1)
    floor_ranges=-.2535/rays[...,2]
    def cloud(ranges):
        hit=np.isfinite(ranges)&(ranges>=.9)&(ranges<=3.)
        return (rays*ranges[...,None])[hit].astype(np.float32)
    flat=cloud(floor_ranges)
    maps=(baseline(),SectorMap());counts=[Counter(),Counter()]
    for k in range(206):
        t=k*.1;pose=(.08*t,0.,0.)
        for i,g in enumerate(maps):
            g.observe(t,flat,pose,(0.,0.))
            q=g.sweep(t,pose,(0,0),0.,dx=.066)
            if k>=155:counts[i][q["reason"]]+=1
            if k==0:assert not q["authorized"]
    assert counts[0]["observed_sweep"]==0 and counts[1]["observed_sweep"]==51,counts
    # Compare ray-cast occlusion against the same plain floor. A 0.40m panel at x=1.0
    # hides the previous floor point x=1.55 while the off-axis control remains observed.
    pane=1./rays[...,0]
    inside=(pane>0)&(abs(pane*rays[...,1])<.16)&(pane*rays[...,2]>=-.2535)&(pane*rays[...,2]<=.1465)
    positive=np.where(floor_ranges>0,floor_ranges,np.inf)
    blocked=cloud(np.where(inside,np.minimum(pane,positive),positive))
    g=SectorMap();p=(0.,0.,0.)
    g.observe(0.,flat,p,(0.,0.))
    g.observe(.1,blocked,p,(0.,0.))
    cells=g._indices(np.array([[1.55,0.],[1.55,.6]]))
    assert g.stats["obstacle_hits"]>0
    assert g.layers[4,cells[0,0],cells[0,1]]==.1
    assert not math.isfinite(g.layers[4,cells[1,0],cells[1,1]])
    assert not g._samples(.1,np.array([[1.55,0.]]),0.)[0,0]
    return dict(fixture="analytic flat deck, 32x440 rays, original min range, .08m/s; separate new panel occlusion",
        end_s=20.5,scored_window_s=[15.5,20.5],baseline=dict(counts[0]),repaired=dict(counts[1]),
        panel_blocked_old_support=True,outside_panel_shadow_unchanged=True)


def summarize(q):
    return {k:q.get(k) for k in ("authorized","reason","unknown_support","unknown_hull","obstacle_cells","drop_cells","occluded_cells","margin_m")}


def replay(path,baseline):
    # The private scoring stream, world geometry, truth pose and physical outcome are never opened.
    with gzip.open(path/"onboard.jsonl.gz","rt") as f:
        rows=[json.loads(line) for line in f]
    end=next((r["t"] for r in rows if r["stage"]=="turn_guard"),rows[-1]["t"])
    pose=next(r["pose"] for r in reversed(rows) if r["t"]<=end and "pose" in r)
    generation=next(r["generation"] for r in rows if "generation" in r)
    heading=json.loads((path/"design.json").read_text())["outgoing_rad"]
    maps=[baseline(),SectorMap()];ordinary=[Counter(),Counter()];frames=0;last=None
    min_range=math.inf
    with gzip.open(path/"cloud-index.jsonl.gz","rt") as ix,gzip.open(path/"clouds.npy.gz","rb") as data:
        for line in ix:
            r=json.loads(line)
            if r["t"]>end:break
            xyz=np.load(data,allow_pickle=False)
            if not r["aligned"] or r["generation"]!=generation:continue
            valid=np.linalg.norm(xyz[np.isfinite(xyz).all(axis=1)],axis=1)
            if len(valid):min_range=min(min_range,float(valid.min()))
            for g in maps:g.observe(r["t"],xyz,r["pose"],r["attitude"])
            if last is not None:
                xy=np.array(r["pose"][:2])-last[:2]
                length=np.linalg.norm(xy)
                if length>.001:
                    # Query the same 66mm translation on both maps in the observed travel direction.
                    yaw=r["pose"][2];c,s=math.cos(yaw),math.sin(yaw);x,y=xy/length*.066
                    for k,g in enumerate(maps):
                        q=g.sweep(r["t"],r["pose"],(0,0),0.,dx=c*x+s*y,dy=-s*x+c*y)
                        ordinary[k][q["reason"]]+=1
            last=np.array(r["pose"]);frames+=1
    turn=math.remainder(heading-pose[2],math.tau)
    choices=[]
    for g in maps:
        values=pivot_options(dict(phase=1,heading_rad=turn),g,end,pose)
        choices.append({act:[dict(pivot=row["pivot"],**summarize(row)) for row in opt["candidates"]] for act,opt in values.items()})
    return dict(source=str(path.relative_to(ROOT)),inputs_sha256={f:hashlib.sha256((path/f).read_bytes()).hexdigest()
                for f in ("cloud-index.jsonl.gz","clouds.npy.gz","onboard.jsonl.gz","design.json")},
                time=end,frames=frames,min_raw_return_m=min_range,ordinary_8s=dict(ordinary[0]),ordinary_repaired=dict(ordinary[1]),
                pivots_original=choices[0],pivots_repaired=choices[1])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    module=types.ModuleType("frozen_scan")
    src=subprocess.check_output(["git","show",BASELINE+":gate_b/scan.py"],cwd=ROOT,text=True)
    exec(compile(src,"frozen_scan.py","exec"),module.__dict__)
    core=ROOT/"evidence/tournament/upstream-5d324254/p4"
    data=dict(scope="CPU replay of real public lidar/IMU/odometry; ordinary sweeps are 0.066m probes, not executed trials",
              original_commit=BASELINE,grid=SectorMap().cell,max_travel_m=MEMORY_DISTANCE_M,max_age_s=MEMORY_MAX_S,
              checks={**regress(),**negative()},straight_fixture=straight_blind_zone(module.SectorMap),
              runs=[replay(p,module.SectorMap) for p in
                (core/"nominal-d-a3-01",core/"nominal-p-a3-02",core/"danger-d-a4-02",ROOT/"evidence/tournament/p4/collect-danger-parallel")])
    for run in data["runs"]:
        print(run["source"],run["ordinary_8s"],run["ordinary_repaired"],
              {a:[(v["reason"],v["unknown_support"],v["unknown_hull"]) for v in rows] for a,rows in run["pivots_repaired"].items()},flush=True)
    for i,r in enumerate(data["runs"][:3]):
        enabled={a for a,rows in r["pivots_repaired"].items() if any(v["authorized"] for v in rows)}
        assert ("3" in enabled if i<2 else "4" in enabled and "3" not in enabled),r
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
