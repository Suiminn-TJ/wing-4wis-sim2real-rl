"""Regress the public map and replay only lidar, IMU, odometry and a prescribed turn heading."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .actions import pivot_candidates, pivot_options
from .scan import NOISE_PAD, SectorMap, WHEELS


def regress():
    p=(0.,0.,0.)
    grid=SectorMap()
    assert grid.sweep(0,p,(1,1),.9)["reason"]=="stale_cloud"
    assert grid.sweep(0,p,(0,0),0.)["reason"]=="hold_no_sweep"
    # Synthetic measured two-sided control: every required cell populated explicitly;
    # a pillar or a single unseen wheel cell must then change the decision.
    grid._center(p)
    grid.last=0.
    grid.layers[0:2].fill(0.)
    grid.obstacle_cache=None
    good=grid.sweep(0,p,(1,1),.9)
    assert good["authorized"] and len(good["wheel_support"])==4
    mirror=grid.sweep(0,p,(1,-1),-.9)
    assert mirror["authorized"] and good["support_required"]==mirror["support_required"]
    grid.occupied_history.append((0.,np.array([[65,0]],dtype=int)))
    grid.obstacle_cache=None
    assert grid.sweep(0,p,(1,1),.9)["reason"]=="obstacle"
    grid.occupied_history.clear()
    grid.obstacle_cache=None
    grid.layers[0].fill(-np.inf)
    assert grid.sweep(0,p,(1,1),.9)["reason"]=="unknown_support"
    grid.layers[0].fill(0.)
    grid.layers[1].fill(-np.inf)
    assert grid.sweep(0,p,(1,1),.9)["reason"]=="unknown_hull"
    assert grid.sweep(.26,p,(1,1),.9)["reason"]=="stale_cloud"
    assert not grid.observe(.27,np.empty((0,3)),p,(0.,0.))
    assert not grid.observe(.28,np.array([[1.,0.,-.25]]),p,None)
    # A lower slab may give a dense and perfectly horizontal point cloud. It cannot
    # become wheel support simply by fitting its height as a negative radial slope.
    az=np.linspace(-math.pi,math.pi,440)[None,:]
    el=np.linspace(-math.pi/12,math.pi/12,32)[:,None]
    rays=np.stack(np.broadcast_arrays(np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)),axis=-1)
    for shift in (0.,-.12,-.30,.12):
        ranges=(-.2535+shift)/rays[...,2]
        points=(rays*ranges[...,None])[(ranges>=.9)&(ranges<=3.)]
        plate=SectorMap()
        assert plate.observe(1.,points,p,(0.,0.))
        assert bool(plate.stats["support_hits"])==(shift==0.)
        if shift==-.12:
            # Leave old positive evidence in the projected cells. Reobserving the
            # disconnected lower deck must revoke it even inside the retention TTL.
            below=points[np.hypot(points[:,0],points[:,1])<=2.,:2]
            assert len(below)>0
            plate._mark(0,below,.95)
            plate.observe(1.1,points,p,(0.,0.))
            support=plate._samples(1.1,below)[0]
            assert not support.any()
    # Expired map cells remain unknown even when another aligned scan is fresh.
    old=SectorMap()
    old._center(p)
    old.last=9.
    old.layers[:2].fill(0.)
    old.obstacle_cache=None
    assert old.sweep(9.,p,(1,1),.9)["reason"]=="unknown_support"
    # A large odometry-frame discontinuity must invalidate previous-frame evidence.
    plate.layers[:2,0,0]=1.
    plate.observe(1.1,points,(.5,0.,0.),(0.,0.))
    assert not np.isfinite(plate.layers[0,0,0])
    return dict(known_positive=True,mirror=True,isolated_blocker_rejected=True,
                missing_wheel_rejected=True,missing_hull_rejected=True,
                stale_rejected=True,empty_cloud_no_refresh=True,missing_imu_no_refresh=True,
                stepped_decks_denied=[-.30,-.12,.12],frame_jump_invalidated=True,
                expired_support_with_fresh_scan_denied=True,fresh_disconnected_surface_revokes_old_support=True)


def wheel_tracks(onboard):
    """Public wheel-center trajectories inferred from odometry; not force or contact truth."""
    states=np.asarray([r["pose"] for r in onboard],dtype=float)
    c,s=np.cos(states[:,2]),np.sin(states[:,2])
    tracks={}
    for name,(wx,wy) in zip(("FL","FR","RL","RR"),WHEELS):
        xy=states[:,:2]+np.column_stack((c*wx-s*wy,s*wx+c*wy))
        tracks[name]=dict(distance_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),
                          start_xy=xy[0].tolist(),end_xy=xy[-1].tolist())
    return tracks


def inspect(grid, now, pose, heading, include_cells=False, uncertainty=NOISE_PAD):
    error=math.remainder(heading-pose[2],math.tau)
    if not include_cells and uncertainty==NOISE_PAD:
        return pivot_options(dict(phase=1,heading_rad=error),grid,now,pose)
    arc=math.copysign(min(abs(error),.9),error)
    opts={}
    for action in (3,4):
        rows=[]
        for p in pivot_candidates(action,error):
            check=grid.sweep(now,pose,p,arc,debug=include_cells,uncertainty_m=uncertainty)
            rows.append(dict(pivot=list(p),**check))
        choice=next((r for r in rows if r["authorized"] and r["observable"]),
                    max(rows,key=lambda r:r["covered_fraction"]))
        opts[str(action)]={"pivot":choice["pivot"],"authorized":bool(choice["authorized"] and choice["observable"]),
                           "detail":choice,"candidates":rows}
    return opts


def short(opts):
    return {a:{k:o["detail"].get(k) for k in ("authorized","observable","reason","support_known",
               "support_required","hull_known","hull_required","min_obstacle_m","obstacle_cells","drop_cells")}
            for a,o in opts.items()}


def replay(path):
    # Only use the intended goal heading of the authored task from the design file.
    heading=json.loads((path/"design.json").read_bytes())["outgoing_rad"]
    with gzip.open(path/"onboard.jsonl.gz","rt") as f:
        onboard=[json.loads(line) for line in f]
    final=onboard[-1]
    now,pose=final["t"],final["pose"]
    grid,late,cold=SectorMap(),SectorMap(),SectorMap()
    history=[]
    last_xyz=last_row=None
    with gzip.open(path/"cloud-index.jsonl.gz","rt") as index,gzip.open(path/"clouds.npy.gz","rb") as cloud:
        for line in index:
            row=json.loads(line)
            xyz=np.load(cloud,allow_pickle=False)
            if row["aligned"] and row["generation"]==final["generation"]:
                args=(row["t"],xyz,row["pose"],row["attitude"])
                if grid.observe(*args):
                    history.append(grid.stats)
                    if row["t"]>=now-2.:late.observe(*args)
                    last_xyz,last_row=xyz,row
    if last_row is None:raise ValueError("no aligned observations")
    cold.observe(last_row["t"],last_xyz,last_row["pose"],last_row["attitude"])
    full=inspect(grid,now,pose,heading,True)
    negatives={"last_frame_only":short(inspect(cold,now,pose,heading)),"last_2_s_only":short(inspect(late,now,pose,heading)),
               "no_returns":short(inspect(SectorMap(),now,pose,heading)),
               "stale":short(inspect(grid,now+grid.lifetime+1.,pose,heading))}
    for k in ("last_frame_only","no_returns","stale"):
        if any(v["authorized"] for v in negatives[k].values()):raise AssertionError(k)
    return dict(source=str(path),frame_count=len(history),final_cloud=grid.stats,decisions=full,
                public_wheel_tracks=wheel_tracks(onboard),sectors_m=grid.distances(now,pose),
                uncertainty_48mm=short(inspect(grid,now,pose,heading,uncertainty=2*NOISE_PAD)),negative_controls=negatives)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="*",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    result=dict(synthetic_checks=regress(),source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__),Path(__file__).with_name("scan.py"),Path(__file__).with_name("actions.py"))},
                public_inputs=["lidar xyz","capture-time wheel odometry x/y/yaw","capture-time IMU roll/pitch","task target heading"],
                settings=dict(cell_m=.04,ttl_s=8.,latest_scan_max_age_s=.25,pad_m=NOISE_PAD,obstacle_voxel_m=.004),
                runs={str(r.name):replay(r) for r in args.runs})
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
    for name,row in result["runs"].items():
        print(name,[(a,o["authorized"],o["pivot"],o["detail"]["reason"],round(o["detail"]["covered_fraction"],3),
                     o["detail"]["unknown_support"],o["detail"]["unknown_hull"],o["detail"]["obstacle_cells"],
                     o["detail"]["drop_cells"]) for a,o in row["decisions"].items()])
    print("public map regression",result["synthetic_checks"])


if __name__=="__main__":
    main()
