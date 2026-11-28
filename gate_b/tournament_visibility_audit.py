"""Identify missing A4 swept support cells from archived public scan and wheel/IMU odometry."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .scan import LIDAR_Z, WHEEL_RADIUS, SectorMap


def scan_coords(pose,attitude,xyz):
    x,y,yaw=pose
    roll,pitch=attitude
    cr,sr=math.cos(roll),math.sin(roll)
    cp,sp=math.cos(pitch),math.sin(pitch)
    cy,sy=math.cos(yaw),math.sin(yaw)
    rot=np.array(((cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr),
                  (sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr)))
    origin=np.array((x,y))+LIDAR_Z*rot[:,2]
    return origin,rot,origin+xyz@rot.T


def angular_bin(points):
    az=np.arctan2(points[:,1],points[:,0])
    el=np.arctan2(points[:,2],np.linalg.norm(points[:,:2],axis=1))
    col=np.rint((az+math.pi)*439/math.tau).astype(int)
    ring=np.rint((el+math.pi/12)*31/(math.pi/6)).astype(int)
    return ring,col


def analyse(root):
    with gzip.open(root/"onboard.jsonl.gz","rt") as f:
        rows=[json.loads(line) for line in f]
    # The final ingress sample is the physical arrival, before calling the turn guard.
    onset=next((i for i,r in enumerate(rows) if r.get("stage") in ("turn","turn_guard")),len(rows))
    arrival=next(r for r in reversed(rows[:onset]) if "pose" in r)
    now=arrival["t"]
    heading=json.loads((root/"design.json").read_text())["outgoing_rad"]
    angle=math.remainder(heading-arrival["pose"][2],2*math.pi)
    angle=math.copysign(min(abs(angle),.9),angle)
    grid=SectorMap()
    clouds=[]
    with gzip.open(root/"cloud-index.jsonl.gz","rt") as meta,gzip.open(root/"clouds.npy.gz","rb") as data:
        for line in meta:
            rec=json.loads(line)
            xyz=np.load(data,allow_pickle=False).astype(float)
            if rec["t"]>now:break
            if not rec["aligned"]:continue
            x=rec["pose"];att=rec["attitude"];stamp=rec["t"]
            if not grid.observe(stamp,xyz,x,attitude=att):continue
            xyz=xyz[np.isfinite(xyz).all(1)&(np.linalg.norm(xyz,axis=1)>=.9-1e-6)]
            origin,rot,xy=scan_coords(x,att,xyz)
            rb,cb=angular_bin(xyz)
            ranges=np.full((32,440),np.inf)
            valid=(rb>=0)&(rb<32)&(cb>=0)&(cb<440)
            np.minimum.at(ranges,(rb[valid],cb[valid]),np.linalg.norm(xyz[valid],axis=1))
            cells=np.floor(xy/grid.cell).astype(int)
            support=grid.last_support_xy.copy()
            grounds=np.floor(support/grid.cell).astype(int)
            clouds.append((stamp,origin,rot,cKDTree(xy),cKDTree(support),
                           set(map(tuple,cells)),set(map(tuple,grounds)),ranges))
    probe=grid.sweep(now,arrival["pose"],(1,-1),angle,debug=True)
    expires_without_refresh=[]
    original_lifetime=grid.lifetime
    # Keep the exact action/pose fixed and remove older real evidence. This is a
    # no-refresh sensitivity calculation only. Every admitted real command still
    # uses the configured lifetime and the actual current geometry.
    for delay in (.2,.5,1.,1.5,2.,3.):
        grid.lifetime=original_lifetime-delay
        grid.obstacle_cache=None
        future=grid.sweep(now,arrival["pose"],(1,-1),angle,debug=True)
        expires_without_refresh.append([delay,future["unknown_support"],future["unknown_hull"]])
        if delay==3.:
            cells_at_risk=np.array([r["body_xy"] for r in future["missing_support"]])
            approach={}
            if len(cells_at_risk):
                # Geometry of a candidate last scan only (no points fabricated). Radius
                # is 0.90 m BEFORE the registered stop; point-to-sensor XY distances
                # diagnose whether the nominal ±15 degree elevation can see the tread.
                for deg in range(-180,180,5):
                    yaw=math.radians(deg)
                    source=.90*np.array([math.cos(yaw),math.sin(yaw)])
                    dxy=np.linalg.norm(cells_at_risk-source,axis=1)
                    approach[deg]={"min":float(dxy.min()), "median":float(np.median(dxy)),
                                   "above_0.95m":int((dxy>=.95).sum())}
                best=max(approach,key=lambda k:(approach[k]["above_0.95m"],approach[k]["min"]))
                approach_result={"endangered_cells":len(cells_at_risk),"forward_left_centroid":cells_at_risk.mean(axis=0).tolist(),
                                 "candidate_scan_position_body_deg":best,"distance":approach[best]}
            else:approach_result=None
    grid.lifetime=original_lifetime
    observed=[]
    support_coords={tuple(m["odom_xy"]):m for m in probe["missing_support"]}
    hull_coords={tuple(m["odom_xy"]):m for m in probe["missing_hull"]}
    unique={**hull_coords,**support_coords}
    for coord,meta in unique.items():
        xy=np.asarray(coord)
        ix=tuple(np.floor(xy/grid.cell).astype(int))
        ranges=Counter()
        nearest_all=[]
        for stamp,origin,rot,alltree,suptree,allcells,supcells,raster in clouds:
            fresh=now-stamp<=grid.lifetime
            # Work only in the measured motor/IMU frame. The nominal tyre plane is
            # a visibility diagnostic, never used to fabricate a depth or map return.
            z=-LIDAR_Z-WHEEL_RADIUS
            body_xy=np.linalg.solve(rot[:,:2],xy-origin-rot[:,2]*z)
            v=np.array([*body_xy,z])
            distance=float(np.linalg.norm(v))
            el=math.atan2(z,math.hypot(*body_xy))
            r,c=angular_bin(v[None])
            if fresh:
                if distance<.9:ranges["inside_min_range"]+=1
                elif el< -math.pi/12:ranges["nominal_below_lowest_ring"]+=1
                elif 0<=r[0]<32:
                    seen=raster[r[0],c[0]]
                    tag=("no_stored_return" if not np.isfinite(seen) else
                         "return_over_12cm_closer" if seen<distance-.12 else
                         "return_over_12cm_farther" if seen>distance+.12 else "return_within_12cm")
                    ranges[tag]+=1
            nearest_all.append((fresh,stamp,float(alltree.query(xy)[0]),float(suptree.query(xy)[0]),
                                ix in allcells,ix in supcells))
        fresh=[r for r in nearest_all if r[0]]
        observed.append(dict(odom_xy=coord,body_xy=meta["body_xy"],grid_age_s=meta["age_s"],
            missing_support=coord in support_coords, missing_hull=coord in hull_coords,
            actual_hits_in_cell_fresh_scans=sum(r[4] for r in fresh),
            support_hits_in_cell_fresh_scans=sum(r[5] for r in fresh),
            actual_hits_in_cell_all_scans=sum(r[4] for r in nearest_all),
            support_hits_in_cell_all_scans=sum(r[5] for r in nearest_all),
            nearest_fresh_return_m=min(r[2] for r in fresh),nearest_fresh_support_m=min(r[3] for r in fresh),
            nearest_all_support_m=min(r[3] for r in nearest_all), nominal_tangent_visibility_fresh=dict(ranges)))
    missing=[row for row in observed if tuple(row["odom_xy"]) in support_coords]
    summarize=Counter()
    for r in missing:
        if r["support_hits_in_cell_fresh_scans"]:cause="fresh_support_return_in_cell"
        elif r["actual_hits_in_cell_fresh_scans"]:cause="fresh_point_present_not_classified_support"
        elif r["support_hits_in_cell_all_scans"]:cause="past_support_only"
        else:cause="no_raw_support_in_cell_anytime"
        summarize[cause]+=1
    return dict(source=root.name,public_inputs=["design.outgoing_rad","onboard.pose/t","cloud-index","clouds.npy"],
        scan_code_sha256=hashlib.sha256(Path(__file__).with_name("scan.py").read_bytes()).hexdigest(),
        scans=len(clouds),fresh_scans=sum(now-r[0]<=grid.lifetime for r in clouds),t=now,
        angle=angle,pivot=[1,-1],guard={k:v for k,v in probe.items() if not k.startswith("missing_")},
        no_refresh_sensitivity_columns=["delay_s","unknown_support","unknown_hull"],
        fixed_pose_no_new_evidence=expires_without_refresh, candidate_view_geometry=approach_result,
        missing_support_causes=dict(summarize),missing_cells=observed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    output=[analyse(p) for p in args.source]
    with args.out.open("x") as f:
        json.dump(output,f,indent=2,allow_nan=False)
        f.write("\n")
    print([(r["source"],r["guard"]["reason"],r["missing_support_causes"]) for r in output])
