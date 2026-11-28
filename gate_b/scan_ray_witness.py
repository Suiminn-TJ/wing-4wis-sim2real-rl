"""Independent segment/AABB proof for a nominated odometry grid cell on recorded public beams."""
import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np


def witnesses(directory, target, cell=.04, age=8.):
    with gzip.open(directory/"onboard.jsonl.gz","rt") as f:
        end=json.loads(list(f)[-1])
    box=np.floor(np.asarray(target)/cell)*cell
    count=frames=0
    examples=[]
    with gzip.open(directory/"cloud-index.jsonl.gz","rt") as meta,gzip.open(directory/"clouds.npy.gz","rb") as source:
        for line in meta:
            r=json.loads(line)
            raw=np.load(source,allow_pickle=False)
            if not r["aligned"] or r["generation"]!=end["generation"] or end["t"]-r["t"]>age:continue
            x,y,ya=r["pose"]
            roll,pitch=r["attitude"]
            cs,sn=math.cos(ya),math.sin(ya)
            cr,sr=math.cos(roll),math.sin(roll)
            cp,sp=math.cos(pitch),math.sin(pitch)
            xy=np.array(((cs*cp,cs*sp*sr-sn*cr,cs*sp*cr+sn*sr),
                         (sn*cp,sn*sp*sr+cs*cr,sn*sp*cr-cs*sr)))
            o=np.array([x,y])+.20*xy[:,2]
            delta=raw@xy.T
            # u in [0,1] is a position on this actual return. Intersect the odometry
            # cell and both body heights, then erode its end by the raw-range noise.
            dz=raw[:,2].astype(float)
            rng=np.linalg.norm(delta,axis=1)
            with np.errstate(divide="ignore",invalid="ignore"):
                tx=(box[0]+np.array([[0.],[cell]])-o[0])/delta[:,0]
                ty=(box[1]+np.array([[0.],[cell]])-o[1])/delta[:,1]
                uz=(np.array([[.0685],[.1385]])-.20)/dz
                start=np.maximum.reduce((np.zeros(len(raw)),tx.min(axis=0),ty.min(axis=0),uz.min(axis=0)))
                stop=np.minimum.reduce((1.-.024/np.maximum(rng,1e-12),tx.max(axis=0),ty.max(axis=0),uz.max(axis=0)))
            runs=np.flatnonzero((start<stop)&(dz<0)&np.isfinite(raw).all(axis=1)&(np.linalg.norm(raw,axis=1)>=.9-1e-6))
            count+=len(runs)
            frames+=int(bool(len(runs)))
            for k in runs[:1]:
                mid=(start[k]+stop[k])*.5
                witness=dict(cloud_i=r["i"],point_i=int(k),stamp=r["t"],age_s=end["t"]-r["t"],
                             sensor_xyz=raw[k].tolist(),capture_pose=r["pose"],roll_pitch_rad=r["attitude"],
                             traversed_xy=(o+mid*delta[k]).tolist(),body_height_m=float(.20+mid*dz[k]))
                if len(examples)<3:examples.append(witness)
                else:examples[-1]=witness
    return dict(run=directory.name,odom_xy=target,grid_origin_xy=box.tolist(),cell_m=cell,ttl_s=age,
                actual_beams=count,distinct_frames=frames,examples=examples)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories",nargs="+",type=Path)
    p.add_argument("--cell",nargs=2,required=True,type=float)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    data=[witnesses(d,a.cell) for d in a.directories]
    with a.out.open("x") as f:json.dump(data,f,indent=2,allow_nan=False)
    print([(r["run"],r["actual_beams"],r["distinct_frames"]) for r in data])
