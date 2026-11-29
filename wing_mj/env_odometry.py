"""Private, offline encoder-distance and heading diagnostics on paired native control tapes."""
import csv
import gzip
import json
import math
from pathlib import Path
import numpy as np

from .protocol import OUT


def read(path,gazebo):
    with gzip.open(path,"rt") as f:
        events=list(csv.DictReader(f))
    def column(name):
        return np.array([float(e[name]) for e in events])
    if gazebo:
        names=("elapsed_s","target_leg","true_x","true_y","true_yaw_rad","public_x","public_y","public_yaw_rad","true_roll_rad","true_pitch_rad")
        wheels=([column(w+"_steer_rad") for w in ("fl","fr","rl","rr")],
                [column(w+"_rpm") for w in ("fl","fr","rl","rr")])
    else:
        names=("t","leg","x","y","yaw","nav_x","nav_y","nav_yaw","roll","pitch")
        wheels=([column("steer_"+w) for w in ("fl","fr","rl","rr")],
                [column("rpm_"+w) for w in ("fl","fr","rl","rr")])
    t,leg,x,y,yaw,px,py,pyaw,roll,pitch=map(column,names)
    angles,rpm=map(np.asarray,wheels)
    encoder=np.stack([(rpm*np.cos(angles)).mean(0),(rpm*np.sin(angles)).mean(0)])*.0535*math.tau/60
    step=np.diff(t)
    if not np.allclose(step,.02,rtol=0,atol=1e-8):
        raise ValueError(f"unpaired control ticks in {path}")
    cy=np.cos(np.unwrap(yaw)[:-1]+.5*np.diff(np.unwrap(yaw)))
    sy=np.sin(np.unwrap(yaw)[:-1]+.5*np.diff(np.unwrap(yaw)))
    dx,dy=np.diff(x),np.diff(y)
    actual=np.stack([cy*dx+sy*dy,cy*dy-sy*dx])/step
    estimated=(encoder[:,1:]+encoder[:,:-1])*.5
    rows=[]
    for target in sorted(set(leg)):
        ix=np.flatnonzero((leg[:-1]==target)&(leg[1:]==target))
        if len(ix)==0:continue
        i=ix[-1]+1
        nominal=estimated[:,ix]
        true=actual[:,ix]
        scale=np.sum(nominal*true)/np.sum(nominal*nominal)
        err=[px[i]-x[i],py[i]-y[i]]
        rows.append(dict(leg=int(target),ticks=len(ix),end_s=t[i],end_error_world_mm=[1000*v for v in err],
            end_error_norm_mm=1000*math.hypot(*err),
            end_yaw_error_deg=math.degrees(math.remainder(pyaw[i]-yaw[i],math.tau)),
            true_path_m=float(np.hypot(dx[ix],dy[ix]).sum()),
            wheel_path_m=float(np.linalg.norm(nominal,axis=0).sum()*.02),
            body_to_encoded_ls_ratio=float(scale),equivalent_rolling_distance_mm_per_rad=float(scale*.0535*1000),
            peak_roll_pitch_deg=np.degrees(np.max(abs(np.stack([roll[ix],pitch[ix]])),axis=1)).tolist()))
    return rows


def main():
    records={}
    for seed in (101,102):
        records["gazebo_B2_"+str(seed)]=read(OUT/f"gazebo-B2-{seed}-odometry.csv.gz",True)
    folders=[OUT/"diagnosis",OUT/"belt-calibration",*sorted((OUT/"diagnosis").glob("*/"))]
    for folder in folders:
        name=str(folder.relative_to(OUT))
        for p in sorted(folder.glob("B*-*.csv.gz")):
            if p.with_suffix("").with_suffix(".json").is_file():
                records[name+"/"+p.stem.split(".")[0]]=read(p,False)
    (OUT/"paired-route-odometry.json").write_text(json.dumps({
        "metric":"Least-squares true horizontal body velocity vs symmetric mechanical encoder velocity using 0.0535 m. Includes slip and tilt projection.",
        "records":records},indent=2,allow_nan=False)+"\n")
    for k,rows in records.items():print(k,[round(row["body_to_encoded_ls_ratio"],4) for row in rows])

if __name__=="__main__":main()
