"""Private offline P4 scorer. Its inputs and results are never loaded by the onboard mapper."""
import argparse
import bisect
import gzip
import json
import math
from pathlib import Path

import numpy as np

from gate_a.policy import wrap
from gate_scene.geometry import WingSurface, obstacle
from .p4_scoring import candidate_geometry


def column_returns(path, surface, end_time):
    """Identify raw returns on the surveyed column for the offline detection audit."""
    cx,cy,radius,height=obstacle(-30)
    top=surface.height(cx,cy)
    with gzip.open(path/"score-20ms.jsonl.gz","rt") as src:
        scored=[json.loads(line) for line in src]
    stamps=[r["t"] for r in scored]
    frames=[]
    with gzip.open(path/"cloud-index.jsonl.gz","rt") as index, gzip.open(path/"clouds.npy.gz","rb") as data:
        for line in index:
            info=json.loads(line)
            stamp=info["t"]
            pts=np.load(data,allow_pickle=False)
            if stamp>end_time:
                break
            if stamp<stamps[0] or stamp>stamps[-1]:
                continue
            i=max(0,bisect.bisect_right(stamps,stamp)-1)
            j=min(i+1,len(stamps)-1)
            v=np.asarray(scored[i]["pose"])
            delta=np.asarray(scored[j]["pose"])-v
            delta[3:]=[wrap(a) for a in delta[3:]]
            v=v+delta*((stamp-stamps[i])/(stamps[j]-stamps[i]) if j!=i else 0.)
            x,y,z,roll,pitch,yaw=v
            cr,sr=math.cos(roll),math.sin(roll)
            cp,sp=math.cos(pitch),math.sin(pitch)
            c,b=math.cos(yaw),math.sin(yaw)
            rot=np.array(((c*cp,c*sp*sr-b*cr,c*sp*cr+b*sr),(b*cp,b*sp*sr+c*cr,b*sp*cr-c*sr),(-sp,cp*sr,cp*cr)))
            coords=(pts+[0,0,.2])@rot.T+[x,y,z]
            radial=np.hypot(coords[:,0]-cx,coords[:,1]-cy)
            shell=(np.abs(radial-radius)<=.024)&(coords[:,2]>top+.04)&(coords[:,2]<top+height+.024)
            if shell.any():
                hits=coords[shell,2]-top
                frames.append({"t":stamp,"hits":int(shell.sum()),"min_range_m":float(np.linalg.norm(pts[shell],axis=1).min()),
                               "column_z_min_m":float(hits.min()),"column_z_max_m":float(hits.max())})
    return {"counted_frames":len(frames),"hits":sum(f["hits"] for f in frames),
            "last_observation_age_s":end_time-frames[-1]["t"] if frames else None,"frames":frames,
            "definition":"offline cylindrical side +/-24 mm, 40 mm above base to 24 mm above top; aligned to scorer pose; excluded from onboard decisions"}


def judge(path,surface):
    summary=json.loads((path/"summary.json").read_text())
    design=summary["design"]
    arrival=summary.get("arrival")
    if arrival is None:
        return {"case":path.name,"arrived":False,"run_status":summary["status"]}
    pose=arrival["scorer_pose"]
    target=design["target"]
    dx=math.dist(pose[:2],target[:2])
    dyaw=abs(math.degrees(wrap(pose[5]-target[2])))
    goal=design["outgoing_rad"]
    candidates=candidate_geometry(surface,pose,goal)["first_3_active_seconds"]["actions"]
    return {"case":path.name,"arrived":True,"fixture":design["fixture"],"layout":design["layout"],
            "scorer_only":True,"xy_error_m":dx,"yaw_error_deg":dyaw,"within_registered_pose":dx<=.03 and dyaw<=3.,
            "actual_initial_steer_rad":summary["initial"]["angles"],"actual_arrival_steer_rad":arrival["angles"],
            "private_column_return_audit":column_returns(path,surface,arrival["t"]),
            "initial_turn_error_deg":math.degrees(wrap(goal-pose[5])),"modelled_candidates":candidates,
            "basis":"Original CAD, observed arrival pose and fixed initial roll/pitch. Ideal candidate arc only; realized motion scored from native ODE separately."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    surface=WingSurface()
    rows=[judge(run,surface) for run in args.runs]
    args.out.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    for row in rows:
        print(row["case"],{a:[round(v["min_post_m"]*1000,2) for v in vals]
                            for a,vals in row.get("modelled_candidates",{}).items()})

if __name__=="__main__":
    main()
