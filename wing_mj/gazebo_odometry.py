"""Independent development-only signed drift decomposition by route tangent and normal."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from gate_scene.geometry import entry, route
from .protocol import OUT


def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))


def dev(trial, output):
    episode=json.loads((trial/"episode.json").read_text())
    seed, angle=episode["seed"],episode["route_angle"]
    source,=trial.glob("engine-*/controls.jsonl.gz")
    points=[entry(angle),*route(angle)]
    with gzip.open(source,"rt") as f: ticks=[json.loads(s) for s in f]
    csvpath=output/f"gazebo-B2-{seed}-odometry.csv.gz"
    start=ticks[0]["start_s"]
    segment=[]
    with gzip.open(csvpath,"wt",newline="") as f:
        writer=csv.writer(f)
        wheel=("fl","fr","rl","rr")
        writer.writerow(["elapsed_s","target_leg","true_x","true_y","true_z","true_roll_rad","true_pitch_rad",
                         "true_yaw_rad","public_x","public_y","public_yaw_rad","error_tangent_mm","error_left_mm",
                         "error_yaw_deg",*(w+"_rpm" for w in wheel),*(w+"_steer_rad" for w in wheel)])
        prior=None
        for t in ticks:
            leg=t["leg"];native=t["true_pose"];pub=t["public_pose"]
            path=np.asarray(points[leg+1])-points[leg]
            tangent=path/np.linalg.norm(path)
            normal=(-tangent[1],tangent[0])
            err=np.asarray(pub[:2])-native[:2]
            vector=1000*np.asarray([tangent@err,normal@err])
            elapsed=t["end_s"]-start
            yaw=math.degrees(wrap(pub[2]-native[5]))
            writer.writerow([elapsed,leg,*native,*pub,*vector,yaw,*t["measured_rpm"],*t["measured_steer_rad"]])
            if not segment or leg!=segment[-1]["leg"]:
                segment.append(dict(leg=leg,start_s=t["start_s"]-start,initial_error_tangent_left_mm=vector.tolist(),
                                    initial_yaw_error_deg=yaw,native_path_m=0.,public_path_m=0.))
            a=segment[-1]
            if prior is not None:
                a["native_path_m"]+=math.dist(prior["true_pose"][:2],native[:2])
                a["public_path_m"]+=math.dist(prior["public_pose"][:2],pub[:2])
            a.update(end_s=elapsed,final_error_tangent_left_mm=vector.tolist(),final_error_norm_mm=1000*np.linalg.norm(err),
                     final_yaw_error_deg=yaw)
            prior=t
    stats={k:episode[k] for k in ("seed","layout","elapsed_s","reason","true_p5_mm","p5_exit_result","four_wheel_contact_fraction")}
    stats.update(segments=segment,tape_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_tape=str(source),
                 convention="public minus truth, tangent toward current waypoint and normal toward its left; both on world XY")
    (output/f"gazebo-B2-{seed}-odometry.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    return stats


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("area",type=Path)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    trials=sorted(a.area.rglob("episode.json"))
    if len(trials)!=2:raise ValueError("two sealed development trials required")
    for f in trials:
        row=dev(f.parent,a.out)
        print({k:v for k,v in row.items() if k!="segments"})
