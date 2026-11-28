"""Read-only rumble/clearance score of executed or rejected P4 decision windows."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from gate_scene.geometry import WingSurface
from gate_scene.score import ClearanceTrace


def read_review(root,surface):
    report=json.loads((root/"summary.json").read_text())
    output=[]
    for event in report.get("turn_decisions",[]):
        start=round(event["begin"]*1e9)
        end=round(event.get("end",event["begin"])*1e9)
        if end==start:
            output.append(dict(authorized=event["authorized"],steps=0,reason=report.get("turn_status")))
            continue
        geometry=ClearanceTrace(surface,-30)
        last=start
        initial_yaw=initial_position=None
        final_yaw=final_position=None
        full=steps=post=wing=0
        with gzip.open(root/"contacts.csv.gz","rt") as stream:
            for row in csv.DictReader(stream):
                t=int(row["sim_ns"])
                if t<start:
                    continue
                if t>end:
                    break
                if t==start:
                    initial_yaw=float(row["yaw"])
                    initial_position=[float(row["x"]),float(row["y"])]
                    continue
                if t!=last+1_000_000:
                    raise ValueError(f"nonconsecutive native step {last} -> {t}")
                last=t
                steps+=1
                full+=int(int(row["mask"])==15)
                post+=int(bool(int(row["obstacle_mask"]) or int(row["body_obstacle"])))
                wing+=int(bool(int(row["body_wing"])))
                geometry.sample(row,int(row["step"]),t,True)
                final_yaw=float(row["yaw"])
                final_position=[float(row["x"]),float(row["y"])]
        if last!=end or initial_yaw is None:
            raise ValueError("native contact window incomplete")
        output.append(dict(authorized=event["authorized"],begin_s=start*1e-9,end_s=end*1e-9,
                           steps=steps,four_wheel_steps=full,post_contact_steps=post,body_wing_steps=wing,
                           full_contact_rate=full/steps,clearance=geometry.result(),
                           realized_yaw_deg=math.degrees(math.remainder(final_yaw-initial_yaw,2*math.pi)),
                           realized_planar_displacement_m=math.dist(initial_position,final_position),
                           active_s=event["active_s"],peak_measured_wheel_rpm=event.get("peak_active_wheel_rpm"),
                           motion_ticks=event.get("active_measured_motion_ticks")))
    return dict(source="native Gazebo 1ms contacts.csv.gz; initial world pose matched at feedback timestamp",
                case=root.name,windows=output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+",type=Path)
    args=parser.parse_args()
    surface=WingSurface()
    for root in args.runs:
        result=read_review(root,surface)
        (root/"native-option-check.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(root.name,[(r["steps"],r.get("realized_yaw_deg")) for r in result["windows"]])
