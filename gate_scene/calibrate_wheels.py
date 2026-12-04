"""Calibrate wheel compliance without access to the held-out P4 trial."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from bench.scene.prepare import write_xml

from gate_a.run import world
from gate_a.ros_sensors import Sensors
from gate_h16.session import Session
from gate_h16.units import ModeArbiterUnits
from gate_scene.geometry import WingSurface

WHEELS=("fl","fr","rl","rr")
ENV_DEFAULT={"WING_TIRE_KP":"1000000","WING_TIRE_KD":"100","WING_TIRE_SUSPENSION":"0",
             "WING_SUSPENSION_K":"5600","WING_SUSPENSION_D":"90","WING_SUSPENSION_REF":"-0.0044"}
ROOT=Path(__file__).resolve().parents[1]


def advance(sim,row,seconds,**request):
    start=row.t
    while row.t-start<seconds-1e-9:
        sim.tick(**request)
        row=sim.read()
    return row


def place(sim,row,pose):
    for _ in range(600):
        if row.stopped and not row.owner and not sim.bus.owner and sim.control.phase=="idle":
            break
        sim.tick(switch="stop")
        row=sim.read()
    else:
        raise RuntimeError("Previous calibration state did not disarm")
    sim.reset_pose(*pose)
    return advance(sim,sim.read(),1.5,switch="stop")


def measure(sim,surface):
    row=sim.read()
    units=ModeArbiterUnits.from_session(sim)
    windows=[]
    # A distant patch of the same world's z=0 ground plane, outside the aircraft.
    # The last two held still windows use the P2 area and the independently surveyed
    # main-route worst fixed cross section. Neither uses the P4 seed 202 outcome.
    sites=[("level",(240.,240.,1.074,0.)),
           ("p2",(-42.08,-94.87,surface.height(-42.08,-94.87)+.074,-math.pi/6)),
           ("worst",(-40.87,-95.17,surface.height(-40.87,-95.17)+.074,-math.pi/6))]
    for key,pose in sites:
        row=place(sim,row,pose)
        start=row.t
        row=advance(sim,row,2.,switch="stop")
        windows.append(dict(name=key,start=start,end=row.t,pose=pose))
        row=advance(sim,row,.08,switch="stop")
    for name,body_command in (("route_motion",(-.050,-.12)),("cross_slope",(.13,0.))):
        if name=="cross_slope":
            row=place(sim,row,sites[-1][1])
        for _ in range(150):
            if sim.control.phase=="drive":
                break
            sim.tick(mode=5)
            row=sim.read()
        else:
            raise RuntimeError("Calibration motion could not claim Mode-Switch & Handover FSM")
        start=row.t
        vx,vy=body_command
        row=advance(sim,row,4.,**units.encode(5,forward_mps=vx,left_mps=vy))
        if name=="cross_slope":
            vx,vy=.06,.08
        row=advance(sim,row,2.,**units.encode(5,forward_mps=vx,left_mps=vy))
        windows.append(dict(name=name,start=start,end=row.t))
        row=advance(sim,row,.08,mode=5)
    sim.tick(switch="stop")
    return windows


def summarize(raw,windows,rest=0.):
    result={}
    with (gzip.open(raw,"rt") if raw.suffix==".gz" else raw.open()) as src:
        records=list(csv.DictReader(src))
    for w in windows:
        lo,hi=round(w["start"]*1e9),round(w["end"]*1e9)
        segment=[r for r in records if lo<int(r["sim_ns"])<=hi]
        if len(segment)!=(hi-lo)//1_000_000:
            raise ValueError("Missing physics steps")
        stamps=np.array([int(r["sim_ns"]) for r in segment])
        if not np.all(np.diff(stamps)==1_000_000):
            raise ValueError("Duplicate or non-monotone physics steps")
        def col(key):
            return np.array([float(r[key]) for r in segment])
        depths=np.column_stack([col("depth_"+name) for name in WHEELS])
        travel=np.column_stack([col("travel_"+name) for name in WHEELS])
        forces=np.column_stack([col("up_"+name) for name in WHEELS])
        if not all(np.isfinite(v).all() for v in (depths,travel,forces,col("z"))):
            raise ValueError("Nonfinite wheel mechanics")
        mask=col("ground_mask" if w["name"]=="level" else "mask").astype(int)
        normal_load=forces.sum(axis=1)
        result[w["name"]]=dict(steps=len(segment),four_steps=int(sum(mask==15)),
            four_fraction=float(np.mean(mask==15)), wheel_steps=[int(sum((mask>>i)&1)) for i in range(4)],
            depth_mm_median=(1000*np.median(depths,axis=0)).tolist(),
            travel_mm_median=(1000*np.median(travel,axis=0)).tolist(),
            total_compression_mm_median=(1000*np.median(depths+travel-rest,axis=0)).tolist(),
            depth_mm_max=float(1000*depths.max()),travel_mm_max=float(1000*abs(travel).max()),
            vertical_load_N_median=np.median(forces,axis=0).tolist(),
            vertical_load_sum_N_median=float(np.median(normal_load)),
            chassis_z_spread_mm_p99_p01=float(1000*np.ptp(np.quantile(col("z"),[.01,.99]))),
            chassis_z_peak_to_peak_mm=float(1000*np.ptp(col("z"))),
            body_wing_steps=int(sum(col("body_wing")>0)),obstacle_steps=int(sum(col("body_obstacle")>0)),
            planar_distance_m=math.hypot(col("x")[-1]-col("x")[0],col("y")[-1]-col("y")[0]))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--domain",type=int,default=106)
    args=parser.parse_args()
    # Elevate the original ground in this calibration-only copy to clear the airport mesh.
    # All formal wing geometry and collision/ODE parameters remain the same.
    args.angle=-args.domain
    base=Path("build/gate-scene")
    xml=ET.parse(base/"gate-minus30.world")
    plane=xml.find("world/model[@name='ground_plane']")
    ET.SubElement(plane,"pose").text="0 0 1 0 0 0"
    write_xml(xml,base/f"gate-minus{args.domain}.world")
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    surface=WingSurface()
    config={k:os.environ.get(k,d) for k,d in ENV_DEFAULT.items()}
    with world(args,out) as (address,raw):
        sensors=Sensors()
        try:
            with Session(address) as sim:
                windows=measure(sim,surface)
        finally:
            sensors.close()
    summary=summarize(raw,windows,float(config["WING_SUSPENSION_REF"]) if config["WING_TIRE_SUSPENSION"]=="1" else 0.)
    result=dict(config=config,windows=windows,results=summary,
                sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                   (Path("src/wing_nav_chassis_sim/urdf/chassis.urdf.xacro"),Path("gate_scene/contacts.cpp"),
                    base/f"gate-minus{args.domain}.world",Path("build/gate-scene/libgate_scene_contacts.so"))})
    (out/"calibration.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    zipped=raw.with_suffix(".csv.gz")
    with raw.open("rb") as src,gzip.open(zipped,"wb",compresslevel=3) as dst:
        shutil.copyfileobj(src,dst)
    with gzip.open(zipped,"rb") as src:
        if hashlib.sha256(raw.read_bytes()).digest()!=hashlib.sha256(src.read()).digest():
            raise ValueError("Calibration archive checksum mismatch")
    raw.unlink()
    for name,s in summary.items():
        print(name,s["four_fraction"],s["depth_mm_median"],s["travel_mm_median"],
              s["chassis_z_spread_mm_p99_p01"],s["depth_mm_max"],flush=True)


if __name__=="__main__":
    main()
