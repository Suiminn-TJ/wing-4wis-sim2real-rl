"""Validate an upstream SW1 STOP against a moving, owned Gazebo chassis."""
import argparse
import gzip
import json
import math
from pathlib import Path
import shutil

from gate_a.mission import reset_and_claim
from gate_a.ros_sensors import Sensors
from gate_b.tournament_profile import profiled_world
from gate_scene.geometry import WingSurface, entry, TAG_YAW
from .session import Session


def test(sim, sensors):
    row=reset_and_claim(sim,WingSurface(),(*entry(-30),TAG_YAW),[0.]*4,1,sensors,seat_above_skin_m=.052)
    deadline=row.t+4.
    while max(abs(v) for v in row.rpm)<5:
        if row.t>=deadline:
            raise RuntimeError("could not produce a moving SW1 test case")
        sim.tick(mode=1,forward=.08/sim.tuning[0])
        row=sim.read()
    owner=row.owner
    start=row.t
    initial_rpm=row.rpm
    if row.stopped or owner==0:
        raise AssertionError("STOP must preempt a moving owned chassis")
    generation=row.generation
    event_offset=len(sim.events)
    sim.tick(mode=1,switch="stop",stop_edge=True)
    op=sim.bus.op
    revoked_at_acceptance=sim.bus.owner==0
    frames=[]
    low_since=None
    completion=None
    while True:
        row=sim.read()
        low=max(map(abs,row.rpm))<=.5
        low_since=(low_since if low_since is not None else row.t) if low else None
        progress=sim.bus.results.get(op,[0])[0]
        frames.append(dict(t=row.t,seq=row.seq,owner=row.owner,operation=row.operation,
                           stopped=row.stopped,rpm=row.rpm,phase=sim.control.phase,progress=progress))
        if row.generation!=generation or row.t-start>6.:
            break
        if completion is None and progress==3:
            completion=row.t
        if sim.control.phase in ("idle","blocked") and len(frames)>1:
            break
        sim.tick(mode=1,switch="stop")
    stops=[event for event in sim.events[event_offset:] if event.get("command")=="stop"]
    checks=dict(accepted_and_service_revoked=bool(op and revoked_at_acceptance),
                physical_revoked=all(f["owner"]==0 for f in frames),
                observed_braking=any(not f["stopped"] for f in frames),
                one_stop_edge=len(stops)==1,
                same_physical_generation=row.generation==generation,
                new_stationary_feedback=bool(row.stopped and low_since is not None
                                             and row.t-low_since>=.20-1e-8),
                h16_confirmed=bool(completion is not None and row.t>completion and sim.control.phase=="idle"))
    return dict(passed=all(checks.values()),checks=checks,original_owner=owner,stop_operation=op,
                initial_rpm=initial_rpm,service_time=start,operation_completed_at=completion,
                physical_stationary_since=low_since,h16_confirmed_at=row.t,frames=frames,events=sim.events[event_offset:])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--domain",type=int,default=115)
    parser.add_argument("--angle",type=int,default=-30,choices=[-30])
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        with profiled_world(args,args.out) as (address,contacts):
            sensors=Sensors()
            try:
                with Session(address) as sim:
                    report=test(sim,sensors)
            finally:
                sensors.close()
            (args.out/"stop.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
            print("physical SW1 STOP:", report["checks"])
            if not report["passed"]:
                raise AssertionError("physical SW1 STOP did not meet all criteria")
    finally:
        raw=args.out/"contacts.csv"
        if raw.exists():
            with raw.open("rb") as inp,gzip.open(raw.with_suffix(".csv.gz"),"xb") as out:
                shutil.copyfileobj(inp,out)
            raw.unlink()


if __name__=="__main__":
    main()
