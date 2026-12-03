"""Exercise the real ODE scorer's terminal interlock on a declared virtual test post."""
import argparse
import csv
import json
import hashlib
import os
from pathlib import Path
import subprocess
from unittest.mock import patch
from tests.golden_wire_probe import ROOT, dump, run_backend


def run(out):
    from gate_b.plant import Plant
    from gate_scene.geometry import projected_box
    reset = Plant.reset
    def register(plant, seed, options):
        result = reset(plant,seed,options)
        x,y,_,roll,pitch,yaw=plant.row.pose
        bx,by,c,s,hx,hy=projected_box(x,y,yaw,roll,pitch)
        radius=.12
        separation=.067
        px=bx+c*(hx+separation+radius)
        py=by+s*(hx+separation+radius)
        ex,ey=plant.surface.boundary
        lines=[f"{px:.16g} {py:.16g} {radius} {len(ex)}"]
        lines.extend(f"{a:.16g} {b:.16g}" for a,b in zip(ex,ey,strict=True))
        (out/"geometry.txt").write_text("\n".join(lines)+"\n")
        (out/"armed.tmp").write_text(str(round(plant.row.t*1e9))+"\n")
        (out/"armed.tmp").replace(out/"armed.txt")
        dump(out/"probe-design.json",dict(virtual_post_m=[px,py,radius],initial_clearance_m=separation,
                                         nominal_forward_mps=.10,seed=seed,pose=plant.row.pose))
        return result
    try:
        with patch.object(Plant,"reset",register):
            run_backend("gazebo",out/"gazebo",True)
    except (ConnectionError,OSError):
        if not (out/"independent-exam-stop.json").exists():
            raise
    receipt=json.loads((out/"independent-exam-stop.json").read_text())
    rows=list(csv.DictReader((out/"gazebo/contacts.csv").open()))
    start=round(receipt["start_s"]*1e9);stop=round(receipt["stop_s"]*1e9)
    window=[r for r in rows if int(r["sim_ns"])>start]
    assert not receipt["domain_violation"] and .050 <= receipt["true_clearance_m"] <= .053
    assert window and int(window[-1]["sim_ns"])==stop
    assert [int(r["sim_ns"]) for r in window]==list(range(start+1_000_000,stop+1,1_000_000))
    assert all(int(r["mask"])==15 and not int(r["body_obstacle"]) for r in window)
    canonical=out/"gazebo/contacts.csv"
    observed=out/"gazebo/exam-contacts.csv"
    fingerprint=hashlib.sha256(canonical.read_bytes()).hexdigest()
    assert fingerprint==hashlib.sha256(observed.read_bytes()).hexdigest()
    dump(out/"proof.json",dict(canonical_and_exam_sha256=fingerprint, measured_ms=len(window),teardown_tail_ms=0,
                                recorded_contact_frames=len(rows),final=receipt))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--worker",action="store_true")
    args=p.parse_args();out=args.out.resolve()
    if args.worker:
        run(out)
        return
    from wing_mj.v2_plugin import build_manifest
    out.mkdir(parents=True,exist_ok=False)
    env={**os.environ,"WING_EXAM_CONFIG":str(out/"geometry.txt"),"WING_V2_GAZEBO_MANIFEST":str(build_manifest()),
         "WING_V2_GAZEBO_SEED":"483099","WING_M3_MU":"1","WING_M3_STEER_RPM":"50","WING_GATE_DELAY_MS":"0",
         "WING_SIM_ENTRY":"tests.native_exam_probe","PYTHONPATH":str(ROOT)}
    subprocess.run([Path.home()/".local/bin/micromamba","run","-p",Path.home()/".local/wing-sim",
                    "bash","gate_a/run.sh","--out",str(out),"--worker"],cwd=ROOT,env=env,check=True)


if __name__=="__main__":
    main()
