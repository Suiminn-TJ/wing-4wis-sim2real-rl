"""Compare a candidate release against the existing sim bridge without installing it."""
import argparse
import difflib
import hashlib
import json
import math
from pathlib import Path
import subprocess

import yaml
from gate_b.plant import primitives, requested_motion
from gate_b.motion_guard import guarded_command
from gate_b.actions import OMEGA_MAX
from gate_h16 import transport
from gate_h16.units import H16Units
from gate_h16.session import Sample


def sha(data):
    return hashlib.sha256(data).hexdigest()


def simulate_command(folder, yaml_path):
    clock = transport.SimClock()
    clock.now = 5.
    transport.FROZEN = folder
    _, module, controller_type, sticks = transport.frozen_modules(clock)
    bus = transport.Bus(clock, 1, [])
    client = transport.transport_client(module, bus)
    sample = Sample(t=clock.now, fault=False, owner=0, operation=0, stopped=True,
                    angles=[0.]*4, rpm=[0.]*4)
    bus.observe(sample)
    cfg = yaml.safe_load(yaml_path.read_bytes())
    from importlib import import_module
    units=H16Units.from_config(cfg,import_module(sticks.__module__))
    tuning=units.tuning
    controller = controller_type(client, *tuning)
    onboard = dict(phase=1, lookahead=[2.,0.],heading_rad=-math.pi/2, mode=4)
    results = {}
    for a,pivot in [(3,(-1,-1)), (5,(0,0))]:
        request = primitives(a,onboard,pivot,units)
        motion = requested_motion(request,units)
        if a == 5:
            check = dict(reason="unknown_support", obstacle_cells=0, drop_cells=0, authorized=False)
            request, label = guarded_command(a,request,motion,check,True)
            assert label == "caution_entry"
        predicted = requested_motion(request,units)
        h16 = sticks("control",request["mode"],2,pivot,request["forward"],request["left"],request["turn"])
        vel = import_module(sticks.__module__).velocity(h16,*tuning)
        results[str(a)] = {"expected_yaw_rad_s":predicted[2],"h16_reference_yaw_rad_s":vel[2],
                           "reference_xy_m":list(vel[3:]),
                           "matches":math.isclose(predicted[2],vel[2],abs_tol=1e-9)}
    stop = None
    if "stop_edge" in sticks._fields:
        ack = client.send("claim").result()
        assert ack.accepted, ack.message
        client.accept_claim(ack)
        sample.update(owner=client.session,t=clock.now+.02)
        clock.now=sample.t
        bus.observe(sample)
        stop_edge = sticks("stop",1,0,(0,0),0.,0.,0.,stop_edge=True)
        controller.tick(stop_edge,clock.now,frame_received=clock.now)
        receipt = controller.future.result()
        clock.now += .02
        sample.update(t=clock.now)
        bus.observe(sample)
        controller.tick(stop_edge._replace(stop_edge=False),clock.now,frame_received=clock.now)
        stop = {"accepted":receipt.accepted,"message":receipt.message,
                "phase_after_receipt":controller.phase,"status":controller.status}
    return {"yaw_cases":results,"sw1_stop_edge":stop,"high_gear_yaw_rad_s":tuning[1],
            "common_pivot_cap_rad_s":OMEGA_MAX}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    upstream=args.candidate.resolve()
    root=transport.ROOT
    args.output.mkdir(parents=True,exist_ok=False)
    vendor=root/"vendor"
    sdk=upstream/"chassis_sdk"
    ros=upstream/"chassis_ros/src/chassis_ros"
    changed=[]
    patch=[]
    items=[]
    for name in subprocess.check_output(["git","-C",str(root),"ls-files","vendor"],text=True).splitlines():
        local=root/name
        rel=local.relative_to(vendor)
        src=(sdk if rel.parts[0]=="chassis_sdk" else ros).joinpath(*rel.parts[1:])
        a,b=local.read_bytes(),src.read_bytes()
        items.append({"vendor_path":name,"upstream_path":str(src.relative_to(upstream)),
                      "frozen_sha256":sha(a),"upstream_sha256":sha(b),"changed":a!=b})
        if a!=b:
            changed.append(name)
            patch.extend(difflib.unified_diff(a.decode().splitlines(True),b.decode().splitlines(True),
                                              fromfile=name,tofile="upstream/"+str(src.relative_to(upstream))))
    revision=subprocess.check_output(["git","-C",str(upstream),"rev-parse","HEAD"],text=True).strip()
    (args.output/"vendor.diff").write_text("".join(patch))
    baseline=simulate_command(vendor/"h16",vendor/"chassis_sdk/config/chassis.rk3588.yaml")
    candidate=simulate_command(ros,sdk/"config/chassis.rk3588.yaml")
    gate=all(row["matches"] for row in candidate["yaw_cases"].values())
    if candidate["sw1_stop_edge"] is not None:
        gate &= candidate["sw1_stop_edge"]["accepted"]
    result={"source":"https://github.com/Suiminn-TJ/chassis_sdk_release.git","branch":"main",
            "revision":revision,"baseline":baseline,"candidate":candidate,"same_count":len(items)-len(changed),
            "changed_count":len(changed),"files":items,"compatible":bool(gate),
            "scope":"Production primitives, high-gear H16 velocity conversion and generated ROS service in the simulator transport; these values are command references."}
    (args.output/"comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("revision","same_count","changed_count","compatible","baseline","candidate")},ensure_ascii=False))
    return 0 if gate else 2


if __name__=="__main__":
    raise SystemExit(main())
