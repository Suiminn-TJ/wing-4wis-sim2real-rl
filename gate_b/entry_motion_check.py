"""Compare 3 s B1/B2 physical motion at the registered onboard entrance."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

from .motion_guard import guarded_command, in_entry_corridor, UNKNOWN_SPEED_M_S, UNKNOWN_YAW_RAD_S
from .real_contract import archive_contacts, reset_audit
from .tournament_motion import measure
from .verify_native import engine_for, verify_window
from .worker import make_env


def vendor_state():
    root=Path(__file__).resolve().parents[1]
    comparison=root/"evidence/tournament/upstream-5d324254/comparison.json"
    manifest=json.loads(comparison.read_text())
    observed={row["vendor_path"]:hashlib.sha256((root/row["vendor_path"]).read_bytes()).hexdigest()
              for row in manifest["files"]}
    def matches(key):
        return all(observed[row["vendor_path"]]==row[key] for row in manifest["files"])
    if matches("upstream_sha256"):
        stage="synchronized"
    elif matches("frozen_sha256"):
        stage="pre_sync"
    else:
        raise RuntimeError("local vendor differs from both frozen and synchronized reference manifests")
    return dict(stage=stage,upstream_revision=manifest["revision"],file_sha256=observed,
                comparison_sha256=hashlib.sha256(comparison.read_bytes()).hexdigest())


def guard_checks():
    base=dict(reason="unknown_support",authorized=False,obstacle_cells=0,drop_cells=0,
              support_known=0,hull_known=0)
    import yaml
    from gate_h16.units import H16Units
    from vendor.h16.chassis_tools.h16 import input as h16_input
    cfg=Path(__file__).resolve().parents[1]/"vendor/chassis_sdk/config/chassis.rk3588.yaml"
    units=H16Units.from_config(yaml.safe_load(cfg.read_text()),h16_input)
    cmd=units.encode(5,forward_mps=.2,left_mps=.15,yaw_radps=.24)
    velocity=units.reference(cmd)[:3]
    tests={}
    def verify(name,data,inside,expected,act=5):
        original=dict(data)
        result,label=guarded_command(act,cmd,velocity,data,inside)
        assert label==expected and data==original
        vx,vy,wz,*_=units.reference(result)
        if label.startswith("caution"):
            assert not data["authorized"]
            assert math.hypot(vx,vy)<=UNKNOWN_SPEED_M_S+1e-12
            assert abs(wz)<=UNKNOWN_YAW_RAD_S+1e-12
        elif label!="clear":
            assert all(result[k]==0 for k in ("forward","left","turn"))
        tests[name]=dict(label=label,speed_mps=math.hypot(vx,vy),
                         yaw_rad_s=wz,map_outcome=data["authorized"])
    verify("cold_in_registered_corridor",base,True,"caution_entry")
    verify("unknown_outside_corridor",base,False,"unobserved_direction")
    verify("partial_outside_corridor",{**base,"hull_known":2},False,"caution_partial_observation")
    verify("measured_post_veto",{**base,"obstacle_cells":2},True,"obstacle")
    verify("measured_drop_veto",{**base,"drop_cells":1},True,"below_surface")
    verify("conflicting_authorization_still_vetoed",{**base,"authorized":True,"obstacle_cells":1},True,"obstacle")
    verify("obstacle_before_drop",{**base,"obstacle_cells":1,"drop_cells":1},True,"obstacle")
    fixture=Path(__file__).resolve().parents[1]/"evidence/tournament/p4/final-danger-d-a4"
    source=json.loads((fixture/"summary.json").read_text())["turn_decisions"][0]["choices"]["3"]["candidates"]
    attribution=json.loads((fixture/"post-return-check.json").read_text())["initial_blockers_by_action"]["3"]
    for candidate,witness in zip(source,attribution,strict=True):
        assert candidate["pivot"]==witness["pivot"] and witness["post_confirmed"]>0
        name=f"archived_public_obstacle_{candidate['pivot']}"
        verify(name,candidate,True,"obstacle")
        tests[name].update(original_scan=str(fixture.relative_to(Path(__file__).resolve().parents[1])),
                           confirmed_post_voxels=witness["post_confirmed"],
                           publicly_blocking_voxels=candidate["obstacle_cells"])
    from .scan_checks import regress
    tests["controlled_step_scan_evidence"]=regress()
    verify("stale_scan_veto",{**base,"reason":"stale_cloud"},True,"stale_cloud")
    for act in (3,4):
        verify(f"unknown_pivot_{act}",base,True,"unknown_support",act)
    assert in_entry_corridor((.3,.19),(0.,0.),(.6,0.))
    assert not in_entry_corridor((.3,.21),(0.,0.),(.6,0.))
    assert not in_entry_corridor((.7,.0),(0.,0.),(.6,0.))
    return tests


def public_pose(public):
    # Invert the public SE(2) vector from base to the registered P1 marker goal.
    from gate_a.policy import turn2
    from gate_scene.geometry import P1,TAG_YAW
    px,py,delta=public["p1"][:3]
    yaw=TAG_YAW-delta
    dx,dy=turn2(px,py,yaw)
    return [P1[0]-dx,P1[1]-dy,yaw]


def physical_case(root,method,action,slot):
    out=root/method
    out.mkdir()
    samples=[]
    endings=Counter()
    env=None
    started=time.monotonic()
    try:
        env=make_env(slot,-30,run_root=out,training=False,limit_s=3.)
        env.reset(seed=6011,options=dict(layout="parallel"))
        first=reset_audit(env.packet)
        pub0=env.packet["public"]
        while True:
            assert env.action_masks()[action]
            _,reward,terminated,truncated,info=env.step(action)
            assert not truncated and info["executed_action"]==action
            public=env.packet["public"]
            samples.append(dict(t=public["t"],generation=env.packet["generation"],action=action,
                                tau=info["tau_s"],p1=public["p1"][:3],pose=public_pose(public),
                                sectors=public["sectors"],rpm=public["rpm"],end=info["physics"]["option_end"],
                                caution=info["physics"]["public_caution_ticks"],guard=info["physics"]["public_guard_reasons"]))
            endings[info["physics"]["option_end"]]+=1
            if terminated:break
        terminal=info
        assert terminal["reason"]=="timeout" and abs(terminal["elapsed_s"]-3.)<1e-8
    finally:
        if env is not None:env.close()
        (out/"public-transitions.json").write_text(json.dumps(samples,indent=2,allow_nan=False)+"\n")
        archive_contacts(out)
    native=measure(out,slot,first,terminal)
    continuity=verify_window(out,slot,first,terminal)
    engine=engine_for(out,slot,first)
    t0=round(first["time"]*1e9)
    t1=t0+3_000_000_000
    positions={}
    with gzip.open(engine/"contacts.csv.gz","rt") as f:
        for row in csv.DictReader(f):
            t=int(row["sim_ns"])
            if t in (t0,t1):positions[t]=[float(row[k]) for k in ("x","y","yaw")]
    assert len(positions)==2
    attest=json.loads((engine/"physics-attestation.json").read_text())
    pstart=public_pose(pub0)
    report=dict(method=method,action=action,seed=6011,layout="parallel",slot=slot,domain=108+slot,route=-30,
                decisions=len(samples),endings=dict(endings),sim_s=terminal["elapsed_s"],reason=terminal["reason"],
                generation=first["generation"],initial_sensors=first["ready"],initial_sectors=pub0["sectors"],
                initial_public_p1=pub0["p1"][:3],end_public_p1=samples[-1]["p1"],initial_public_pose=pstart,
                final_public_pose=samples[-1]["pose"],public_end_displacement_m=math.dist(pstart[:2],samples[-1]["pose"][:2]),
                public_path_m=sum(math.dist(a[:2],b[:2]) for a,b in zip([pstart]+[s["pose"] for s in samples[:-1]],
                                                                        [s["pose"] for s in samples])),
                native_start_pose=positions[t0],native_final_pose=positions[t1],native_motion=native,
                native_continuity=continuity,caution_ticks=terminal["physics"]["public_caution_ticks"],
                guard_reasons=terminal["physics"]["public_guard_reasons"],physical_metrics=terminal["physics"],
                spawn_sdf_sha256=attest["compiled_sdf_sha256"],attested=attest["validated"],
                exceeded_30_mm=native["first_30mm_s"] is not None,
                wall_including_startup_shutdown_s=time.monotonic()-started)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--only-checks",action="store_true",help="record public hazard replay without another Gazebo run")
    parser.add_argument("--slot",type=int,choices=(0,1,2),default=1)
    args=parser.parse_args()
    root=args.out.resolve()
    vendor=vendor_state()
    if args.only_checks:
        data=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),vendor=vendor,checks=guard_checks())
        with root.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
        return 0
    root.mkdir(parents=True,exist_ok=False)
    checks=guard_checks()
    (root/"unit-checks.json").write_text(json.dumps(checks,indent=2,allow_nan=False)+"\n")
    cases=[]
    for method,action in (("B1",0),("B2",5)):
        result=physical_case(root,method,action,args.slot)
        cases.append(result)
        print(method,result["native_motion"]["end_displacement_m"],result["caution_ticks"],flush=True)
    src=Path(__file__).resolve().parent
    hashes={n:hashlib.sha256((src/n).read_bytes()).hexdigest() for n in
            ("entry_motion_check.py","motion_guard.py","plant.py","scan.py")}
    summary=dict(source_sha256=hashes,seed=6011,comparison="two independent fresh worlds, same real hard 3 s at original entrance",
                 clock="native simulation seconds, 20 ms H16 feedback, 1 ms independent scoring",
                 public_caps=dict(translation_mps=UNKNOWN_SPEED_M_S,yaw_radps=UNKNOWN_YAW_RAD_S),
                 unknown_map_is_authorized=False,pre_sync=vendor["stage"]=="pre_sync",vendor=vendor,
                 control="Registered corridor allows bounded ordinary-mode exploration; positive obstacle and drop evidence veto.",
                 previous_control="evidence/tournament/entry-hold-probe/result.json",
                 both_exceeded_30_mm=all(r["exceeded_30_mm"] for r in cases),cases=cases)
    (root/"result.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return 0 if summary["both_exceeded_30_mm"] else 2


if __name__=="__main__":
    raise SystemExit(main())
