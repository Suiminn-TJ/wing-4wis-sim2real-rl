"""Independently match each scored Gazebo window to its physical and transport receipts."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from gate_b.evaluation import WHEELS, identity
from gate_b.final_campaign import ROOT, RUNS
from gate_b.learning.focus_eval import evidence
from gate_b.tournament_eval.bundle import PROFILE, beneath, sha
from gate_b.tournament_eval.run import dump, lines, read


def close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=0., abs_tol=1e-6):
        raise ValueError(f"{actual} differs from target {expected}")


def verify_row(area, row, settings, manifest):
    trial = beneath(area,row["trace"]).parent
    hashes = evidence(area, row)
    proof = read(trial/"native-window.json")
    engine = (trial/proof["source"]).parent
    att = read(engine/"physics-attestation.json")
    mu,rpm,delay = settings
    if not (att["validated"] and att["manifest_sha256"] == sha(PROFILE)
            and att["actuator"]["model_lock_sha256"] == sha(ROOT/"evidence/milestone3/physical-models.json")
            and att["springs"] == [] and len(att["ode_readback"]) == 4):
        raise ValueError("incomplete wheel or plugin identity")
    close(att["actuator"]["ode_motor_rpm"],rpm)
    close(att["actuator"]["sdk_reference_rpm"],50.)
    close(att["step_s"],.001)
    close(att["mass_kg"],16.11)
    for name, ode in att["ode_readback"].items():
        wheel = att["wheels"][name]
        for axis in ("mu","mu2"):
            close(ode[axis],mu)
            close(wheel["friction"][axis],mu)
        for k,n in (("kp",4050),("kd",550),("min_depth",.0001)):
            close(wheel["contact"][k],n)
        close(wheel["radius_m"],.0535)
        close(ode["physical_rpm"],rpm)
        close(ode["sdk_reference_rpm"],50.)
    deployment = read(trial/"deployment.json")
    if (not all(deployment["rejected"].values()) or row["manifest_sha256"] != manifest
            or deployment["identity"]["manifest_sha256"] != manifest):
        raise ValueError("policy isolation or frozen payload differs")
    receipts = [d for d in lines(engine/"dr-transport.jsonl") if d["generation"]==row["generation"]]
    if len(receipts) != 1:
        raise ValueError("ambiguous delay receipt")
    d, = receipts
    if d["seed"]!=row["seed"] or d["outcome"]!=row["reason"]:
        raise ValueError("delay receipt is from another scenario")
    end_ns = proof["end_inclusive_ns"]
    if round(d["sim_end_s"]*1e9)!=end_ns or end_ns-d["scorer_native_last_ns"] not in (0,1_000_000):
        raise ValueError("truth scorer not on native clock")
    for field in ("command","observation"):
        q=d[field]
        if not (q["received"]>0 and q["sent"]-q["received"]==q["pending"] and
                q["configured_ms"]==delay and q["min_ns"]==q["max_ns"]==delay*1_000_000 and
                all(b-a==delay*1_000_000 for a,b in [*q["first_pairs_ns"],q["last_pair_ns"]])):
            raise ValueError(f"{field} FIFO differs from the registered physical delay")
    cap=d["actuator_deadlines"]
    for name,limit in (("rotation",3.),("translation",1.5)):
        if cap["over_limit_nonzero_frames"][name] or cap["max_nonzero_s"][name] > limit+1e-8:
            raise ValueError("executed wire velocity exceeded the primitive duration")
    with gzip.open(engine/"spawn.sdf.gz","rb") as f:
        import hashlib
        if hashlib.sha256(f.read()).hexdigest()!=att["compiled_sdf_sha256"]:
            raise ValueError("SDF content changed since spawn")
    if sha(engine/"spawn.urdf")!=att["urdf_sha256"]:
        raise ValueError("URDF content changed since spawn")
    return dict(profile=area.name,route_angle=row["route_angle"],layout=row["layout"],seed=row["seed"],
        method=row["method"],reason=row["reason"],mu=mu,physical_rpm=rpm,one_way_ms=delay,
        applied_command_packets=d["command"]["received"],received_board_packets=d["observation"]["received"],
        had_moving_command="moving" in d["delivered_commands"],had_center_command="exit" in d["delivered_commands"],
        had_moving_observation="moving" in d["delivered_observations"],
        max_rotation_s=cap["max_nonzero_s"]["rotation"],max_translation_s=cap["max_nonzero_s"]["translation"],
        late_nonzero_requests_zeroed=cap["late_nonzero_requests_zeroed"],
        cached_nonzero_wire_frames_zeroed=cap["cached_nonzero_wire_frames_zeroed"],
        physics_steps=proof["counted_steps"],missing_steps=proof["missing_steps"],
        min_clearance_m=row["min_clearance_m"],tracking_excess_s=row["tracking_excess_s"],
        four_wheel_contact_fraction=row["four_wheel_contact_fraction"],
        max_raw_request_jump_deg=row["max_raw_request_jump_deg"],max_reference_jump_deg=row["max_reference_jump_deg"],
        max_actual_jump_deg=row["max_actual_jump_deg"],
        **{f"tracking_excess_{w}_s": row[f"tracking_excess_{w}_s"] for w in WHEELS},
        engine=str(engine),sdf_sha256=att["compiled_sdf_sha256"],model_lock=att["actuator"]["model_lock_sha256"],
        attestation_sha256=sha(engine/"physics-attestation.json"),delay_receipt_sha256=sha(engine/"dr-transport.jsonl"),
        **hashes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=RUNS/"m3-dr-final")
    parser.add_argument("--output",type=Path,default=ROOT/"evidence/milestone3-final")
    args=parser.parse_args()
    plan=read(args.root/"registration.json")
    args.output.mkdir(parents=True,exist_ok=True)
    data=[]
    for group,c in plan["jobs"]:
        area=args.root/group
        matches=[r for r in lines(area/"ledger.jsonl") if identity(r)==identity(c) and r["reason"]!="infrastructure_error"]
        if len(matches)>1:
            raise ValueError("duplicate formal outcome")
        if matches:
            data.append(verify_row(area,matches[0],plan["conditions"][group][str(c["seed"])],
                                   plan["models"][c["method"]]["rebound"]))
    if data:
        with (args.output/"physical-audit.csv").open("w",newline="") as f:
            fields=list(dict.fromkeys(k for row in data for k in row))
            writer=csv.DictWriter(f,fields)
            writer.writeheader()
            writer.writerows(data)
    calibrations=[read(p) for p in sorted((args.root/"calibration").glob("*/measured.json"))]
    by_profile={}
    for name in plan["profiles"]:
        group=[v for v in data if v["profile"]==name]
        b2=[v for v in group if v["method"]=="B2"]
        by_profile[name]=dict(episodes=len(group),tracking_excess_episodes=sum(v["tracking_excess_s"]>0 for v in group),
            peak_tracking_excess_s=max((v["tracking_excess_s"] for v in group),default=None),
            tracking_excess_s_wheel={w:sum(v[f"tracking_excess_{w}_s"] for v in group) for w in WHEELS},
            four_wheel_below_95=sum(v["four_wheel_contact_fraction"]<.95 for v in group),
            minimum_four_wheel_fraction=min((v["four_wheel_contact_fraction"] for v in group),default=None),
            b2_max_jumps={k:max((v[k] for v in b2 if v[k] is not None),default=None)
                          for k in ("max_raw_request_jump_deg","max_reference_jump_deg","max_actual_jump_deg")})
    dump(args.output/"physical-summary.json",dict(registered=len(plan["jobs"]),verified=len(data),
        calibration=calibrations,profiles=by_profile,steps=sum(x["physics_steps"] for x in data),
        missing_steps=sum(x["missing_steps"] for x in data),minimum_clearance_m=min((x["min_clearance_m"] for x in data), default=None),
        any_wheel_excursion_seconds=sum(x["tracking_excess_s"] for x in data),
        command_packets=sum(x["applied_command_packets"] for x in data),observation_packets=sum(x["received_board_packets"] for x in data)))


if __name__=="__main__":
    main()
