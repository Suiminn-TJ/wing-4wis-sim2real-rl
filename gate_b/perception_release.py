"""Verify the preregistered real P4 smoke before enabling tournament training."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def inspect_case(directory, manifest):
    s=read(directory/"summary.json")
    registration=s["design"]
    arrival=s["arrival"]
    attestation=read(directory/"physics-attestation.json")
    detections=read(directory/"post-return-check.json")
    decisions=s.get("turn_decisions",[])
    first=decisions[0] if decisions else {}
    action=first.get("requested")
    options=first.get("choices",{})
    choice=options.get(str(action),{})
    actual=arrival["scorer_pose"]
    target=registration["target"]
    xy_error=math.dist(actual[:2],target[:2])
    angle_error=abs(math.remainder(actual[5]-target[2],math.tau))
    desired=math.remainder(registration["outgoing_rad"]-arrival["public_pose"][2],math.tau)
    signed_moves=[e.get("yaw_change_rad",0.)*math.copysign(1.,desired) for e in decisions if e.get("active_s",0.)>0.]
    with gzip.open(directory/"score-20ms.jsonl.gz","rt") as trace:
        yaw_by_time={round(frame["t"]*1000):frame["pose"][5] for frame in map(json.loads,trace)}
    real_moves=[]
    for event in decisions:
        if event.get("active_s",0.)>0 and "end" in event:
            begin,end=[yaw_by_time[round(event[k]*1000)] for k in ("begin","end")]
            real_moves.append(math.remainder(end-begin,math.tau)*math.copysign(1.,desired))
    sectors=first.get("public_sectors_m",[])
    geometry=s.get("scorer_candidate_geometry",{}).get("first_3_active_seconds",{}).get("actions",{})
    matched=[r for r in geometry.get(str(action),[]) if list(r["pivot"])==choice.get("pivot")]
    checks={
        "completed_record":s.get("status")=="finished",
        "source_matches":all(registration["source_sha256"].get(f)==digest(ROOT/"gate_b"/f)
                             for f in ("actions.py","scan.py","onboard_pose.py")),
        "same_physics":attestation.get("validated") is True and attestation.get("manifest_sha256")==digest(manifest),
        "p4_pose":xy_error<=.030 and angle_error<=math.radians(3),
        "simulated_ingress":arrival["aligned"]>1 and arrival["generation"]==s["initial"]["ready"]["generation"],
        "real_column_detected":detections["post_confirmed_cells"]>0,
        "public_finite_sectors":len(sectors)==8 and all(math.isfinite(x) for x in sectors) and max(sectors)>0,
        "publicly_authorized":bool(first.get("authorized") and choice.get("authorized")),
        "scorer_safe_at_arrival":any(min(r["min_edge_m"],r["min_post_m"])>0 for r in matched),
        "executed_visible_rotation":bool(signed_moves and max(signed_moves)>math.radians(3.) and real_moves and max(real_moves)>math.radians(3.)),
        "contact_free":not s["physical_contact"] and min(s["native_clearance"]["post_min_m"],s["native_clearance"]["edge_min_bracket_m"][0])>0,
    }
    if registration["fixture"]=="danger":
        checks["correct_side"]=action==4 and not options.get("3",{}).get("authorized",True)
        checks["dangerous_alternatives"]=len(geometry.get("3",[]))==2 and all(
            min(r["min_post_m"],r["min_edge_m"])<0 for r in geometry["3"])
    else:
        checks["outgoing_not_incoming"]=abs(math.degrees(desired)+109.9316)<=3.
    return {"run":str(directory.relative_to(ROOT)),"fixture":registration["fixture"],"layout":registration["layout"],
            "ingress":registration.get("ingress"),"action":action,"checks":checks,"passed":all(checks.values()),
            "yaw_change_deg":[math.degrees(e.get("yaw_change_rad",0.)) for e in decisions],
            "scored_signed_yaw_deg":[math.degrees(v) for v in real_moves],
            "active_s":[e.get("active_s",0.) for e in decisions],"turn_status":s.get("turn_status"),
            "p4_column_cells":detections["post_confirmed_cells"],"xy_error_m":xy_error,
            "summary_sha256":digest(directory/"summary.json"),
            "positive_return_audit_sha256":digest(directory/"post-return-check.json")}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--negative",required=True,type=Path)
    p.add_argument("--cold",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    manifest=ROOT/"evidence/tournament/physics-manifest.json"
    rows=[inspect_case(r.resolve(),manifest) for r in args.runs]
    negative=read(args.negative)
    cold=read(args.cold)
    tests=negative["synthetic_checks"]
    negative_ok=all(tests.get(k) is True for k in ("stale_rejected","empty_cloud_no_refresh","missing_wheel_rejected","missing_hull_rejected"))
    scan_hash=digest(ROOT/"gate_b/scan.py")
    negative_ok &= negative["source_sha256"]["scan.py"]==scan_hash
    cold_ok=(cold.get("scan_sha256")==scan_hash and cold["actor_dim"]==100 and not cold["mask"][3] and not cold["mask"][4]
             and abs(cold["heading_request_deg"]+109.9316)<=3. and not any(cold["eval_critic"]))
    layouts={r["layout"] for r in rows if r["fixture"]=="nominal" and r["passed"]}
    gate=layouts=={"parallel","diagonal"} and any(r["fixture"]=="danger" and r["passed"] for r in rows)
    gate=bool(gate and negative_ok and cold_ok)
    record={"passed":gate,"source_sha256":{f:digest(ROOT/"gate_b"/f) for f in ("scan.py","actions.py","onboard_pose.py","env.py","plant.py","p4_smoke.py","p4_scoring.py")},
            "physics_manifest_sha256":digest(manifest),"protocol_sha256":digest(ROOT/"evidence/tournament/protocol.json"),
            "negative_evidence_sha256":digest(args.negative),"cold_evidence_sha256":digest(args.cold),
            "raw_no_return_and_expiry":bool(negative_ok),"cold_p4":bool(cold_ok),"cases":rows,
            "rotation_evidence":"Signed onboard yaw change above the 3-degree event tolerance while the requested H16 mode actually executed. Full completion and protective stops recorded separately."}
    args.out.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print("P4 perception release",gate)
    return 0 if gate else 2

if __name__=="__main__":
    raise SystemExit(main())
