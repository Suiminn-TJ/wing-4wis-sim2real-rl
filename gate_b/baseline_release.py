"""Check measured release evidence before permitting tournament collection."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"evidence/tournament/upstream-5d324254"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(matrix_dir, throughput_dir):
    sources={}
    def read(path):
        path=path.resolve()
        sources[str(path.relative_to(ROOT))]=sha(path)
        return json.loads(path.read_bytes())
    build=read(BASE/"final-build.json")
    physics=ROOT/"evidence/tournament/physics-manifest.json"
    definition=read(physics)
    p4=read(BASE/"p4/release.json")
    stop=read(BASE/"stop-real-01/stop.json")
    services=read(BASE/"h16-service-contracts.json")
    stress=read(BASE/"physical-interlock-cpp.json")["result"]
    units=read(ROOT/"evidence/tournament/physical-units-5d324254/service-loop.json")
    entry=read(BASE/"entry-real-01/result.json")
    h16=read(matrix_dir/"results.json")
    cohort=read(throughput_dir/"summary.json")
    motion=read(throughput_dir/"motion.json")
    schema=read(BASE/"p0/contracts.json")
    train=read(BASE/"p0/learning/contracts.json")
    deploy=read(BASE/"p0/deployment-final.json")
    deps=read(BASE/"p0/environment.json")
    runtime_hash=sha(physics)
    def attested(record):
        return (record["validated"] and record["manifest_sha256"]==runtime_hash
                and record["compiled_sdf_sha256"]==definition["compiled_sdf_sha256"]
                and record["runtime_sha256"]==build["binary_sha256"])
    audit=[read(d/"physics-attestation.json") for d in [matrix_dir,BASE/"stop-real-01",
            *(ROOT/r["run"] for r in p4["cases"]),*throughput_dir.glob("engine-*") ] if d.is_dir()]
    vendor=BASE/"vendor-SHA256SUMS"
    hashes=dict((name,h) for h,name in (l.split("  ",1) for l in vendor.read_text().splitlines()))
    checks={
        "vendor_and_binaries":len(hashes)==18 and all(sha(ROOT/f)==h for f,h in
                              {**hashes,**build["binary_sha256"],**build["source_sha256"]}.items())
                              and sha(vendor)==build["vendor_lock"],
        "physical_profile":sha(physics)==build["runtime_manifest"] and all(attested(r) for r in audit)
                           and attested(deploy["physics_attestation"]),
        "unit_conversion":len(units["results"])==3 and all(len(rows)==11 for rows in units["results"].values())
                          and all(all(math.isclose(a,b,abs_tol=1e-9) for a,b in
                                      zip(row["expected_reference_si"],row["accepted_ros_reference_si"],strict=True))
                                  for rows in units["results"].values() for row in rows.values()),
        "stop_and_expired_claim":stop["passed"] and services["stop"]["terminal_progress"]==3
                                 and all(services["late_claim"].values()) and all(services["maintenance"].values()),
        "steering_stall":stress["no_progress_after_clamp_s"]>=1.
                        and stress["jitter_fault_s"]==stress["stalled_s"]
                        and stress["progress_reversal_withdrawal_duplicate_feedback_passive_wheel"],
        "h16_transitions":h16["passed"] and len(h16["rates"])==3
                          and all(r["completed"] and r["validated"] for r in h16["rates"])
                          and h16["interruptions"]["stale_packet_rejected"]
                          and all(r["completed"] or "退出回正未确认" in r["reason"] for r in h16["stress"])
                          and len(h16["maintenance"])==sum(not r["completed"] for r in h16["stress"])
                          and all(r["passed"] and r["quiet_s"]>=.2-1e-8 for r in h16["maintenance"]),
        "p4":p4["passed"] and p4["cold_p4"] and p4["raw_no_return_and_expiry"]
             and p4["physics_manifest_sha256"]==runtime_hash
             and p4["protocol_sha256"]==sha(ROOT/"evidence/tournament/protocol.json"),
        "entry":entry["both_exceeded_30_mm"] and not entry["pre_sync"]
                and all(r["sim_s"]==3. and r["attested"] for r in entry["cases"]),
        "p0":schema["schema"]["actor"]==100 and schema["schema"]["frame"]==52
             and schema["math"]["gae_max_absolute_error"]<1e-9 and schema["math"]["p1_boundary_max_potential_jump"]<1e-9
             and train["exact_zero_invalid_gradient"] and train["terminal_bootstraps_zero"]
             and train["critic_perturbation_actor_max_diff"]==0 and train["onnx"]["identical_actions"]==train["onnx"]["rows"]
             and deps["pip_check"]=="No broken requirements found." and deploy["passed"],
        "three_slot_business":cohort["passed"] and cohort["max_simultaneous_gzservers"]==3
                             and cohort["min_available_gib"]>=2 and cohort["aggregate_rtf"]>0
                             and {r["domain"] for r in cohort["world_attestations"].values()}=={108,109,110}
                             and len(motion["throughput"])==3
                             and all(r["first_30mm_s"] is not None and r["points_including_initial"]==30001
                                     for r in motion["throughput"]),
    }

    passed=all(checks.values())
    sources[str(vendor.relative_to(ROOT))]=sha(vendor)
    return dict(sdk_release=definition["sdk_release"],checks=checks,physical_pass=passed,
                p0_pass=bool(checks["p0"]),formal_training_released=passed,
                sha256=sources,business_rtf=cohort["aggregate_rtf"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix",type=Path,required=True)
    parser.add_argument("--cohort",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=verify(args.matrix,args.cohort)
    with args.out.open("x") as output:
        json.dump(result,output,indent=2,allow_nan=False)
        output.write("\n")
    print(json.dumps(result["checks"]))
    raise SystemExit(0 if result["formal_training_released"] else 2)
