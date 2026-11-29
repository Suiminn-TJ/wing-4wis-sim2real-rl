"""Sign calibration evidence and runtime only after numerical and information gates pass."""
import json
import subprocess
from pathlib import Path

from .collect import digest,write_json
from .protocol import OUT,ROOT

def read(name):
    return json.loads((OUT/(name+".json")).read_text())

def main():
    protocol=read("source-protocol")
    physics=read("mujoco-physics")
    seq=read("mujoco-sequence")
    gz=read("gazebo-sequence")
    h16=read("mujoco-h16")
    p1=read("mujoco-p1")
    gz_p1=read("gazebo-p1-extreme")
    info=read("information-gate")
    iso=read("mujoco-isolation")
    checks={}
    tol=protocol["calibration"]
    static=physics["static"]
    checks["static_sag_each_wheel"]=len(static["sag_mm"])==4 and all(3<=mm<=6 for mm in static["sag_mm"])
    checks["settled_body_peak_to_peak_mm"]=static["p99_p1_mm"]<=1.
    routes=physics["routes"]
    checks["main_support_scenarios"]=set((r["angle"],r["seed"]) for r in routes)>={(-30,101),(-30,102)}
    checks["full_route_native_support"]=all(r["finished"] and r["native_steps"]>0 and
        r["full_steps"]/r["native_steps"]>=tol["support_min_each"] and r["missing_steps"]==0 and
        not r["body_contact"] and not r["post_contact"] for r in routes)
    checks["same_actions"]=seq["complete"] and seq["actions"]==gz["actions"] and len(seq["events"])==len(gz["events"])
    checks["native_support_ingress"]=seq["four_wheel_contact_fraction"]>=tol["support_min_each"]
    checks["trajectory_rms"]=seq["common_time"]["aligned_xy_rms_m"]<=tol["max_common_trace_horizontal_rms_m"]
    checks["trajectory_endpoint"]=seq["common_time"]["aligned_endpoint_m"]<=tol["max_common_trace_endpoint_m"]
    checks["macro_time"]=max(abs(a["tau_s"]-b["tau_s"]) for a,b in zip(seq["events"],gz["events"],strict=True))<=tol["max_option_time_delta_s"]
    model_id=seq["runtime_manifest"]["model_id"]
    checks["same_calibrated_runtime"]=all(r["model_id"]==model_id for r in routes) and all(
        v["runtime_manifest"]["model_id"]==model_id for v in (h16,p1,iso))
    checks["trace_evidence"]=all(digest(ROOT/r["source"])==r["source_sha256"] for r in routes)
    checks["h16_three_events"]=h16["validated"] and len(h16["abs_sim2sim_delta_s"])==3 and max(h16["abs_sim2sim_delta_s"].values())<=tol["max_event_delta_s"]
    checks["p1_extreme"]=bool(p1["p1_true"] and p1["public_phase"]==1 and gz_p1["p1_reached"])
    checks["link_delays"]=all(s[link]["min_ns"]==s[link]["max_ns"]==80000000
        for s in (p1,gz_p1) for link in ("command_delay","observation_delay"))
    checks["public_abi_and_onnx"]=info["same_actions"]==32 and info["privileged_replacement_actor_equal"] and iso["independent"]
    checks["original_git"]=subprocess.check_output(["git","rev-parse","HEAD"],cwd=Path.home()/"wing_tournament",text=True).strip()==protocol["archive"]
    from bench.scene.prepare import WING
    checks["original_mesh"]=digest(WING)==physics["stl_sha256"]==digest(Path.home()/"wing_tournament"/WING.relative_to(ROOT))
    checks["vendor_identical"]=subprocess.run(["git","diff","--quiet",protocol["archive"],"--","vendor"],cwd=ROOT).returncode==0
    # Friction bench uses the measured tangential/normal force at sliding, in the same units as ODE.
    measured=physics["domains"]
    checks["domain_endpoints"]=({.30,1.}<=set(d["mu"] for d in measured)
        and {25.,50.}<=set(d["steer_rpm"] for d in measured))
    checks["domain_measurements"]=all(d["four_tire_ground_fraction"]>=.95 and abs(d["measured_traction_mu"]-d["mu"])<.06 and
        max(abs(v-d["steer_rpm"]) for v in d["measured_steer_rpm"])<2.
        for d in measured)
    benches={n:read(f"mujoco-bench-{n}") for n in (1,3,6)}
    checks["resource_reserve"]=all(b["min_memavailable_kib"]>=protocol["reserve_kib"] and
        len(b["episodes"])==6 and b["aggregate_rtf"]>0 for b in benches.values())
    paths={ROOT/"wing_mj"/name for name in ("physics.py","physics_step.c","terrain.py","env.py",
        "physics_calibrate.py","env_manifest.py","sensors.py","h16_bridge.py","h16_messages.py","h16_stream.cpp","p1.py","protocol.py",
        "collect.py","train.py","information_gate.py","env_check.py","release.py","benchmark.py","export_rollout.py")}
    paths.add(WING)
    paths.update(ROOT/"wing_mj"/n for n in ("gazebo_speed.py","gazebo_archive.py","env_trace.py"))
    for route in routes:
        paths.add(ROOT/route["source"])
    paths.update(OUT.glob("*.npz"))

    paths.update(p for p in (ROOT/"vendor").rglob("*") if p.is_file())
    # Fix complete runtime used for source training, public decisions and private score.
    for group in ("gate_b","gate_h16","gate_scene","gate_a"):
        paths.update((ROOT/group).rglob("*.py"))
    paths.update([ROOT/"build/gate-b/libgate_allocator.so",OUT/"requirements.lock",*OUT.glob("*.json"),OUT/"common-control-trajectory.csv.gz"])
    paths.discard(OUT/"source-release.json")
    hashes={str(p.relative_to(ROOT)):digest(p) for p in sorted(paths) if p.is_file()}
    result=dict(passed=all(checks.values()),checks=checks,hashes=hashes)
    if not result["passed"]:
        raise RuntimeError(f"physical gate is closed: {[k for k,v in checks.items() if not v]}")
    write_json(OUT/"source-release.json",result)
    print("Source training released",len(hashes),"hashed inputs")

if __name__=="__main__":
    main()
