"""Rebuild the H16 acceptance index directly from the archived physical records."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path


def read_trace(folder):
    p=folder/"samples.jsonl"
    if p.exists():
        stream=p.open()
    else:
        stream=gzip.open(str(p)+".gz","rt")
    with stream:
        return [json.loads(line) for line in stream]


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    if not values: return {"n":0}
    v=sorted(values)
    def q(f):
        index=(len(v)-1)*f
        lo=int(index)
        return v[lo]+(v[min(lo+1,len(v)-1)]-v[lo])*(index-lo)
    return dict(n=len(v),min=v[0],p10=q(.1),median=q(.5),p90=q(.9),max=v[-1])


def old_evidence(folder):
    raw=read_trace(folder)
    center=[r for r in raw if r["phase"]=="set_steering"]
    states=[dict(t=r["t"],stage=r["stage"],phase=r["phase"])
            for i,r in enumerate(raw) if not i or r["phase"]!=raw[i-1]["phase"]]
    return dict(run=folder.name,pre_Z_stop_and_wait=False,phase_transitions=states,
                peak_drive_rpm_in_set_steering=max(abs(v) for r in center for v in r["rpm"]),
                init_angles_deg=[round(v*180/3.141592653589793,2) for v in center[0]["angles"]],
                lost_before_center_confirm=any(r["phase"]=="control_lost" for r in raw),
                plugin_sha256=load(folder/"run.json")["plugin_sha256"])


def run_index(folder):
    d=load(folder/"results.json")
    trials=[]
    for section in ("clock_matrix","stress"):
        for r in d[section]:
            record={k:r[k] for k in ("initial_deg","pacing_rate","actual_rtf","completed","fast_switch_s",
                                     "fast_next_feedback_s","moving_switch_s","exit_s","exit_peak_wheel_rpm")}
            for key in ("validated","center_operation_s","precenter_wait_s","center_peak_20ms_difference_radps",
                        "center_peak_sampled_joint_rate_radps","exit_initial_angles_rad","exit_final_angles_rad","reason"):
                if key in r:record[key]=r[key]
            record["group"]=section
            record["events"]=[e for e in r["events"] if any(k in e for k in ("command","completed","phase"))]
            trials.append(record)
    return dict(plugin_sha256=load(folder/"run.json")["plugin_sha256"],n=len(trials),
                pass_all_checks=d["passed"],ray=d["cpu_ray"],trials=trials,
                clock_spread_sim_s=d["consistency_spread_sim_s"],interruptions=d["interruptions"],
                pivot={k:v for k,v in d["pivot"].items() if k not in ("rpm","targets_rpm")})


def build(root):
    archive=Path(__file__).resolve().parents[1]
    current={n:run_index(root/n) for n in ("validated","steady")}
    all_trials=[r for d in current.values() for r in d["trials"]]
    grouped=defaultdict(list)
    for r in all_trials: grouped[str(r["initial_deg"])].append(r)
    matrix={k:dict(n=len(v),confirmed=sum(r["completed"] for r in v),
                   protective_exit=sum(not r["completed"] for r in v),
                   peak_drive_rpm_during_exit=stats([r["exit_peak_wheel_rpm"] for r in v]))
            for k,v in grouped.items()}
    success=[r for r in all_trials if r["completed"]]
    fields=("fast_switch_s","fast_next_feedback_s","moving_switch_s","exit_s","center_operation_s","precenter_wait_s")
    branch={key:stats([r[key] for r in success]) for key in fields}
    native=load(root/"physics-04/results.json")
    out=dict(schema=1,sim_time_unit="s",wheel_rate_unit="motor rpm",angular_unit="rad",
             trials_are_technical_repeats="Same wing pose and configured inputs; empirical quantiles, not independent seeds.",
             percentiles="linear interpolation at q*(n-1)",configuration={
                 "geometry":"full C919; four equal initial angles except named independent layout tests",
                 "tracking_rad":0.15,"steering_limit_radps":0.5,
                 "actual_standstill_rpm":0.5,"centering_band_deg":1.0,
                 "new_stop_and_wait_s":0.2,"post_target_confirmation_s":0.2},
             current_runs=current,final_outcome_by_initial_deg=matrix,
             full_success_branch_seconds=branch,successful_exit_initial_deg=sorted(set(r["initial_deg"] for r in success)),
             fast_and_moving_including_trials_that_later_aborted={k:stats([r[k] for r in all_trials])
                 for k in ("fast_switch_s","fast_next_feedback_s","moving_switch_s")},
             prior_profile=dict(pre_Z_stop_and_wait=False,
                 version="engineering diagnostics superseded by new per-ticket stop_and_wait",
                 first_physical_failures=[old_evidence(root/n) for n in ("physics-02","physics-03")],
                 native_rate_result=[dict(requested=r["configured_rate"],actual=r["actual_rtf"],
                                            initial_deg=r["initial_deg"],completed=r["completed"]) for r in native["clock_matrix"]],
                 old_must_not_mix_with_final=True),
             contract_tests=load(root/"contract.json"))
    layout=root/"single-fr/results.json"
    if layout.exists():
        extra=load(layout)
        for degree in sorted({r["initial_deg"] for r in extra["trials"]}):
            selected=[r for r in extra["trials"] if r["initial_deg"]==degree]
            confirmed=[r for r in selected if r["confirmed"]]
            extra.setdefault("by_angle",{})[str(degree)]=dict(n=len(selected),confirmed=len(confirmed),
                successful_exit_s=stats([r["exit_s"] for r in confirmed]),
                measured_steer_peak_radps=stats([r["peak_measured_steer_radps"] for r in selected]),
                drive_peak_rpm=stats([r["peak_drives_rpm"] for r in selected]))
        out["independent_single_FR"]=extra
    out["source_note"]="Current adapter digests; the post-run stale-sequence regression only moves sequence advancement past acceptance, exercised in contract.json. Physical binary SHA is recorded separately for each run."
    out["code_sha256"]={n:digest(archive/n) for n in (
        "src/wing_nav_chassis_sim/src/gate_profile.hpp","src/wing_nav_chassis_sim/src/chassis_sim_plugin.cpp",
        "src/wing_nav_chassis_sim/src/chassis_sim_control.hpp","gate_h16/session.py","gate_h16/transport.py")}
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    args=ap.parse_args()
    (args.root/"summary.json").write_text(json.dumps(build(args.root),indent=2,ensure_ascii=False)+"\n")
