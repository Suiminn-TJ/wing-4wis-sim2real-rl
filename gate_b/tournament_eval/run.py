"""Persist and resume a signed Gazebo route evaluation."""
from contextlib import ExitStack
import json
import os
import tempfile
import time
import traceback
from uuid import uuid4

from gate_b.evaluation import WHEELS,append_attempt
from gate_b.real_contract import archive_contacts,reset_audit
from gate_b.route_runner import event, method_options, run as run_route
from gate_b.verify_native import verify_window
from .bundle import locate,sha,PROFILE
from .deployment import TournamentActor,abi_negatives


def dump(path,value):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False,encoding="utf8") as out:
        json.dump(value,out,indent=2,allow_nan=False)
        out.write("\n")
        out.flush();os.fsync(out.fileno())
    os.replace(out.name,path)


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s] if path.is_file() else []


def key_slug(c):
    return f"{c['method']}-{c['train_seed'] or 'static'}-minus{abs(c['route_angle'])}-{c['layout']}-{c['seed']}"


def simulate(run,c,slot,manifest):
    from gate_b.worker import make_env
    method=c["method"]
    with ExitStack() as stack:
        actor=stack.enter_context(TournamentActor(manifest,method,c["train_seed"]))
        negatives=abi_negatives(actor)
        dump(run/"deployment.json",dict(identity=actor.identity,ready=actor.ready,rejected=negatives))
        env=stack.enter_context(make_env(slot,c["route_angle"],run_root=run,training=False,
                                         limit_s=135.,**method_options(method)))
        obs,_=env.reset(seed=c["seed"],options={"layout":c["layout"]})
        dump(run/"initial.json",reset_audit(env.packet))
        with (run/"decisions.jsonl").open("x") as log:
            info = run_route(env, actor.act, obs, log, detailed=os.environ.get("WING_REPAIR_TRACE") == "1", sync=True)
        dump(run/"terminal.json",dict(elapsed_s=info["elapsed_s"],reason=info["reason"],physics=info["physics"]))


def sealed(run):
    files=list(run.glob("engine-*/terminal-*.json"))
    if len(files)>1:raise RuntimeError(f"ambiguous terminal evidence in {run}")
    return read(files[0]) if files else None


def finalize(run,c,slot,*,deadline_s=135.):
    root=run.parents[2]
    source=sealed(run)
    if not source:raise RuntimeError("missing sealed native terminal")
    if source["seed"]!=c["seed"] or source["options"]!={"layout":c["layout"]}:raise RuntimeError("invalid terminal identity")
    initial=read(run/"initial.json")
    if initial["generation"]!=source["generation"]:raise RuntimeError("native terminal belongs to another epoch")
    terminal=dict(elapsed_s=source["terminal_s"]-initial["time"],reason=source["outcome"],physics=source["metrics"])
    if (not 0.<terminal["elapsed_s"]<=deadline_s+1e-8 or
            terminal["reason"]=="timeout" and abs(terminal["elapsed_s"]-deadline_s)>1e-8):
        raise RuntimeError("sealed native terminal contradicts the hard physical deadline")
    if (run/"terminal.json").is_file() and read(run/"terminal.json")!=terminal:
        raise RuntimeError("environment and physical terminal disagree")
    dump(run/"terminal.json",terminal)
    archive_contacts(run)
    proof=verify_window(run,slot,initial,terminal)
    from .native import clearance
    proof["clearance"]=clearance(run,proof,c["route_angle"])
    dump(run/"native-window.json",proof)
    physics=read(run/source["engine"]/"physics-attestation.json")
    if not physics["validated"] or physics["manifest_sha256"]!=sha(PROFILE) or physics["domain"]!=108+slot:
        raise RuntimeError("episode did not run on attested physical model")
    rows=lines(run/"decisions.jsonl")
    requests=[r for r in rows if r["op"]=="request"]
    transitions=[r for r in rows if r["op"]=="transition"]
    if not requests or len(requests)-len(transitions) not in (0,1):
        raise RuntimeError("incomplete decision sequence")
    for i,data in enumerate(rows):
        if data["op"]!=("request" if i%2==0 else "transition"):
            raise RuntimeError("invalid decision/transition order")
    if transitions and len(requests)==len(transitions) and transitions[-1]["reason"]!=terminal["reason"]:
        raise RuntimeError("terminal transition differs from sealed outcome")
    from gate_h16.receipt import canonical_metrics, canonical_reason
    s=canonical_metrics(terminal["physics"])
    reason=canonical_reason(terminal["reason"])
    steering_csv=None
    if c["method"]=="B2":
        from gate_b.steering_trace import verify as verify_steering
        series=run/source["engine"]/"steering.csv"
        verify_steering(series,source["generation"][1],s)
        steering_csv=str(series.relative_to(root))
    per_wheel={wheel:sum(count for mask,count in proof["wheel_mask_histogram"].items() if int(mask)&(1<<i))/proof["counted_steps"]
               for i,wheel in enumerate(WHEELS)}
    m=dict(method=c["method"],train_seed=c["train_seed"],route_angle=c["route_angle"],seed=c["seed"],layout=c["layout"],
           source="gazebo",trace=str((run/"episode.json").relative_to(root)),reason=reason,
           elapsed_s=terminal["elapsed_s"],success=reason=="success",
           capped_elapsed_s=terminal["elapsed_s"] if reason=="success" else 135.,
           successful_elapsed_s=terminal["elapsed_s"] if reason=="success" else None,
           min_clearance_m=min(proof["clearance"]["post_min_m"],proof["clearance"]["edge_min_bracket_m"][0]),
           true_p5_mm=proof["clearance"]["terminal_p5"]["true_p5_mm"],
           online_min_clearance_m=s["min_clearance_m"],tracking_excess_s=s["tracking_excess_s"],
           max_reference_jump_deg=s["max_reference_jump_deg"],max_actual_jump_deg=s["max_actual_jump_deg"],
           steering_trace=steering_csv,max_raw_request_jump_deg=s["max_raw_request_jump_deg"],raw_comparable_intervals=s["raw_comparable_intervals"],
           control_intervals=s["control_intervals"],raw_pair_fraction=s["raw_comparable_intervals"]/s["control_intervals"],
           four_wheel_contact_fraction=proof["four_wheel_steps"]/proof["counted_steps"],physics_steps=proof["counted_steps"],
           **{f"contact_fraction_{wheel}":value for wheel,value in per_wheel.items()},
           native_post_clearance_m=proof["clearance"]["post_min_m"],native_edge_bracket_m=proof["clearance"]["edge_min_bracket_m"],
           mode_changes=s["mode_switches"],extra_stops=s["extra_stops"],shield_interventions=sum(r["requested"]!=r["executing"] for r in requests),
           public_guard_holds=s["public_guard_holds"],guard_reasons=s["public_guard_reasons"],caution_reasons=s["public_caution_ticks"],
           public_caution_ticks=sum(s["public_caution_ticks"].values()),
           **{f"tracking_excess_{wheel}_s":value for wheel,value in zip(WHEELS,s["tracking_excess_s_wheel"],strict=True)},
           p5_exit_result=("not_started" if not s["p5_exit_in_progress"] else
                           "protected_abort" if reason=="handover_fsm_fault" or s["handover_fsm_phase"] in ("blocked","fault_hold","control_lost") else
                           "centered_and_released" if s["handover_fsm_centered"] and not s["owner_present"] else "ended_"+reason),
           decisions=len(requests),p1_reached=any(r.get("phase")==1 for r in transitions),generation=source["generation"],
           manifest_sha256=read(run/"deployment.json")["identity"]["manifest_sha256"],
           failure_trace=None if reason=="success" else str((run/"decisions.jsonl").relative_to(root)),
           native_proof=str((run/"native-window.json").relative_to(root)))
    casefile=run/"case.json"
    started=read(casefile).get("wall_started_ns") if casefile.is_file() else None
    m.update(case_wall_start_ns=started,case_wall_end_ns=time.time_ns() if started is not None else None)
    dump(run/"episode.json",m)
    return m


def work_case(root,c,slot,bundles):
    ledger=root/"ledger.jsonl"
    bucket=root/"attempts"/key_slug(c)
    bucket.mkdir(parents=True,exist_ok=True)
    for prior in sorted(bucket.glob("attempt-*")):
        if (prior/"episode.json").exists():
            row=read(prior/"episode.json");append_attempt(ledger,row);return row
        if sealed(prior):
            # A real business outcome is irreversible even if scoring/archival was interrupted.
            meta=read(prior/"case.json");row=finalize(prior,c,meta["slot"])
            append_attempt(ledger,row);return row
        if not (prior/"infrastructure.json").exists():
            dump(prior/"infrastructure.json",dict(error="unsealed prior attempt interrupted before physical terminal"))
        recorded=any(row["trace"]==str((prior/"infrastructure.json").relative_to(root)) for row in lines(ledger))
        if not recorded:
            append_attempt(ledger,{**c,"reason":"infrastructure_error","source":"gazebo",
                                   "error":read(prior/"infrastructure.json")["error"],"trace":str((prior/"infrastructure.json").relative_to(root))})
    run=bucket/("attempt-"+uuid4().hex);run.mkdir()
    dump(run/"case.json",dict(**c,slot=slot,wall_started_ns=time.time_ns()))
    try:
        simulate(run,c,slot,locate(bundles,c["method"],c["train_seed"]))
        row=finalize(run,c,slot)
    except Exception as e:
        if sealed(run):raise
        dump(run/"infrastructure.json",dict(error=repr(e),traceback=traceback.format_exc()))
        append_attempt(ledger,dict(**c,source="gazebo",reason="infrastructure_error",error=repr(e),
                                   trace=str((run/"infrastructure.json").relative_to(root))))
        raise
    append_attempt(ledger,row)
    return row
