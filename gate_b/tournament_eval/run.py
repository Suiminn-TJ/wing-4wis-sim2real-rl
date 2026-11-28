"""Run a resumable split of the signed tournament with at most three real Gazebo workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
import fcntl
import json
import os
from pathlib import Path
from queue import Empty,Queue
import tempfile
import time
import traceback
from uuid import uuid4

from gate_b.evaluation import METHODS,ROOT,STATIC,WHEELS,append_attempt,evaluate,identity
from gate_b.real_contract import archive_contacts,reset_audit
from gate_b.verify_native import verify_window
from .bundle import locate,verify,sha,PROTOCOL,PROFILE,SELECTION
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


def conditions(split,protocol):
    training=protocol["training"]
    if split=="heldout":
        angles=training["routes"];cases=training["held_out"]
    elif split=="selection":
        select=read(SELECTION)
        angles=[select["route"]];cases=select["cases"]
        if ([c["seed"] for c in cases]!=training["selection_seeds"] or set(training["selection_seeds"])&
                {c["seed"] for c in training["held_out"]}):raise ValueError("invalid selection partition")
    else:raise ValueError("invalid evaluation split")
    return [dict(method=m,train_seed=train,route_angle=a,layout=case["layout"],seed=case["seed"])
            for m in METHODS for train in ([None] if m in STATIC else training["seeds"]) for a in angles for case in cases]


def key_slug(c):
    return f"{c['method']}-{c['train_seed'] or 'static'}-minus{abs(c['route_angle'])}-{c['layout']}-{c['seed']}"


def event(file,obj):
    file.write(json.dumps(obj,separators=(",",":"),allow_nan=False)+"\n")
    file.flush()


def simulate(run,c,slot,manifest):
    from gate_b.actions import action_mask
    from gate_b.worker import make_env
    method=c["method"]
    with ExitStack() as stack:
        actor=stack.enter_context(TournamentActor(manifest,method,c["train_seed"]))
        negatives=abi_negatives(actor)
        dump(run/"deployment.json",dict(identity=actor.identity,ready=actor.ready,rejected=negatives))
        env=make_env(slot,c["route_angle"],run_root=run,training=False,use_mask=method!="M2-no-mask",
                     observe_steering=method!="M2-no-steer",steering_trace=method=="B2",limit_s=135.)
        stack.callback(env.close)
        obs,_=env.reset(seed=c["seed"],options={"layout":c["layout"]})
        dump(run/"initial.json",reset_audit(env.packet))
        with (run/"decisions.jsonl").open("x") as log:
            while True:
                if obs["critic"].any():raise RuntimeError("deployment received nonzero privileged features")
                masks=env.action_masks()
                requested=actor.act(obs["actor"],masks)
                legal=action_mask(env.packet["public"],env.packet["pivot_options"])
                executing=requested if legal[requested] else (6 if legal[6] else 5)
                details = {}
                if os.environ.get("WING_REPAIR_TRACE") == "1":
                    details["pivot_options"] = env.packet["pivot_options"]
                    details["angles_before"] = env.packet["public"]["angles"]
                event(log,dict(op="request",sim_t=env.packet["public"]["t"],public=obs["actor"].tolist(),
                               masks=masks.tolist(),requested=requested,executing=executing,**details))
                os.fsync(log.fileno())
                obs,reward,done,trunc,info=env.step(requested)
                if trunc or info["executed_action"]!=executing:raise RuntimeError("physical shield or terminal mismatch")
                details = {}
                if os.environ.get("WING_REPAIR_TRACE") == "1":
                    details = dict(pivot_after=env.packet["public"]["pivot"],
                                   angles_after=env.packet["public"]["angles"],
                                   active_s=info["physics"]["option_active_s"],
                                   option_end=info["physics"]["option_end"])
                event(log,dict(op="transition",sim_t=env.packet["public"]["t"],requested=requested,
                               executing=executing,reward=reward,tau=info["tau_s"],reason=info["reason"],
                               phase=env.packet["public"]["phase"],waypoint=env.packet["public"]["lookahead"][:2],**details))
                if done:
                    dump(run/"terminal.json",dict(elapsed_s=info["elapsed_s"],reason=info["reason"],physics=info["physics"]))
                    return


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
    s=terminal["physics"]
    steering_csv=None
    if c["method"]=="B2":
        from gate_b.steering_trace import verify as verify_steering
        series=run/source["engine"]/"steering.csv"
        verify_steering(series,source["generation"][1],s)
        steering_csv=str(series.relative_to(root))
    per_wheel={wheel:sum(count for mask,count in proof["wheel_mask_histogram"].items() if int(mask)&(1<<i))/proof["counted_steps"]
               for i,wheel in enumerate(WHEELS)}
    m=dict(method=c["method"],train_seed=c["train_seed"],route_angle=c["route_angle"],seed=c["seed"],layout=c["layout"],
           source="gazebo",trace=str((run/"episode.json").relative_to(root)),reason=terminal["reason"],
           elapsed_s=terminal["elapsed_s"],success=terminal["reason"]=="success",
           capped_elapsed_s=terminal["elapsed_s"] if terminal["reason"]=="success" else 135.,
           successful_elapsed_s=terminal["elapsed_s"] if terminal["reason"]=="success" else None,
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
                           "protected_abort" if terminal["reason"]=="h16_fault" or s["h16_phase"] in ("blocked","fault_hold","control_lost") else
                           "centered_and_released" if s["h16_centered"] and not s["owner_present"] else "ended_"+terminal["reason"]),
           decisions=len(requests),p1_reached=any(r.get("phase")==1 for r in transitions),generation=source["generation"],
           manifest_sha256=read(run/"deployment.json")["identity"]["manifest_sha256"],
           failure_trace=None if terminal["reason"]=="success" else str((run/"decisions.jsonl").relative_to(root)),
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


def export(root,rows,protocol,split,all_cases):
    measured=[r for r in rows if r["reason"]!="infrastructure_error"]
    dump(root/"per-scenario.json",measured)
    if measured:
        names=list(measured[0]);out=root/"per-scenario.csv";stage=out.with_suffix(".tmp")
        with stage.open("w",newline="") as f:
            w=csv.DictWriter(f,names);w.writeheader()
            for row in measured:
                w.writerow({k:json.dumps(v,allow_nan=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})
        os.replace(stage,out)
    if split=="heldout":
        result=evaluate(rows,protocol,artifact_root=root)
    else:
        groups={}
        for name,train in {(c["method"],c["train_seed"]) for c in all_cases}:
            used=[r for r in measured if r["method"]==name and r["train_seed"]==train]
            if used:
                groups[f"{name}/{train or 'static'}"]=dict(episodes=len(used),success=sum(r["reason"]=="success" for r in used),
                    safety_failures=sum(r["reason"] in ("off_wing","collision") for r in used),
                    mean_failure_capped_s=sum(r["elapsed_s"] if r["reason"]=="success" else 135 for r in used)/len(used))
        result=dict(split=split,conditions=len(all_cases),physical=len(measured),groups=groups)
    dump(root/"statistics.json",result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path);p.add_argument("--bundles",required=True,type=Path)
    p.add_argument("--split",required=True,choices=("selection","heldout"))
    p.add_argument("--slots",nargs="+",type=int,choices=range(3),default=[0,1,2])
    p.add_argument("--method",nargs="+",choices=METHODS);p.add_argument("--train-seed",type=int)
    p.add_argument("--max-cases",type=int);p.add_argument("--summarize-only",action="store_true")
    p.add_argument("--plan-only",action="store_true",help="print case counts without opening a simulator or touching a result root")
    args=p.parse_args()
    if len(set(args.slots))!=len(args.slots) or args.max_cases is not None and args.max_cases<1:raise ValueError("invalid batch")
    cfg=read(PROTOCOL)
    all_cases=conditions(args.split,cfg)
    targets=[c for c in all_cases if (not args.method or c["method"] in args.method) and
             (args.train_seed is None or c["train_seed"]==args.train_seed)]
    if not targets:raise ValueError("empty requested conditions")
    if args.plan_only:
        print(json.dumps(dict(split=args.split,selected=len(targets),all_cases=len(all_cases))));return
    root=args.root.resolve()
    if not (root.is_relative_to(ROOT) or root.is_relative_to(Path.home()/"wing_tournament_runs")):
        raise ValueError("use an isolated WSL project or run area")
    root.mkdir(parents=True,exist_ok=True)
    # All invocations, even across different result roots, share this triple of physical domains.
    with (Path(tempfile.gettempdir())/"wing-real-tournament-evaluation.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        roles=root/"partition.json"
        old=read(roles) if roles.is_file() else {}
        catalog=old.get("bundles",{}).copy()
        if args.split=="heldout":
            from gate_b.tournament_selection import verify_freeze
            verify_freeze(args.bundles.resolve().parent)
        entries=all_cases if args.split=="heldout" else targets
        for method,seed in sorted({(c["method"],c["train_seed"]) for c in entries},key=str):
            path=locate(args.bundles,method,seed)
            verify(path,method,seed)
            key=f"{method}/{seed or 'static'}";h=sha(path)
            if key in catalog and catalog[key]!=h:raise ValueError("bundle changed during the same evaluation")
            catalog[key]=h
        shared=("gate_b/env.py","gate_b/actions.py","gate_b/observations.py","gate_b/onboard_pose.py","gate_b/plant.py","gate_b/scan.py",
                "gate_b/motion_guard.py","gate_b/native_score.py","gate_b/steering_trace.py","gate_b/safety.py","gate_b/worker.py","gate_h16/units.py",
                "gate_b/tournament_eval/server.py","gate_b/tournament_eval/deployment.py","gate_b/tournament_eval/jail.sh",
                "gate_b/planning/fsm.py","gate_b/planning/model.py","gate_b/planning/policy.py","gate_b/native.py")
        role=dict(split=args.split,execution_sha256={name:sha(ROOT/name) for name in shared},protocol_sha256=sha(PROTOCOL),profile_sha256=sha(PROFILE),
                  selection_sha256=sha(SELECTION),bundles=catalog)
        if old and any(old.get(k)!=v for k,v in role.items() if k!="bundles"):
            raise ValueError("result root belongs to a different experiment")
        dump(roles,role)
        ledger=root/"ledger.jsonl";rows=lines(ledger)
        keys={identity(c) for c in all_cases}
        if any(identity(r) not in keys for r in rows):raise ValueError("ledger contains wrong split or condition")
        have={identity(r) for r in rows if r["reason"]!="infrastructure_error"}
        todo=[c for c in targets if identity(c) not in have]
        if args.max_cases:todo=todo[:args.max_cases]
        if not args.summarize_only:
            jobs=Queue()
            for c in todo:jobs.put(c)
            from threading import Event
            cancel=Event()
            def slot_loop(slot):
                while not cancel.is_set():
                    try:c=jobs.get_nowait()
                    except Empty:return
                    try:r=work_case(root,c,slot,args.bundles)
                    except BaseException:
                        cancel.set()
                        raise
                    print(slot,key_slug(c),r["reason"],r["elapsed_s"],flush=True)
            try:
                with ThreadPoolExecutor(max_workers=len(args.slots)) as pool:
                    results=[pool.submit(slot_loop,s) for s in args.slots]
                    for job in results:job.result()
            finally:
                export(root,lines(ledger),cfg,args.split,all_cases)
        else:export(root,rows,cfg,args.split,all_cases)


if __name__=="__main__":
    main()
