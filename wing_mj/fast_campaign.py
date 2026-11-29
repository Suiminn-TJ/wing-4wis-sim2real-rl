"""Run the compressed zero-shot roster after its final source-only release."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import threading
import time
import traceback
from uuid import uuid4

from gate_b.evaluation import append_attempt
from gate_b.real_contract import reset_audit
from gate_b.tournament_eval.bundle import sha, locate, verify
from gate_b.tournament_eval.deployment import TournamentActor, abi_negatives
from gate_b.tournament_eval.run import dump, event, finalize, key_slug, sealed
from .fast_gazebo import make_env, swap
from .protocol import OUT, RUN

PROTOCOL=OUT/"fast-protocol.json"
RELEASE=OUT/"fast-target-release.json"
BUNDLES=OUT/"fast-bundles"
STATIC=OUT.parent/"milestone3-final/bundles"
RESOURCE=OUT/"fast"/"gazebo-resource-qualification.json"


def read(path):
    return json.loads(path.read_bytes())


def cases(protocol):
    for scene in protocol["scenarios"]:
        for condition in protocol["fields"]:
            for method in protocol["methods"]:
                for fit in protocol["method_fits"][method]:
                    yield method,fit,scene["seed"],condition


def rows(path):
    if not path.exists():
        return []
    with path.open() as f:
        fcntl.flock(f,fcntl.LOCK_SH)
        return list(map(json.loads,f))


def simulate(run,case,slot,manifest,root):
    method=case["method"]
    with ExitStack() as stack:
        actor=stack.enter_context(TournamentActor(manifest,method,case["train_seed"]))
        dump(run/"deployment.json",dict(identity=actor.identity,ready=actor.ready,rejected=abi_negatives(actor)))
        env=make_env(slot,case["route_angle"],run_root=run,training=False,
                     observe_steering=method!="M2-no-steer",fixed_action=5 if method=="B2" else None,
                     steering_trace=method=="B2",limit_s=135.)
        stack.callback(env.close)
        obs,_=env.reset(seed=case["seed"],options={"layout":case["layout"]})
        dump(run/"initial.json",reset_audit(env.packet))
        with (run/"decisions.jsonl").open("x") as log:
            while True:
                if (root/"resource-stop").exists():raise RuntimeError("runtime resource gate")
                if obs["critic"].any():raise RuntimeError("deployment received privileged critic")
                public=obs["actor"];masks=env.action_masks()
                if method=="M2-no-steer" and (public[:8].any() or any(public[i:i+4].any() for i in (52,68,84))):
                    raise RuntimeError("steering leaked to reduced deployment")
                a=actor.act(public,masks)
                if not masks[a]:raise RuntimeError("actor requested a shielded action")
                event(log,dict(op="request",sim_t=env.packet["public"]["t"],public=public.tolist(),masks=masks.tolist(),requested=a,executing=a))
                obs,rew,done,trunc,info=env.step(a)
                if trunc or info["executed_action"]!=a:raise RuntimeError("hard time or mask contract mismatch")
                event(log,dict(op="transition",sim_t=env.packet["public"]["t"],requested=a,executing=a,reward=rew,
                               tau=info["tau_s"],reason=info["reason"],phase=env.packet["public"]["phase"],
                               waypoint=env.packet["public"]["lookahead"][:2],active_s=info["physics"]["option_active_s"],
                               option_end=info["physics"]["option_end"]))
                if done:
                    dump(run/"terminal.json",dict(elapsed_s=info["elapsed_s"],reason=info["reason"],physics=info["physics"]))
                    return


def execute(key,root,slot):
    method,fit,seed,field=key
    p=read(PROTOCOL);release=read(RELEASE)
    if key not in set(cases(p)) or sha(PROTOCOL)!=release["target_protocol_sha256"]:
        raise ValueError("unregistered target scene or signature")
    scene,=[s for s in p["scenarios"] if s["seed"]==seed]
    mu,rpm,delay=scene["fields"][field]
    manifest=locate(STATIC if fit is None else BUNDLES,method,fit)
    spec=release["artifacts"][method]
    expected=spec["archive_sha256"] if fit is None else spec[str(fit)]["manifest_sha256"]
    if sha(manifest)!=expected:raise ValueError("deployed release digest changed")
    verify(manifest,method,fit)
    sample=next(s for s in p["scenarios"] if s["angle"]==-30 and s["layout"]=="parallel")
    annotated=seed==sample["seed"] and field in ("nominal","friction") and method in ("B2","B4","M1","M2")
    os.environ.update(WING_M3_MU=str(mu),WING_M3_STEER_RPM=str(rpm),WING_GATE_DELAY_MS=str(delay),
                      WING_SIM2SIM_TRACE="1" if annotated else "0",PYTHONDONTWRITEBYTECODE="1",
                      OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    case=dict(method=method,train_seed=fit,route_angle=scene["angle"],layout=scene["layout"],seed=seed)
    area=root/field/method; ledger=area/"ledger.jsonl"; bucket=area/"attempts"/key_slug(case)
    bucket.mkdir(parents=True,exist_ok=True)
    prior=[r for r in rows(ledger) if all(r.get(k)==v for k,v in case.items())]
    recorded={r["trace"] for r in prior}
    for trial in sorted(bucket.glob("attempt-*")):
        if (trial/"episode.json").exists() or sealed(trial):
            item=(read(trial/"episode.json") if (trial/"episode.json").exists() else finalize(trial,case,read(trial/"case.json")["slot"]))
            break
        err=trial/"infrastructure.json"
        if not err.exists():dump(err,dict(error="unsealed interrupted attempt"))
        name=str(err.relative_to(area))
        if name not in recorded:
            append_attempt(ledger,dict(**case,source="gazebo",reason="infrastructure_error",error=read(err)["error"],trace=name))
    else:
        trial=bucket/("attempt-"+uuid4().hex);trial.mkdir()
        dump(trial/"case.json",dict(**case,slot=slot,wall_started_ns=time.time_ns()))
        try:
            simulate(trial,case,slot,manifest,root)
            item=finalize(trial,case,slot)
        except Exception as e:
            if not sealed(trial):
                err=trial/"infrastructure.json"
                dump(err,dict(error=repr(e),traceback=traceback.format_exc()))
                append_attempt(ledger,dict(**case,source="gazebo",reason="infrastructure_error",error=repr(e),trace=str(err.relative_to(area))))
            raise
    if item["trace"] not in recorded:
        append_attempt(ledger,item)
    if item["manifest_sha256"]!=expected:
        raise RuntimeError("sealed trial used a different source model")
    proofs=[a for a in trial.glob("engine-*/physics-attestation.json") if read(a)["validated"]]
    if len(proofs)!=1:raise RuntimeError("incomplete physical attestation")
    attest=read(proofs[0]);wheels=attest["ode_readback"]
    if not all(abs(w["mu"]-mu)<1e-9 and abs(w["physical_rpm"]-rpm)<1e-9 for w in wheels.values()):
        raise RuntimeError("running wheel physics differs from target dose")
    transport=proofs[0].parent/"dr-transport.jsonl"
    latest=rows(transport)[-1]
    if not all(latest[k]["min_ns"]==latest[k]["max_ns"]==delay*1000000 for k in ("command","observation")):
        raise RuntimeError("deployed delay differs from the target dose")
    tape=proofs[0].parent/"controls.jsonl.gz"
    if annotated and not tape.exists():raise RuntimeError("representative lacks its control tape")
    row=dict(item,condition=field,scenario_seed=seed,deployed_fit=fit,mu=mu,steer_rpm=rpm,delay_ms=delay,
             protocol_sha256=sha(PROTOCOL),release_sha256=expected,
             trace=str((trial/"episode.json").relative_to(root)),decisions_log=str((trial/"decisions.jsonl").relative_to(root)),
             controls=str(tape.relative_to(root)) if annotated else None)
    for name in ("native_proof","steering_trace","failure_trace"):
        if item.get(name):
            path=area/item[name]
            if not path.is_file():raise RuntimeError(f"sealed native record was lost: {path}")
            row[name]=str(path.relative_to(root))
    out=trial/"sim2sim.json"
    if out.exists() and read(out)!=row:raise RuntimeError("published summary changed")
    dump(out,row)
    return method,fit,seed,field,row["reason"],row["elapsed_s"]


def run(root,workers):
    p=read(PROTOCOL);rel=read(RELEASE);gate=read(RESOURCE)
    if not gate["passed"] or workers>gate["slots"] or workers not in (4,5):
        raise ValueError("requested slots exceed measured resource qualification")
    if (sha(PROTOCOL)!=rel["target_protocol_sha256"] or sha(OUT/"source-release.json")!=rel["source_release_sha256"]):
        raise ValueError("release does not sign this protocol and source")
    all_keys=list(cases(p))
    if len(all_keys)!=len(set(all_keys)) or len(all_keys)!=176:raise ValueError("wrong target roster")
    root.mkdir(parents=True,exist_ok=True)
    with (root/"scheduler.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=swap()
        if start[0]<p["minimum_available_kib"] or start[1]:raise RuntimeError("insufficient launch reserve or swap occupied")
        stopfile=root/"resource-stop"
        if stopfile.exists():stopfile.unlink()
        stopped=threading.Event()
        def meter():
            with (root/"resource-monitor.jsonl").open("a") as stream:
                while not stopped.is_set():
                    free,used,pin,pout=swap()
                    event(stream,dict(wall_ns=time.time_ns(),available_kib=free,swap_kib=used,pswpin=pin,pswpout=pout))
                    if free<p["minimum_available_kib"] or used or pin>start[2] or pout>start[3]:
                        stopfile.touch();return
                    stopped.wait(.5)
        watch=threading.Thread(target=meter);watch.start()
        try:
            with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn")) as pool:
                pending=iter(all_keys);running={}
                failures={}
                def assign(slot,key):
                    if stopfile.exists():raise RuntimeError("runtime resource gate")
                    if shutil.disk_usage(root).free<3*1024**3:raise OSError("native trace disk reserve exhausted")
                    running[pool.submit(execute,key,root,slot)]=(slot,key)
                for slot in range(workers):
                    assign(slot,next(pending))
                while running:
                    ready,_=wait(running,return_when=FIRST_COMPLETED)
                    for future in ready:
                        slot,key=running.pop(future)
                        try:
                            print(json.dumps(future.result()),flush=True)
                        except Exception:
                            failures[key]=failures.get(key,0)+1
                            if stopfile.exists() or failures[key]>=3:raise
                            assign(slot,key)
                            continue
                        key=next(pending,None)
                        if key is not None:assign(slot,key)
        finally:
            stopped.set();watch.join()
    return all_keys


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--run-root",default=RUN/"fast-target",type=Path)
    parser.add_argument("--workers",type=int,choices=(4,5),required=True)
    a=parser.parse_args();run(a.run_root,a.workers)
