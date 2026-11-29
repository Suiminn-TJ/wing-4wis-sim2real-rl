"""Execute the compressed, source-only simulation budget with immutable per-episode receipts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing
import os
from pathlib import Path
import tempfile

# Spawned processes inherit these limits before importing numerical runtimes.
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from .collect import digest, write_json
from .protocol import OUT, RUN, TEACHER, memory_kib, seed_for, validation_cases
from .refine import verify_validation
from .train import held_gate, load_checkpoint, model, read, run, source_parts, tasks, verify_artifacts


def immutable(file, value):
    if file.exists():
        if read(file)!=value:
            raise ValueError(f"sealed receipt changed: {file}")
    else:
        write_json(file,value)
    return value


def physical_rows(pool, specs):
    """Previously sealed physical episodes are validated in the parent and never redispatched."""
    found={}
    missing=[]
    for task in specs:
        folder=Path(task["folder"])/"episodes"/f"{task['id']:05d}"
        receipt=folder/"episode.json"
        if not receipt.exists():
            missing.append(task)
            continue
        row=read(receipt)
        if row["assignment"]!=task or digest(folder/"trajectory.npz")!=row["trajectory_sha256"]:
            raise ValueError(f"existing physical receipt differs from requested assignment: {folder}")
        found[task["id"]]=row
    if missing:
        for row in run(pool,missing):
            found[row["assignment"]["id"]]=row
    return [found[t["id"]] for t in specs]


def final_validation(pool,out,fit,method,artifact,no_steer):
    from scipy.stats import trim_mean
    specs=tasks(out,fit,method,"validate",range(len(validation_cases())),artifact,no_steer,validation=True)
    rows=physical_rows(pool,specs)
    capped=[r["elapsed_s"] if r["success"] else 135. for r in rows]
    score=dict(success=sum(r["success"] for r in rows),n=len(rows),
               capped_iqm_s=float(trim_mean(capped,.25)),elapsed_s=[r["elapsed_s"] for r in rows],
               terminal=[r["reason"] for r in rows])
    verify_validation(out,score,artifact)
    return score


def check_actor(out,art):
    verify_artifacts(out,art)
    proof=art["onnx_parity"]
    if (proof["inputs"]!=["public","masks"] or proof["rows"]!=proof["identical_actions"]
            or proof["rows"]<32 or proof["illegal_nonzero_probabilities"]):
        raise ValueError(f"invalid public actor export: {out}")


def selected(out,point,signature):
    if digest(OUT/"fast-protocol.json")!=signature:
        raise ValueError("fast protocol changed during training")
    return immutable(out/"fast-selection.json",dict(point,trained_episodes=point["episodes"],
         plateau=None,fast_protocol_sha256=signature,selection_rule="final fixed budget"))


def existing_b5(pool,root,fit,budget,reduced,signature):
    out=root/("b5-no-steer" if reduced else "b5")
    point=read(out/"selected.json")
    if point!=read(out/f"fit-{budget}.json") or point["episodes"]!=budget:
        raise ValueError(f"warm actor is not the original final B5 checkpoint: {out}")
    check_actor(out,point["artifacts"])
    score=final_validation(pool,out/f"valid-{budget}",fit,"B5",out/point["artifacts"]["onnx"],reduced)
    if any(point[k]!=v for k,v in score.items()):
        raise ValueError(f"original B5 final validation receipt changed: {out}")
    return selected(out,point,signature)


def warm_start(out,fit,warm_dir,warm_point,signature):
    from gate_b.learning.training_job import publish
    warm=warm_point["artifacts"]
    check_actor(warm_dir,warm)
    lock=dict(warm_dir=str(warm_dir),warm_zip_sha256=warm["zip_sha256"],
              warm_actor_sha256=warm["actor_sha256"],fast_protocol_sha256=signature)
    marker=out/"fast-start.json"
    if marker.exists():
        start=read(marker)
        if any(start.get(k)!=v for k,v in lock.items()):
            raise ValueError(f"warm start belongs to another PPO fit: {out}")
        art=start["artifacts"]
    else:
        p=model(fit)
        p.anchor_beta=.1
        p.start_horizon=6
        teacher=load_checkpoint(warm_dir/warm["zip"],warm).policy.actor
        p.policy.actor.load_state_dict(teacher.state_dict())
        p.policy.anchor.load_state_dict(teacher.state_dict())
        p.policy.anchor_ready.fill_(True)
        art=publish(p,out,"fast-start",fit)
        immutable(marker,dict(lock,artifacts=art))
    check_actor(out,art)
    if art["actor_sha256"]!=warm["actor_sha256"]:
        raise ValueError("PPO warm actor differs from selected B5")
    return art


def fit_ppo(pool,root,fit,budget,wave,warm_point,reduced,signature):
    from gate_b.learning.training_job import ppo_fit, publish
    out=root/("m2-no-steer" if reduced else "m2")
    out.mkdir(parents=True,exist_ok=True)
    warm_dir=root/("b5-no-steer" if reduced else "b5")
    prev=warm_start(out,fit,warm_dir,warm_point,signature)
    for first in range(0,budget,wave):
        n=first+wave
        progress=1.-first/(budget-wave)
        prefix=round(6*progress)
        specs=tasks(out,fit,"M2","ppo",range(first,n),out/prev["onnx"],reduced,prefix=prefix)
        rows=physical_rows(pool,specs)
        marker=out/f"fast-fit-{n}.json"
        lock=dict(episodes=n,previous_zip_sha256=prev["zip_sha256"],fast_protocol_sha256=signature)
        if marker.exists():
            point=read(marker)
            if any(point.get(k)!=v for k,v in lock.items()):
                raise ValueError(f"PPO wave predecessor or protocol mismatch: {marker}")
        else:
            p=load_checkpoint(out/prev["zip"],prev)
            stats=ppo_fit(p,out,rows,n,budget,seed_for("ppo",fit,n),progress=progress)
            art=publish(p,out,f"fast-wave-{n}",fit+n)
            point=immutable(marker,dict(lock,optimizer=stats,artifacts=art))
        check_actor(out,point["artifacts"])
        stats=point["optimizer"]
        if (stats["terminal_zero_bootstraps"]!=wave or stats["progress"]!=progress
                or abs(stats["anchor_beta"]-.1*progress)>1e-10 or stats["decisions"]!=sum(r["steps"] for r in rows)
                or stats["optimizer_rows"]+stats["excluded_prefix"]!=stats["decisions"]
                or stats["excluded_prefix"]!=sum(r["expert_calls"] for r in rows)):
            raise ValueError(f"invalid PPO accounting: {marker}")
        prev=point["artifacts"]
        print(f"source {out.name}/{fit} {n}/{budget}, KL={stats['anchor_beta']:.4g}, prefix={prefix}",flush=True)
    if stats["anchor_beta"] or stats["excluded_prefix"]:
        raise ValueError("last PPO wave includes KL anchoring or expert actions")
    score=final_validation(pool,out/f"valid-{budget}",fit,"M2",out/prev["onnx"],reduced)
    return selected(out,dict(point,validation=score,plateau_checks=0),signature)


def fit_b5(pool,root,fit,stages,signature):
    from gate_b.learning.training_job import bc_fit, publish
    out=root/"b5"
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    previous=None
    for batch,mix in zip(stages,(1.,.75,.5,.25,0.),strict=True):
        first=len(rows)
        n=first+batch
        path=out/previous["onnx"] if previous else None
        rows.extend(physical_rows(pool,tasks(out,fit,"B5","dagger",range(first,n),path,False,mix=mix)))
        marker=out/f"fast-fit-{n}.json"
        lock=dict(episodes=n,previous_zip_sha256=previous["zip_sha256"] if previous else None,
                  fast_protocol_sha256=signature)
        if marker.exists():
            point=read(marker)
            if any(point.get(k)!=v for k,v in lock.items()):
                raise ValueError(f"B5 wave predecessor or protocol mismatch: {marker}")
        else:
            p=load_checkpoint(out/previous["zip"],previous) if previous else model(fit)
            stat=bc_fit(p,out,rows,seed_for("bc",fit,n),epochs=8)
            point=immutable(marker,dict(lock,artifacts=publish(p,out,f"fast-wave-{n}",fit+n),bc=stat))
        previous=point["artifacts"]
        check_actor(out,previous)
        print(f"source B5/{fit} {n}/{sum(stages)}",flush=True)
    score=final_validation(pool,out/f"valid-{n}",fit,"B5",out/previous["onnx"],False)
    return selected(out,dict(point,**score),signature)


def fit_m1(pool,root,fit,budget,variants,signature,reuse):
    from gate_b.planning.fit import m1_train
    from gate_b.planning.policy import load_policy
    from .export_rollout import export
    out=root/"m1"
    out.mkdir(parents=True,exist_ok=True)
    target=out/f"fit-{budget}"
    specs=tasks(out,fit,"M1","m1data",range(budget))
    if reuse and (not (target/"fit.json").is_file() or any(not (out/"episodes"/f"{i:05d}"/"episode.json").is_file() for i in range(budget))):
        raise ValueError("compressed first M1 must reuse its original complete source collection and fit")
    rows=physical_rows(pool,specs)
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=out) as temp:
            work=Path(temp)
            parts=source_parts(out,rows,fit)
            result=m1_train(work,parts,fit,TEACHER)
            v=parts["validation"]
            ids=np.linspace(0,len(v["x"])-1,32,dtype=int)
            result["onnx_heads"]=export(work,v["x"][ids],v["a"][ids])
            result["fast_protocol_sha256"]=signature
            write_json(work/"fit.json",result)
            work.rename(target)
    record=read(target/"fit.json")
    proof=read(target/"head-parity.json")
    net=digest(target/"networks.npz")
    if (proof["rows"]!=32 or proof["network_sha256"]!=net or proof["onnx_sha256"]!=digest(target/"value-and-time.onnx")
            or net!=record["network_sha256"] or (not reuse and record.get("fast_protocol_sha256")!=signature)):
        raise ValueError(f"unverified M1 fit: {target}")
    checks={}
    for variant in variants:
        config=target/variant/"model.json"
        meta=read(config)
        if (meta["files"]["networks.npz"]!=net or meta["train_seed"]!=fit or meta["method"].lower()!=variant):
            raise ValueError("M1 fit or ablation does not reference its registered shared network")
        load_policy(config)
        checks[variant]=final_validation(pool,target/f"valid-{variant}",fit,"M1",config,False)
    return selected(out,dict(episodes=budget,models=str(target),variants=checks),signature)


def settings():
    file=OUT/"fast-protocol.json"
    spec=read(file)
    if (spec["fits"]!=[386761,591832] or spec["version"]!=1 or spec["ppo_wave_episodes"]!=20
            or spec["second_b5_stages"]!=[50]*5 or spec["validation_cases"]!=len(validation_cases())
            or spec["training"]!={"386761":{"B5":500,"B5-no-steer":500,"M1":400,"M2":300,"M2-no-steer":300},
                                   "591832":{"B5":250,"M1":300,"M2":300}}
            or spec["source_release_sha256"]!=digest(OUT/"source-release.json")
            or spec["training_worker_limit"]!=12 or spec["minimum_available_kib"]!=2*1024**2):
        raise ValueError("unsupported compressed protocol")
    return spec,digest(file)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,choices=(8,10,12),default=10)
    parser.add_argument("--fit1-ppo-only",action="store_true",help="stop after both first-fit PPO final validations")
    args=parser.parse_args()
    spec,signature=settings()
    if args.workers>min(len(os.sched_getaffinity(0)),spec["training_worker_limit"]):
        parser.error("requested pool exceeds the available CPUs or registered maximum")
    if memory_kib()<spec["minimum_available_kib"]+args.workers*768*1024:
        raise MemoryError("starting the pool would compromise the registered 2 GiB reserve")
    with (RUN/"scheduler.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        held_gate()
        if any((OUT/name).exists() for name in ("target-release.json","fast-target-release.json")):
            raise RuntimeError("source training is closed after target release")
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
            first,second=spec["fits"]
            root=RUN/str(first)
            budget=spec["training"][str(first)]
            wave=spec["ppo_wave_episodes"]
            for variant,reduced in (("B5",False),("B5-no-steer",True)):
                warm=existing_b5(pool,root,first,budget[variant],reduced,signature)
                fit_ppo(pool,root,first,budget["M2-no-steer" if reduced else "M2"],wave,warm,reduced,signature)
            if args.fit1_ppo_only:
                return
            fit_m1(pool,root,first,budget["M1"],("m1","m1-no-residual"),signature,True)
            root=RUN/str(second)
            budget=spec["training"][str(second)]
            warm=fit_b5(pool,root,second,spec["second_b5_stages"],signature)
            fit_m1(pool,root,second,budget["M1"],("m1",),signature,False)
            fit_ppo(pool,root,second,budget["M2"],wave,warm,False,signature)


if __name__=="__main__":
    main()
