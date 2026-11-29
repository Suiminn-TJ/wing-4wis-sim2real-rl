"""Whole-episode source training with common registered domains and source-only selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .collect import collect, digest, write_json
from .protocol import FIT_SEEDS, OUT, ROOT, RUN, TEACHER, memory_kib, seed_for, training_case, validation_cases

def read(path):
    return json.loads(path.read_text())

def held_gate():
    cert=read(OUT/"source-release.json")
    if cert.get("passed") is not True or not cert.get("hashes"):
        raise RuntimeError("physical and information alignment gate is pending")
    for file,expected in cert["hashes"].items():
        if digest(ROOT/file)!=expected:
            raise RuntimeError(f"gate evidence or code changed: {file}")

def tasks(folder,fit,stream,mode,indices,policy=None,no_steer=False,mix=0.,prefix=0,validation=False):
    val=validation_cases() if validation else None
    return [dict(folder=str(folder),id=i,case=val[i] if validation else training_case(fit,stream,i),
        policy_seed=seed_for("action",fit,stream,i),mode=mode,policy=str(policy) if policy else None,
        policy_sha256=digest(policy) if policy else None,no_steer=no_steer,mix=mix,prefix=prefix) for i in indices]

def run(pool,specs):
    if memory_kib()<2.5*1024**2:
        raise MemoryError("insufficient reserve to dispatch physics")
    from concurrent.futures import wait
    for attempt in range(3):
        pending=[pool.submit(collect,task) for task in specs]
        wait(pending)
        try:
            return [f.result() for f in pending]
        except (OSError,TimeoutError,MemoryError):
            # Previous futures can still finish; wait for the entire wave before retry.
            # Immutable episode receipts then skip completed episodes.
            if attempt==2: raise
            import time
            time.sleep(5.)


def validate(pool,folder,fit,stream,policy,no_steer):
    from scipy.stats import trim_mean
    rows=run(pool,tasks(folder,fit,stream,"validate",range(len(validation_cases())),policy,no_steer,validation=True))
    scores=[r["elapsed_s"] if r["success"] else 135. for r in rows]
    return dict(success=sum(r["success"] for r in rows),n=len(rows),capped_iqm_s=float(trim_mean(scores,.25)),
                elapsed_s=[r["elapsed_s"] for r in rows],terminal=[r["reason"] for r in rows])

def rank(point):
    return point["success"],-point["capped_iqm_s"]

def model(seed,warm=None):
    import torch
    from gate_b.env import GateBEnv
    from gate_b.learning.smdp_ppo import TimedMaskablePPO
    torch.set_num_threads(1)
    p=TimedMaskablePPO(env=GateBEnv(None),device="cpu",seed=seed,n_steps=64,batch_size=64,
        n_epochs=4,gamma=.99,gae_lambda=.95,anchor_beta=.1 if warm else 0.,start_horizon=6 if warm else 0)
    if warm:
        teacher=load_checkpoint(warm,read(warm.parent/"selected.json")["artifacts"]).policy.actor
        p.policy.actor.load_state_dict(teacher.state_dict())
        p.policy.anchor.load_state_dict(teacher.state_dict())
        p.policy.anchor_ready.fill_(True)
    return p

def verify_artifacts(out,artifacts):
    for kind in ("onnx","zip"):
        if digest(out/artifacts[kind])!=artifacts[kind+"_sha256"]:
            raise ValueError(f"registered {kind} checkpoint changed in {out}")


def load_checkpoint(path,artifacts):
    from gate_b.learning.smdp_ppo import TimedMaskablePPO
    from gate_b.learning.training_job import state_sha
    verify_artifacts(path.parent,artifacts)
    model=TimedMaskablePPO.load(str(path),device="cpu")
    if state_sha(model.policy.actor)!=artifacts["actor_sha256"]:
        raise ValueError("restored actor differs from behavior checkpoint")
    return model

def b5(pool,fit,root,no_steer):
    from gate_b.learning.training_job import bc_fit,publish
    out=root/("b5-no-steer" if no_steer else "b5")
    out.mkdir(parents=True,exist_ok=True)
    p=model(fit)
    rows=[]
    best=None
    for stage,mix in enumerate((1.,.75,.5,.25,0.)):
        n=(stage+1)*100
        prev=out/f"wave-{n-100}.onnx" if stage else None
        rows+=run(pool,tasks(out,fit,"B5","dagger",range(n-100,n),prev,no_steer,mix=mix))
        receipt=out/f"fit-{n}.json"
        if receipt.exists():
            point=read(receipt)
            p=load_checkpoint(out/point["artifacts"]["zip"],point["artifacts"])
        else:
            bc=bc_fit(p,out,rows,seed_for("bc",fit,n),epochs=8)
            art=publish(p,out,f"wave-{n}",fit+n)
            score=validate(pool,out/f"valid-{n}",fit,"B5",out/art["onnx"],no_steer)
            point=dict(episodes=n,bc=bc,artifacts=art,**score)
            write_json(receipt,point)
        if n>=500 and (best is None or rank(point)>rank(best)):
            best=point
        print(f"B5 {fit} no_steer={no_steer} {n}/500 {point['success']}/{point['n']}",flush=True)
    write_json(out/"selected.json",best)
    return out/best["artifacts"]["zip"]

def source_parts(out,rows,fit):
    from gate_b.planning.model import option
    groups={"train":[],"validation":[]}
    for row in rows:
        ix=row["assignment"]["id"]
        with np.load(out/"episodes"/f"{ix:05d}"/"trajectory.npz",allow_pickle=False) as t:
            rng=np.random.default_rng(seed_for("m1-fit-row",fit,ix))
            n=len(t["action"])
            ixes=np.sort(rng.choice(n,min(192,n),replace=False))
            # The final physical transition carries the terminal or hard-cap return.
            ixes[-1]=n-1
            x=t["actor"][ixes]
            a=t["action"][ixes]
            data=dict(x=x,a=a,next=t["next_actor"][ixes],r=(t["reward"]-t["shaping"])[ixes],
                tau=t["tau_s"][ixes],done=(ixes==n-1),
                features=np.stack([option(xi,int(ai)).physical for xi,ai in zip(x,a)]))
            groups["validation" if (ix//2)%4==3 else "train"].append(data)
    return {k:{name:np.concatenate([p[name] for p in parts]) for name in parts[0]} for k,parts in groups.items()}

def m1(pool,fit,root):
    from gate_b.planning.fit import m1_train
    out=root/"m1"
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    best=None
    for n in (200,400,500,600):
        rows+=run(pool,tasks(out,fit,"M1","m1data",range(len(rows),n)))
        target=out/f"fit-{n}"
        if not (target/"fit.json").exists():
            with tempfile.TemporaryDirectory(dir=out) as scratch:
                work=Path(scratch)
                parts=source_parts(out,rows,fit)
                result=m1_train(work,parts,fit,TEACHER)
                from .export_rollout import export
                valid=parts["validation"]
                indices=np.linspace(0,len(valid["x"])-1,32,dtype=int)
                result["onnx_heads"]=export(work,valid["x"][indices],valid["a"][indices])
                write_json(work/"fit.json",result)
                work.rename(target)
        checks={}
        for variant in ("m1","m1-no-residual"):
            path=target/variant/"model.json"
            checks[variant]=validate(pool,target/f"valid-{variant}",fit,"M1",path,False)
        point=dict(episodes=n,models=str(target),variants=checks)
        write_json(target/"validation.json",point)
        # Ablation uses exactly the same fitted value, calibration, and training split.
        if n>=500 and (best is None or rank(checks["m1"])>rank(best["variants"]["m1"])):
            best=point
        print(f"M1 {fit} {n}/600 {checks}",flush=True)
    write_json(out/"selected.json",best)

def m2(pool,fit,root,warm,no_steer):
    from gate_b.learning.training_job import publish,ppo_fit
    out=root/("m2-no-steer" if no_steer else "m2")
    out.mkdir(parents=True,exist_ok=True)
    p=model(fit,warm)
    start_meta=out/"start.json"
    if start_meta.exists():
        verify_artifacts(out,read(start_meta))
    else:
        write_json(start_meta,publish(p,out,"start",fit))
    best=None
    stagnant=0
    progress_best=None
    for first in range(0,1000,20):
        n=first+20
        # Finish JSRL and KL decay by the minimum eligible source-only stopping point.
        progress=max(0.,1-first/480.)
        behavior=out/(f"wave-{first}.onnx" if first else "start.onnx")
        rows=run(pool,tasks(out,fit,"M2","ppo",range(first,n),behavior,no_steer,prefix=round(6*progress)))
        receipt=out/f"fit-{n}.json"
        if receipt.exists():
            point=read(receipt)
            p=load_checkpoint(out/f"wave-{n}.zip",point["artifacts"])
        else:
            stat=ppo_fit(p,out,rows,n,1000,seed_for("ppo",fit,n),progress=progress)
            art=publish(p,out,f"wave-{n}",fit+n)
            point=dict(episodes=n,optimizer=stat,artifacts=art)
            if n%100==0:
                point["validation"]=validate(pool,out/f"valid-{n}",fit,"M2",out/art["onnx"],no_steer)
            write_json(receipt,point)
        if n%100==0:
            v=point["validation"]
            improving=progress_best is None or v["success"]>progress_best["success"] or (
                v["success"]==progress_best["success"] and v["capped_iqm_s"]<=progress_best["capped_iqm_s"]-2.)
            if improving:
                progress_best=v
            stagnant=0 if improving else stagnant+1
            if n>=500 and (best is None or rank(v)>rank(best["validation"])):
                best=point
            print(f"M2 {fit} no_steer={no_steer} {n}/1000 {v['success']}/{v['n']}",flush=True)
            if n>=500 and stagnant>=3:
                break
    write_json(out/"selected.json",dict(**best,trained_episodes=n,plateau_checks=stagnant))

def main():
    import fcntl
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=4)
    a=ap.parse_args()
    held_gate()
    if not 1<=a.workers<=read(OUT/"source-protocol.json")["max_workers"]:
        ap.error("worker count outside registered resource limits")
    RUN.mkdir(parents=True,exist_ok=True)
    lock=(RUN/"scheduler.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        for fit in FIT_SEEDS:
            root=RUN/str(fit)
            warm=b5(pool,fit,root,False)
            reduced=b5(pool,fit,root,True)
            m1(pool,fit,root)
            m2(pool,fit,root,warm,False)
            m2(pool,fit,root,reduced,True)

if __name__=="__main__":
    main()
