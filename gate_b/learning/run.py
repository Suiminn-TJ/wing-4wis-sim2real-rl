"""Collect exactly the registered B5 or M2 training episodes on the signed -30° baseline."""
import argparse
import fcntl
from functools import partial
import json
from pathlib import Path
import sys

import torch
from stable_baselines3.common.vec_env import SubprocVecEnv

from .episode_store import atomic_json, read, sha, synced_replace
from .registered_workers import TrainingSlot, resolve
from .training_job import (PROTOCOL, RELEASE, assignments, bc_fit, checkpoint, new_model, ppo_fit,
                           publish, state_sha, verified_expert, verified_release, warm_artifact)
from .smdp_ppo import TimedMaskablePPO


def world(factory,slot,seed,angle,variant):
    """Legacy evaluation entry; keep the existing HeldOut wrapper contract."""
    env=resolve(factory)(slot=slot,angle=angle,seed=seed)
    env.use_mask=variant!="no-mask"
    env.observe_steering=variant!="no-steering"
    return env


def save_or_verify(path,data):
    if path.exists():
        if read(path)!=data:
            raise ValueError(f"registered input changed on resume: {path}")
    else:
        atomic_json(path,data)


def recover_ledger(out):
    rows={}
    for path in sorted((out/"episodes").glob("*/episode.json")):
        row=read(path)
        i=row["assignment"]["id"]
        if i in rows or i!=int(path.parent.name):
            raise ValueError("duplicate episode in durable ledger")
        artifacts=[(path.parent/"trajectory.npz",row["trajectory_sha256"]),
                   (path.parent/row["attempt"]/"actions.jsonl.gz",row["raw_journal_sha256"])]
        if row["source"]=="gazebo":
            artifacts.append((Path(row["native_terminal"]),row["native_sha256"]))
        if any(sha(artifact)!=expected for artifact,expected in artifacts):
            raise ValueError(f"previously settled training evidence changed: {path}")
        rows[i]=row
    # A crash can leave NEW per-episode receipts beyond the last atomic index.
    # Published index rows must themselves survive unchanged, including failed missions.
    ledger=out/"episodes.jsonl"
    if ledger.exists():
        seen=set()
        with ledger.open() as src:
            for line in src:
                old=json.loads(line)
                i=old["assignment"]["id"]
                if old!=rows.get(i) or i in seen:
                    raise ValueError("settled training episode lost, duplicated, or changed")
                seen.add(i)
    return rows


def sync_ledger(out,rows):
    def write(f):
        for i in sorted(rows):
            f.write((json.dumps(rows[i],separators=(",",":"),allow_nan=False)+"\n").encode())
    synced_replace(out/"episodes.jsonl",write)


def run(out,job,specs,*,factory="gate_b.worker:make_env",stop_after_wave=None):
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    with (out/"training.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return locked_run(out,job,specs,factory,stop_after_wave)


def locked_run(out,job,specs,factory,stop_after_wave):
    save_or_verify(out/"assignments.json",specs)
    job=dict(job,assignments_sha256=sha(out/"assignments.json"),quota=len(specs))
    if job["method"]=="m2":
        job["warm_zip_sha256"]=sha(Path(job["warm"])/"dagger.zip")
        if not (out/"registration.json").exists():
            warm_artifact(job)
    save_or_verify(out/"registration.json",job)
    rows=recover_ledger(out)
    for i,row in rows.items():
        if i>=len(specs) or row["assignment"]!=specs[i] or row["source"]!=job["source"]:
            raise ValueError("recovered terminal belongs to a different registered job")
    if (out/"training.json").exists():
        complete=read(out/"training.json")
        if (len(rows)!=len(specs) or complete["registration_sha256"]!=sha(out/"registration.json")
                or complete["ledger_sha256"]!=sha(out/"episodes.jsonl")):
            raise ValueError("published run no longer matches its full ledger")
        for art in complete["artifacts"].values():
            if sha(out/art["onnx"])!=art["onnx_sha256"] or sha(out/art["zip"])!=art["zip_sha256"]:
                raise ValueError("published model changed")
        return complete
    sync_ledger(out,rows)
    torch.set_num_threads(1)
    workers=SubprocVecEnv([partial(TrainingSlot,i,out,job["variant"],job["calibration"],job["expert_loader"],factory,
                                  calibration_sha=job["calibration_sha256"],audit_demo=bool(job.get("focus_root")))
                           for i in range(3)],start_method="forkserver")
    try:
        progress=out/"progress.json"
        if progress.exists():
            status=read(progress)
            cp=status["checkpoint"]
            if sha(out/cp["path"])!=cp["sha256"]:
                raise ValueError("resume checkpoint changed")
            model=TimedMaskablePPO.load(str(out/cp["path"]),env=workers,device=job["device"])
            if state_sha(model.policy.actor)!=cp["actor_sha256"] or not set(range(status["finished"])).issubset(rows):
                raise ValueError("checkpoint/episode mismatch")
        else:
            model,initial=new_model(workers,job)
            status=dict(finished=0,checkpoint=checkpoint(model,out,0),initial=initial,artifacts={},updates=[])
            atomic_json(progress,status)
        wave_count=0
        while status["finished"]<len(specs):
            start=status["finished"]
            stage=specs[start]["stage"]
            end=start+1
            while end<min(start+3,len(specs)) and specs[end]["stage"]==stage:
                end+=1
            selected=specs[start:end]
            cp=status["checkpoint"]
            missing={s["slot"]:s for s in selected if s["id"] not in rows}
            replies=(workers.env_method("collect_wave",missing,str(out/cp["path"]),cp["sha256"],
                                        indices=list(missing)) if missing else [])
            errors=[]
            for reply in replies:
                if not reply["ok"]:
                    errors.append(reply)
                    continue
                row=reply["terminal"]
                rows[row["assignment"]["id"]]=row
            sync_ledger(out,rows)
            if errors:
                raise RuntimeError(f"unfinished registered training assignments: {errors}")
            records=[rows[s["id"]] for s in selected]
            if any(r["assignment"]!=s or r["behavior_sha256"]!=cp["sha256"]
                   for s,r in zip(selected,records,strict=True)):
                raise ValueError("episode trajectory was collected under a different snapshot")
            if job.get("focus_root") and stage=="bc" and start==0:
                from .focus_demo import first_batch
                first_batch(out,records)
            for rec in records:
                traj=out/"episodes"/f'{rec["assignment"]["id"]:05d}'/"trajectory.npz"
                if sha(traj)!=rec["trajectory_sha256"]:
                    raise ValueError("trajectory hash does not match the original business result")
            round_end=end==len(specs) or specs[end]["stage"]!=stage
            artifact=None
            if job["method"]=="m2":
                update=ppo_fit(model,out,records,end,len(specs),job["seed"]+start)
                status["checkpoint"]=checkpoint(model,out,end)
                if end==750: artifact="m2-750"
                if end==len(specs): artifact="m2"
            elif round_end:
                update=bc_fit(model,out,[rows[i] for i in range(end)],job["seed"]+len(status["updates"]),
                              epochs=12 if stage=="bc" else 4)
                status["checkpoint"]=checkpoint(model,out,end)
                artifact={"bc":"bc","dagger-3":"dagger-round-3","dagger-4":"dagger"}.get(stage)
            else:
                update=None
            if update is not None:
                status["updates"].append(dict(stage=stage,after=end,**update))
            if artifact:
                status["artifacts"][artifact]=dict(episodes=end,**publish(model,out,artifact,job["seed"]))
            status["finished"]=end
            atomic_json(progress,status)
            print(f'{job["method"]} {job["variant"]} {job["seed"]} {stage} {end}/{len(specs)}',flush=True)
            wave_count+=1
            if stop_after_wave and wave_count>=stop_after_wave and end!=len(specs):
                return status
        if len(rows)!=len(specs):
            raise RuntimeError("registered quota differs from the terminal ledger")
        candidates=({"BC":["bc"],"DAgger":["dagger","dagger-round-3"]} if job["method"]=="b5"
                    else {"M2":["m2","m2-750"]})
        # Order is a signed tie breaker: the final artifact has priority in every family.
        candidates={k:[dict(name=n,tie_priority=i,**status["artifacts"][n]) for i,n in enumerate(names)
                       if n in status["artifacts"]] for k,names in candidates.items()}
        meta=dict(method=job["method"],seed=job["seed"],angle=-30,variant=job["variant"],
                  source=job["source"],registration_sha256=sha(out/"registration.json"),
                  ledger_sha256=sha(out/"episodes.jsonl"),episodes=sorted(rows),initial=status["initial"],
                  artifacts=status["artifacts"],selection_candidates=candidates,updates=status["updates"])
        atomic_json(out/"training.json",meta)
        return meta
    finally:
        workers.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("method",choices=["b5","m2"])
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--calibration",type=Path,required=True,help="frozen calibrated depth-3 B4 model manifest")
    p.add_argument("--variant",choices=["primary","no-steering","no-mask","no-warmstart"],default="primary")
    p.add_argument("--warm",type=Path,help="matched completed B5 directory; also required for the no-warmstart KL teacher")
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    a=p.parse_args()
    if Path(sys.prefix).resolve()!=(Path.home()/".local/wing-rl").resolve():
        p.error("run the training CLI using ~/.local/wing-rl/bin/python")
    if (a.method=="m2")!=(a.warm is not None) or (a.method=="b5" and a.variant=="no-warmstart"):
        p.error("only M2 requires --warm; only M2 supports the no-warmstart ablation")
    if a.device=="cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    protocol=verified_release(a.seed)
    specs=assignments(a.seed,a.method,protocol)
    loader="gate_b.planning:load_expert"
    cal=a.calibration.resolve(strict=True)
    fit_sha=verified_expert(cal)
    job=dict(method=a.method,variant=a.variant,seed=a.seed,angle=-30,source="gazebo",device=a.device,
             expert_loader=loader,calibration=str(cal),calibration_sha256=sha(cal),calibration_fit_sha256=fit_sha,
             release_sha256=sha(RELEASE),protocol_sha256=sha(PROTOCOL),
             code_sha256={name:sha(Path(__file__).with_name(name)) for name in
                 ("run.py","training_job.py","registered_workers.py","episode_store.py","smdp_ppo.py","policy.py",
                  "imitation.py","export.py")},
             warm=str(a.warm.resolve(strict=True)) if a.warm else None)
    run(a.out,job,specs)


if __name__=="__main__":
    main()
