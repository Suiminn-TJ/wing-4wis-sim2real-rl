"""Whole-episode source training with common registered domains and source-only selection."""
import json
from pathlib import Path

import numpy as np

from gate_b.observations import HISTORY_N

from .collect import collect, digest
from .protocol import OUT, ROOT, TEACHER, memory_kib, seed_for, training_case, validation_cases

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


def model(seed,warm=None,*,history_length=HISTORY_N):
    import torch
    from gate_b.env import GateBEnv
    from gate_b.learning.smdp_ppo import TimedMaskablePPO
    torch.set_num_threads(1)
    p=TimedMaskablePPO(env=GateBEnv(None,history_length=history_length),device="cpu",seed=seed,n_steps=64,batch_size=64,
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
