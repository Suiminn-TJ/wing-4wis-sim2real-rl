"""Fit M1 on vectorized rollouts and independently recorded native source data."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gate_b.planning.fit import m1_train
from gate_b.planning.model import option
from gate_b.tournament_eval.bundle import publish, sha
from wing_mj.protocol import OUT, TEACHER
from wing_mj.train import load_checkpoint
from wing_mj.vector_env import VectorEnv


def vector_rows(source, fit, batches):
    artifact=json.loads((source/"native.json").read_bytes())["artifacts"]
    model=load_checkpoint(source/artifact["zip"],artifact)
    env=VectorEnv(2048,seed=fit)
    actor=model.policy.actor.to(env.device).eval()
    values=[]
    completed=0
    budget=2565
    assigned=min(env.batch,budget)
    live=env.idx<budget
    rng=torch.Generator(device=env.device).manual_seed(fit+811)
    with torch.no_grad():
        x,mask,_=env.observation()
        while completed<budget:
            scores=actor(x).masked_fill(~mask,-torch.inf)
            action=torch.multinomial(scores.softmax(-1),1,generator=rng)[:,0]
            outcome=env.step(torch.where(live,action,-1))
            successor,next_mask,_=env.observation()
            done=outcome[:,2]>0
            data=(x,successor,action,outcome[:,0]-outcome[:,4],outcome[:,1],done)
            sample=live&(torch.rand(env.batch,generator=rng,device=env.device)<.07)
            values.append(tuple(a[sample].cpu().numpy() for a in data))
            episodes=int(done.sum())
            take=min(episodes,budget-assigned)
            live=(live&~done)|(done&(done.long().cumsum(0)<=take))
            assigned+=take
            completed+=episodes
            x,mask=successor,next_mask
    full=tuple(np.concatenate(c) for c in zip(*values,strict=True))
    indices=np.random.default_rng(fit).permutation(len(full[0]))[:batches]
    return [a[indices] for a in full],completed


def native_rows(source, rng, count):
    samples=[]
    receipts=sorted((source/"episodes").glob("*/episode.json"))
    if len(receipts)!=285:
        raise ValueError("the complete native curriculum is required")
    for receipt in receipts:
        path=receipt.with_name("trajectory.npz")
        row=json.loads(receipt.read_bytes())
        if sha(path)!=row["trajectory_sha256"]:
            raise ValueError(f"invalid training trajectory {path}")
        with np.load(path,allow_pickle=False) as n:
            take=max(2,round(count/len(receipts)))
            indices=rng.choice(len(n["action"]),size=min(take,len(n["action"])),replace=False)
            samples.append(tuple(a[indices] for a in (n["actor"],n["next_actor"],n["action"],
                            n["reward"]-n["shaping"],n["tau_s"],np.arange(len(n["action"]))==len(n["action"])-1)))
    return [np.concatenate(a) for a in zip(*samples,strict=True)]


def fit(args):
    args.output.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(args.seed)
    vector,count=vector_rows(args.curriculum,args.seed,args.vector_rows)
    native=native_rows(args.curriculum,rng,max(285,args.vector_rows//9))
    keys=("x","next","a","r","tau","done")
    merged={k:np.concatenate((v,n)) for k,v,n in zip(keys,vector,native,strict=True)}
    merged["features"]=np.asarray([option(x,int(a)).physical for x,a in zip(merged["x"],merged["a"],strict=True)])
    order=rng.permutation(len(merged["x"]))
    val, training=order[::8],order[np.arange(len(order))%8!=0]
    parts={k:{name:a[ix] for name,a in merged.items()} for k,ix in (("train",training),("validation",val))}
    report=m1_train(args.output,parts,args.seed,TEACHER)
    manifest=publish(args.output/"bundles","M1",args.seed,args.output/"m1/model.json",registered_seeds=[args.seed])
    report.update(vector_episodes=count,native_episodes=285,vector_rows=len(vector[0]),native_rows=len(native[0]),
                  control_training_profile="source curriculum before fast-envelope evaluation",
                  manifest=str(manifest),manifest_sha256=sha(manifest))
    (args.output/"fit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--curriculum",required=True,type=Path)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--seed",type=int,default=386761)
    cli.add_argument("--vector-rows",type=int,default=8100)
    fit(cli.parse_args())
