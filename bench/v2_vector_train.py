"""Measure and train on the planar 4WIS curriculum with whole-episode accounting."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from gate_b.observations import HISTORY_EXTENDED, HISTORY_N, SWITCH_COST
from gate_b.reward import GAMMA, LAMBDA
from wing_mj.vector_env import VectorEnv
from wing_mj.protocol import OUT

VECTOR_EPISODES, NATIVE_EPISODES = 2565, 285


def sync(device):
    if device=="cuda":
        torch.cuda.synchronize()


def policy_output(policy, x, mask, critic, rng):
    logits=policy.actor(x).masked_fill(~mask,-1.e9)
    logp=torch.log_softmax(logits,dim=-1)
    action=torch.multinomial(logp.exp(),1,generator=rng)
    value=policy.critic(torch.cat((x,critic),-1)).squeeze(-1)
    return action[:,0],logp.gather(1,action).squeeze(-1),value


def learn(policy, rows, next_value, generator):
    x,mask,critic,act,old,values,outputs,live=map(torch.stack,zip(*rows,strict=True))
    rewards,tau,reason=outputs[:,:,:3].unbind(-1)
    done=reason>0
    with torch.no_grad():
        adv=torch.zeros_like(values)
        last=torch.zeros_like(next_value)
        for k in reversed(range(len(rows))):
            future=next_value if k==len(rows)-1 else values[k+1]
            delta=rewards[k] + GAMMA**tau[k]*(~done[k])*future-values[k]
            last=(delta+((GAMMA*LAMBDA)**tau[k])*(~done[k])*last)*live[k]
            adv[k]=last
        target=(adv+values)[live]
        x,mask,critic,act,old,adv=[a[live] for a in (x,mask,critic,act,old,adv)]
        adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-5)
    for _ in range(4):
        order=torch.randperm(len(act),generator=generator,device=act.device)
        for i in order.split(4096):
            logits=policy.actor(x[i]).masked_fill(~mask[i],-1.e9)
            logp=torch.log_softmax(logits,dim=-1).gather(1,act[i,None])[:,0]
            ratio=(logp-old[i]).exp()
            score=torch.minimum(ratio*adv[i],ratio.clamp(.8,1.2)*adv[i]).mean()
            value=policy.critic(torch.cat((x[i],critic[i]),-1))[:,0]
            loss=-score+.5*(value-target[i]).square().mean()
            policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(),.5)
            policy.optimizer.step()
    return float(loss.detach())


def pretrain(args, out):
    from gate_b.learning.training_job import publish
    from wing_mj.train import load_checkpoint, model as fresh_model

    length=HISTORY_EXTENDED if args.history else HISTORY_N
    if args.warm:
        warm=json.loads((args.warm/"selected.json").read_bytes())["artifacts"]
        model=load_checkpoint(args.warm/warm["zip"],warm)
    else:
        model=fresh_model(args.seed,history_length=length)
    calibration=json.loads((OUT/"mujoco-physics.json").read_bytes())["independent_rolling"]
    gain=calibration["wing"]["effective_radius_mm"]/53.5
    env=VectorEnv(args.batch,seed=args.seed,device=args.device,threads=args.workers,gain=gain,history_length=length)
    if args.warm:
        model.policy.freeze_anchor()
    policy=model.policy.to(env.device)
    policy.optimizer=torch.optim.Adam((p for p in policy.parameters() if p.requires_grad), lr=3.e-4)
    active=env.idx < args.episodes
    assigned=min(args.batch,args.episodes)
    completed=0
    decisions=ticks=0
    counts=torch.zeros(5,device=env.device)
    x,mask,critic=env.observation()
    rows, curve = [], []
    engine_s=optimizer_s=0.
    sync(env.device)
    start=time.perf_counter()
    while completed<args.episodes:
        begin=time.perf_counter()
        with torch.no_grad():
            action,logp,val=policy_output(policy,x,mask,critic,env.generator)
        old_mode=env.state[:,8].clone() if args.history else None
        output=env.step(torch.where(active,action,-1))
        if args.history:
            output[:,0]-=SWITCH_COST*((env.state[:,8]!=old_mode)&active&(output[:,2]==0))
        rows.append((x,mask,critic,action,logp,val,output,active))
        ticks+=int(output[:,5].sum().item())
        decisions+=int(active.sum().item())
        done=output[:,2]>0
        end=int(done.sum().item())
        if end:
            counts+=torch.bincount(output[done,2].long(),minlength=5)
            completed+=end
            available=min(end,args.episodes-assigned)
            active=(active&~done)|(done&(torch.cumsum(done.long(),0)<=available))
            assigned+=available
        x,mask,critic=env.observation()
        sync(env.device)
        engine_s+=time.perf_counter()-begin
        if len(rows)==32 or completed==args.episodes:
            begin=time.perf_counter()
            with torch.no_grad():
                next_value=policy.critic(torch.cat((x,critic),-1)).squeeze(-1)
            loss=learn(policy,rows,next_value,env.generator)
            if not np.isfinite(loss):
                raise RuntimeError("nonfinite vector PPO objective")
            rows.clear()
            sync(env.device)
            optimizer_s+=time.perf_counter()-begin
            point=dict(completed=completed,macro_steps=decisions,physics_ticks=ticks,loss=loss,
                       successes=int(counts[1].item()),wall_s=time.perf_counter()-start)
            curve.append(point)
            print(json.dumps(point),flush=True)
    training_s=time.perf_counter()-start
    model.policy.to("cpu")
    for state in policy.optimizer.state.values():
        for key,value in state.items():
            if isinstance(value,torch.Tensor):
                state[key]=value.cpu()
    model.num_timesteps+=decisions
    artifacts=publish(model,out,"vector",args.seed)
    result=dict(device=env.device,batch=args.batch,episodes=completed,macro_steps=decisions,
                history_length=length,switch_cost=SWITCH_COST if args.history else 0.,warm=bool(args.warm),
                rolling_gain=gain,rolling_calibration=calibration["wing"],
                physics_ticks=ticks,simulated_seconds=ticks*.02,wall_s=training_s,
                rollout_s=engine_s,optimizer_s=optimizer_s,macro_steps_per_s=decisions/engine_s,
                end_to_end_macro_steps_per_s=decisions/training_s,termination_counts=counts.tolist(),
                artifacts=artifacts,curve=curve)
    (out/"vector.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


def fine_tune(args, out, vector):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from gate_b.learning.training_job import ppo_fit, publish
    from wing_mj.collect import write_json
    from wing_mj.protocol import freeze, seed_for
    from wing_mj.train import load_checkpoint, run, tasks, verify_artifacts

    art=vector["artifacts"]
    verify_artifacts(out,art)
    freeze(out/"native-plan.json",dict(episodes=args.native,seed=args.seed,history=args.history,
                                       vector_onnx_sha256=art["onnx_sha256"]))
    elapsed=resumed=0.
    reports=[]
    denominator=max(1, ((args.native-1)//20)*20)
    start=time.perf_counter()
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        for first in range(0,args.native,20):
            begin=time.perf_counter()
            end=min(first+20,args.native)
            progress=1.-first/denominator
            receipt=out/f"native-{end:03d}.json"
            if receipt.exists():
                previous=json.loads(receipt.read_bytes())
                if (previous["episodes"]!=end-first or previous["optimizer"]["progress"]!=progress
                        or previous.get("behavior_onnx_sha256",art["onnx_sha256"])!=art["onnx_sha256"]):
                    raise ValueError(f"saved native wave does not match its training plan: {receipt}")
                art=previous["artifacts"]
                verify_artifacts(out,art)
                reports.append(previous)
                elapsed+=previous["wall_s"]
                resumed+=previous["wall_s"]
                continue
            behavior=art["onnx_sha256"]
            jobs=tasks(out,args.seed,"M2","ppo",range(first,end),out/art["onnx"])
            for job in jobs:
                job["lean_ppo"]=True
                if args.history:
                    job["history_length"]=HISTORY_EXTENDED
            rollouts=time.perf_counter()
            rows=run(pool,jobs)
            rollout_s=time.perf_counter()-rollouts
            net=load_checkpoint(out/art["zip"],art)
            stats=ppo_fit(net,out,rows,end,args.native,seed_for("v2-native",args.seed,end),progress=progress)
            art=publish(net,out,f"native-{end:03d}",args.seed+end)
            wall=time.perf_counter()-begin
            elapsed+=wall
            reports.append(dict(episodes=end-first,steps=sum(r["steps"] for r in rows),
                                successes=sum(r["success"] for r in rows),worker_s=sum(r["wall_s"] for r in rows),
                                rollout_s=rollout_s,wall_s=wall,optimizer=stats,
                                behavior_onnx_sha256=behavior,artifacts=art))
            write_json(receipt,reports[-1])
            print(json.dumps(reports[-1]),flush=True)
    write_json(out/"native.json",dict(episodes=args.native,waves=reports,artifacts=art,
                                     wave_wall_s=elapsed,wall_s=resumed+time.perf_counter()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--warm",type=Path)
    parser.add_argument("--history",action="store_true",help="train from scratch with six public-history rows")
    parser.add_argument("--resume-native",action="store_true",help="continue an existing vector run in MuJoCo")
    parser.add_argument("--episodes",type=int,default=VECTOR_EPISODES)
    parser.add_argument("--native",type=int,default=NATIVE_EPISODES)
    parser.add_argument("--batch",type=int,default=2048,choices=(2048,4096))
    parser.add_argument("--workers",type=int,default=10,choices=(8,10,12))
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--seed",type=int,default=386761)
    args=parser.parse_args()
    if args.episodes<1 or not 0<=args.native<=NATIVE_EPISODES:
        parser.error("invalid episode budget")
    if args.warm and args.history:
        parser.error("history M2 starts from scratch")
    for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[var]="1"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    dest=args.output.resolve()
    if args.resume_native:
        vector=json.loads((dest/"vector.json").read_bytes())
        if vector.get("history_length",HISTORY_N)!=(HISTORY_EXTENDED if args.history else HISTORY_N):
            parser.error("history differs from vector checkpoint")
    else:
        dest.mkdir(parents=True,exist_ok=False)
        vector=pretrain(args,dest)
    if args.native:
        fine_tune(args,dest,vector)
