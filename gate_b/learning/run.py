"""Run a single registered training seed in three Gazebo worlds after the joint release."""
import argparse
from functools import partial
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.vec_env import SubprocVecEnv

from .export import export_actor
from .imitation import collect_dagger, fit_bc
from .smdp_ppo import TimedMaskablePPO


def resolve(symbol):
    module,name=symbol.split(":")
    return getattr(importlib.import_module(module),name)


def world(factory,slot,seed,angle,variant):
    env=resolve(factory)(slot=slot,angle=angle,seed=seed)
    env.use_mask = variant != "no-mask"
    env.observe_steering = variant != "no-steering"
    return env


def save_actor(model,output,name,public,masks):
    model.save(str(output/(name+".zip")))
    return export_actor(model.policy,output/(name+".onnx"),public,masks)


def save_examples(path, rows):
    public,masks,labels=map(np.stack,zip(*rows))
    np.savez_compressed(path,public=public.astype(np.float32),masks=masks.astype(bool),
                        expert_action=labels.astype(np.int8))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("method",choices=["b5","m2"])
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--expert",required=True,help="public three-step calibrated B4 callable, module:name")
    ap.add_argument("--factory",default="gate_b.worker:make_env")
    ap.add_argument("--variant",choices=["primary","no-steering","no-mask","no-warmstart"],default="primary")
    ap.add_argument("--warm",type=Path,help="same seed and observation-variant B5 directory")
    ap.add_argument("--angle",choices=[-30,-40],type=int,default=-30)
    ap.add_argument("--release",type=Path,default=Path("evidence/gate-b/release.json"))
    ap.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=ap.parse_args()
    if not args.release.is_file():
        ap.exit(2,"Long training is locked: no joint physical and P0 release record.\n")
    admission=json.loads(args.release.read_text())
    if admission.get("physical_pass") is not True or admission.get("p0_pass") is not True:
        raise RuntimeError("physical support and all five P0 checks must be released before long training")
    if args.variant=="no-warmstart" and args.method=="b5":
        ap.error("no-warmstart selects the M2 ablation")
    pretrained=args.method=="m2" and args.variant!="no-warmstart"
    if pretrained:
        if args.warm is None:ap.error("M2 needs the matched B5 warm snapshot")
        metadata=json.loads((args.warm/"training.json").read_text())
        if (metadata["method"],metadata["seed"],metadata["variant"],metadata["angle"])!=("b5",args.seed,args.variant,args.angle):
            raise ValueError("B5 warm-start seed, input treatment and route must match")
    expert=resolve(args.expert)
    args.out.mkdir(parents=True,exist_ok=False)
    env=SubprocVecEnv([partial(world,args.factory,i,args.seed+i,args.angle,args.variant) for i in range(3)],
                      start_method="spawn")
    try:
        torch.set_num_threads(1)
        env.seed(args.seed)
        model=TimedMaskablePPO(env=env,expert=expert,
                               start_horizon=6 if args.method=="m2" else 0,anchor_beta=.1 if args.method=="m2" else 0.,
                               n_steps=64,batch_size=64,n_epochs=4,gamma=.99,gae_lambda=.95,
                               device=args.device,seed=args.seed)
        meta=dict(method=args.method,seed=args.seed,variant=args.variant,angle=args.angle)
        sample=np.random.default_rng(args.seed).uniform(-1,1,(64,100)).astype("float32")
        mask=np.array([[bool((bits>>i)&1) for i in range(7)] for bits in range(1,65)])
        if args.method=="b5":
            first={}
            data=collect_dagger(env,model.policy,expert,episodes=50,mixing=1.,seed=args.seed,ledger=first)
            meta["round_ledgers"]=[first]
            save_examples(args.out/"labels-round-0.npz",data)
            fit_bc(model.policy,data,epochs=12,seed=args.seed)
            meta["offline_BC"]=save_actor(model,args.out,"bc",sample,mask)
            meta["examples_by_round"]=[len(data)]
            for i,mix in enumerate((.75,.5,.25,0.)):
                ledger={}
                extra=collect_dagger(env,model.policy,expert,episodes=50,mixing=mix,seed=args.seed+i+1,ledger=ledger)
                meta["round_ledgers"].append(ledger)
                save_examples(args.out/f"labels-round-{i+1}.npz",extra)
                data.extend(extra)
                fit_bc(model.policy,data,epochs=4,seed=args.seed+i+1)
                meta["examples_by_round"].append(len(extra))
            meta["episodes"]=250
            meta["DAgger"]=save_actor(model,args.out,"dagger",sample,mask)
        else:
            if pretrained:
                warm=TimedMaskablePPO.load(str(args.warm/"dagger.zip"),device=args.device)
                model.policy.actor.load_state_dict(warm.policy.actor.state_dict())
            model.policy.freeze_anchor()
            meta["anchor"]="matched B5 actor" if pretrained else "seeded random actor (no warm-start ablation)"
            meta["budget"]=model.learn_episodes(1000)
            meta["M2"]=save_actor(model,args.out,"m2",sample,mask)
        (args.out/"training.json").write_text(json.dumps(meta,indent=2)+"\n")
    finally:
        env.close()


if __name__=="__main__":
    main()
