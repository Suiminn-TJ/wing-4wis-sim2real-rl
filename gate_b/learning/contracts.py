"""Short learning-interface checks on an explicit synthetic plant; no Gazebo training."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from .evaluate import test_checkpoint
from stable_baselines3.common.vec_env import SubprocVecEnv

from .export import export_actor
from .imitation import collect_dagger, fit_bc, masked_bc_loss
from .policy import LegalActions
from .smdp_ppo import TimedMaskablePPO


class ClockFixture(gym.Env):
    def __init__(self, slot):
        self.slot=slot
        self.action_space=spaces.Discrete(7)
        self.observation_space=spaces.Dict({
            "actor":spaces.Box(-1.,1.,(100,),dtype=np.float32),
            "critic":spaces.Box(-1.,1.,(4,),dtype=np.float32)})
        self.n=0

    def obs(self):
        public=np.zeros(100,dtype=np.float32)
        public[self.slot]=1
        public[10]=self.n/5
        public[27]=int(self.n>=2)
        return {"actor":public,"critic":np.full(4,.2*(self.slot+1),dtype=np.float32)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.n=0
        return self.obs(),{}

    def action_masks(self):
        legal=np.ones(7,dtype=bool)
        legal[(self.n+self.slot)%7]=False
        return legal

    def expert_action(self):
        return int(np.flatnonzero(self.action_masks())[0])

    def step(self, action):
        assert self.action_masks()[action]
        self.n+=1
        done=self.n==4
        tau=(.2,1.5,3.)[self.slot]
        return self.obs(),(-20. if done else -tau),done,False,{"tau_s":tau,"reason":"timeout" if done else None}

    def pid(self):
        return os.getpid()


def fixture_factory(slot, angle, seed):
    return ClockFixture(slot)


def vec():
    # Single-threaded CPU-only workers; the real application owns independent Gazebo slots.
    return SubprocVecEnv([lambda i=i:ClockFixture(i) for i in range(3)],start_method="fork")


def check(dest):
    torch.set_num_threads(1)
    torch.manual_seed(1701)
    rng=np.random.default_rng(1701)
    dest.mkdir(parents=True,exist_ok=True)
    evidence={"fixture":"synthetic protocol only; 3 CPU subprocesses; no navigation or physical claims"}
    with tempfile.TemporaryDirectory() as work:
        train=vec()
        try:
            pids=train.env_method("pid")
            model=TimedMaskablePPO(env=train,n_steps=8,batch_size=6,n_epochs=2,start_horizon=2,
                                   device="cpu",seed=1701,anchor_beta=.1)
            policy=model.policy
            labels=lambda row,mask:int(np.flatnonzero(mask)[0])
            demonstrations=collect_dagger(train,policy,labels,episodes=3,mixing=1.,seed=17)
            bc=fit_bc(policy,demonstrations,epochs=2,batch_size=8)
            aggregated=collect_dagger(train,policy,labels,episodes=3,mixing=0.,seed=18)
            losses=fit_bc(policy,demonstrations+aggregated,epochs=2,batch_size=8)
            policy.freeze_anchor()
            public=torch.tensor(rng.normal(0,.2,(32,100)),dtype=torch.float32)
            masks=rng.random((32,7))>.5
            masks[:,0]=True
            masks[0]=False
            masks[0,3]=True
            priv_a=torch.zeros((32,4))
            priv_b=torch.ones((32,4))
            logits=policy.actor(public).detach().requires_grad_(True)
            law=LegalActions(logits,masks)
            labels_tensor=torch.tensor(np.argmax(masks,axis=1))
            (-law.log_prob(labels_tensor).mean()-.01*law.entropy().mean()).backward()
            assert (logits.grad[~torch.as_tensor(masks)]==0).all()
            assert torch.isneginf(law.distribution.logits[~torch.as_tensor(masks)]).all()
            assert (law.distribution.probs[~torch.as_tensor(masks)]==0).all()
            assert torch.isfinite(logits.grad).all()
            try:
                LegalActions(logits,torch.zeros_like(logits,dtype=torch.bool))
            except ValueError:
                pass
            else:
                raise AssertionError("empty legal set silently accepted")
            try:
                invalid=labels_tensor.clone()
                invalid[0]=0
                masked_bc_loss(policy,public,masks,invalid,torch.ones(7))
            except ValueError:
                pass
            else:
                raise AssertionError("illegal demonstration label accepted")
            a,b=({"actor":public,"critic":p} for p in (priv_a,priv_b))
            with torch.no_grad():
                prob_a=policy.get_distribution(a,masks).distribution.probs
                prob_b=policy.get_distribution(b,masks).distribution.probs
                assert torch.equal(prob_a,prob_b)
                value_gap=float((policy.predict_values(a)-policy.predict_values(b)).abs().max())
                assert value_gap>1e-5
                single,_=policy.predict({k:v[0].numpy() for k,v in a.items()},action_masks=masks[0],deterministic=True)
                assert single.item()==3
            # One whole collection keeps the expert prefix, so test its exclusion before PPO updates.
            model.learn(total_timesteps=24)
            buf=model.rollout_buffer
            excluded=int((~buf.learner).sum())
            samples=sum(len(sample.actions) for sample in buf.get(5))
            assert len(set(pids))==3 and excluded==12 and samples==12
            assert set(np.round(buf.durations.flatten(),2))=={.2,1.5,3.}
            assert np.all(buf.next_values[buf.terminated]==0)
            assert np.array_equal(buf.terminated,buf.episode_ends) and buf.terminated.sum()==6
            # Exercise nonzero KL regularization and the annealing path for two rollouts.
            anchor_before=[w.detach().clone() for w in policy.anchor.parameters()]
            model.learn(total_timesteps=48,reset_num_timesteps=True)
            assert all(torch.equal(v,w) for v,w in zip(anchor_before,policy.anchor.parameters()))
            budget=model.learn_episodes(4)
            assert budget["episodes"]==4 and budget["steps"]==16 and budget["unallocated_peer_steps"]==8
            # Only four episodes contribute, including the last partial vector rollout.
            assert budget["allocated_learner_steps"]+budget["expert_prefix"]==16
            model.save(str(Path(work)/"m2"))
            reload=TimedMaskablePPO.load(str(Path(work)/"m2.zip"),device="cpu")
            assert torch.equal(policy.actor(public),reload.policy.actor(public))
            evidence.update(workers=len(set(pids)),worker_pids=pids,bc_rows=len(demonstrations),
                dagger_rows=len(aggregated),bc_loss_last=bc[-1],dagger_loss_last=losses[-1],
                exact_zero_invalid_gradient=True,exact_logit_infinity=True,invalid_label_rejected=True,
                critic_perturbation_actor_max_diff=0.,critic_value_max_diff=value_gap,
                synthetic_policy_steps_before_quota=72,exact_episode_quota=budget,verified_prefix_excluded=excluded,eligible_minibatch_steps=samples,
                terminal_bootstraps_zero=True,save_load_exact=True)
            evidence["onnx"]=export_actor(policy,dest/"contract-actor.onnx",public.numpy(),masks)
        finally:
            train.close()
        # Release training slots before creating the masked evaluation environment.
        ev=test_checkpoint(Path(work)/"m2.zip","gate_b.learning.contracts:fixture_factory",
                           [80001,80002,80003,80004],-30,"primary",dest/"contract-actor.onnx")
        evidence["maskable_evaluation"]=dict(episodes=len(ev["episodes"]),mean_return=ev["mean_return"],
                                              seeds=[r["seed"] for r in ev["episodes"]],
                                              jailed_onnx_sha256=ev["deployment_graph_sha256"])
    (dest/"contracts.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print(json.dumps(evidence))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("evidence/gate-b/learning"))
    check(p.parse_args().out)
