"""Score a saved discrete policy on a fixed seed list with MaskableEvalCallback."""
import argparse
from functools import partial
import json
import hashlib
from pathlib import Path

import gymnasium as gym
import numpy as np
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv

from .run import world
from .deployment import JailedActor
from .smdp_ppo import TimedMaskablePPO


class HeldOut(gym.Wrapper):
    def __init__(self, env, seeds):
        super().__init__(env)
        self.seeds = list(seeds)
        self.index = 0
        self.ledger = []

    def reset(self, *, seed=None, options=None):
        self.counted = self.index < len(self.seeds)
        seed = self.seeds[min(self.index,len(self.seeds)-1)]
        self.index += 1
        self.reward_sum = 0.
        self.duration = 0.
        self.decisions = 0
        self.eval_seed = seed
        return self.env.reset(seed=seed,options=options)

    def action_masks(self):
        return self.env.action_masks()

    def step(self, action):
        obs,reward,term,trunc,info = self.env.step(action)
        self.reward_sum += float(reward)
        self.duration += float(info["tau_s"])
        self.decisions += 1
        if (term or trunc) and self.counted:
            self.ledger.append(dict(seed=self.eval_seed,reason=info.get("reason"),decisions=self.decisions,
                                    return_sum=self.reward_sum,sim_s=self.duration,physics=info.get("physics")))
        return obs,reward,term,trunc,info

    def results(self):
        return self.ledger


def test_slot(factory,index,angle,seeds,variant):
    env = world(factory,index,seeds[0],angle,variant)
    env.training = False
    return HeldOut(env,seeds)


def test_checkpoint(checkpoint, factory, seeds, angle, variant, onnx=None):
    if len(set(seeds)) != len(seeds) or len(seeds)<3:
        raise ValueError("evaluation requires at least three distinct held-out seeds")
    # SB3's evaluate_policy assigns fixed quotas before observing outcomes.
    quotas = [(len(seeds)+i)//3 for i in range(3)]
    cuts = np.cumsum([0,*quotas])
    env = SubprocVecEnv([partial(test_slot,factory,i,angle,seeds[cuts[i]:cuts[i+1]],variant)
                         for i in range(3)],start_method="spawn")
    try:
        model = TimedMaskablePPO.load(str(checkpoint),env=env,device="cpu")
        model.set_logger(configure(format_strings=[]))
        graph=Path(onnx or Path(checkpoint).with_suffix(".onnx"))
        with JailedActor(graph) as deployment:
            # Evaluation owns the SB3 callback; the resident actor receives only its two public inputs.
            def predict(observation,state=None,episode_start=None,deterministic=True,action_masks=None):
                if action_masks is None or not deterministic:
                    raise ValueError("deployment evaluation requires deterministic masked inference")
                actions=[deployment.act(o,m) for o,m in zip(observation["actor"],np.asarray(action_masks,dtype=bool))]
                return np.asarray(actions,dtype=np.int64),state
            model.predict=predict
            callback = MaskableEvalCallback(env,n_eval_episodes=len(seeds),eval_freq=1,verbose=0,
                                            warn=False,deterministic=True)
            callback.init_callback(model)
            callback.on_step()
        rows = [r for worker in env.env_method("results") for r in worker]
        if sorted(r["seed"] for r in rows) != sorted(seeds):
            raise RuntimeError("evaluation lost or duplicated a held-out seed")
        mean=float(np.mean([r["return_sum"] for r in rows]))
        np.testing.assert_allclose(mean,callback.last_mean_reward,rtol=1e-5,atol=1e-5)
        return dict(variant=variant,angle=angle,mean_return=mean,episodes=rows,
                    deployment_graph_sha256=hashlib.sha256(graph.read_bytes()).hexdigest())
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--onnx",type=Path,help="isolated deployment graph, defaults to checkpoint basename.onnx")
    p.add_argument("--seeds",nargs="+",type=int,required=True)
    p.add_argument("--angle",type=int,choices=[-30,-40],default=-30)
    p.add_argument("--variant",choices=["primary","no-warmstart","no-mask","no-steering"],default="primary")
    p.add_argument("--factory",default="gate_b.worker:make_env")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error("evaluation destination already exists")
    result=test_checkpoint(a.checkpoint,a.factory,a.seeds,a.angle,a.variant,a.onnx)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
