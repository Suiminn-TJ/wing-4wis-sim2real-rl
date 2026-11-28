"""SB3 worker entry. Fixed waves use explicit Gym reset and never advance unassigned slots."""
import fcntl
import importlib
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from gate_b.actions import action_mask
from gate_b.observations import SLICES
from gate_b.reward import potential
from .episode_store import append, atomic_json, seal, sha
from .smdp_ppo import TimedMaskablePPO


def resolve(symbol):
    module, name = symbol.split(":")
    return getattr(importlib.import_module(module),name)


class TrainingSlot(gym.Env):
    def __init__(self,slot,out,variant,calibration,expert_loader,factory="gate_b.worker:make_env",*,calibration_sha=None,audit_demo=False):
        self.slot, self.out, self.variant = slot, Path(out), variant
        self.calibration, self.expert_loader, self.factory = calibration, expert_loader, factory
        self.calibration_sha = calibration_sha or sha(calibration)
        self.audit_demo = audit_demo
        self.env = self.expert = self.model = self.cached_sha = None
        self.action_space = gym.spaces.Discrete(7)
        self.observation_space = gym.spaces.Dict({k:gym.spaces.Box(-1,1,(n,),dtype=np.float32)
                                                   for k,n in (("actor",100),("critic",4))})
        torch.set_num_threads(1)

    def reset(self,**kwargs):
        raise RuntimeError("registered training requires a fixed episode assignment")

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None

    def init(self,snapshot,weights):
        if self.expert is None:
            if sha(self.calibration)!=self.calibration_sha:
                raise ValueError("worker B4 manifest differs from the registered calibration")
            self.expert = resolve(self.expert_loader)(self.calibration)
            if sha(self.calibration)!=self.calibration_sha:
                raise ValueError("B4 manifest changed during loading")
        if self.cached_sha!=weights:
            if sha(snapshot)!=weights:
                raise ValueError("worker behavior weights differ from registered hash")
            self.model=TimedMaskablePPO.load(str(snapshot),device="cpu")
            self.model.policy.set_training_mode(False)
            self.cached_sha=weights
        if self.env is None:
            self.env=resolve(self.factory)(slot=self.slot,angle=-30,seed=None,run_root=self.out/"engines",
                           training=True,use_mask=self.variant!="no-mask",observe_steering=self.variant!="no-steering")

    def collect_wave(self,assignments,snapshot,weights):
        # Return a framed error; letting an exception escape the SubprocVecEnv loop
        # kills the worker and can prevent the other two from sealing their terminals.
        spec=assignments[self.slot]
        base=self.out/"episodes"/f'{spec["id"]:05d}'
        base.mkdir(parents=True,exist_ok=True)
        try:
            # A coordinator can be killed while a worker is still sealing its native
            # terminal. A replacement must not launch the same physical assignment.
            with (base/"collect.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                return self._collect_episode(base,spec,snapshot,weights)
        except Exception as err:
            return dict(ok=False,assignment=spec,error=f"{type(err).__name__}: {err}")

    def _collect_episode(self,base,spec,snapshot,weights):
        attempts=sorted(base.glob("attempt-*"))
        if attempts:
            row=seal(base,attempts[-1],spec,weights)
            if row is not None:
                return dict(ok=True,terminal=row)
        for number in range(len(attempts)+1,len(attempts)+3):
            path=base/f"attempt-{number:04d}"
            path.mkdir()
            try:
                self.init(snapshot,weights)
                return dict(ok=True,terminal=self.run_episode(base,path,spec,weights))
            except Exception as err:
                atomic_json(path/"error.json",dict(kind=type(err).__name__,detail=str(err),assignment=spec))
                self.close()
                row=seal(base,path,spec,weights)
                if row is not None:
                    return dict(ok=True,terminal=row)
                if not isinstance(err,(EOFError,BrokenPipeError,TimeoutError,ConnectionError)) or number==len(attempts)+2:
                    return dict(ok=False,assignment=spec,attempt=str(path),error=f"{type(err).__name__}: {err}")

    def run_episode(self,base,path,spec,weights):
        if spec["slot"]!=self.slot or spec["angle"]!=-30:
            raise ValueError("wrong route or simulator slot assignment")
        env=self.env
        obs,info=env.reset(seed=spec["scene_seed"],options={"layout":spec["layout"]})
        native=self.factory=="gate_b.worker:make_env"
        header=dict(assignment=spec,behavior_sha256=weights,source="gazebo" if native else "synthetic_fixture")
        if native:
            epoch=env.packet["generation"]
            header.update(generation=epoch,terminal_path=str(env.driver.out/f"terminal-{int(epoch[1])}.json"))
            if info["seed"]!=spec["scene_seed"]:
                raise RuntimeError("actual reset seed differs from fixed assignment")
        atomic_json(path/"reset.json",header)
        rng=np.random.default_rng(spec["policy_seed"])
        torch.manual_seed(spec["policy_seed"])
        n=0
        with (path/"actions.jsonl").open("xb") as journal:
            while True:
                actor=np.asarray(obs["actor"],dtype=np.float32)
                bits=env.action_masks()
                hard=(action_mask(env.packet["public"],env.packet.get("pivot_options"))
                      if native else env.physical_mask())
                if self.variant=="no-steering" and any(np.any(actor[s]) for s in
                        [slice(0,8),*(slice(52+h*16,56+h*16) for h in range(3))]):
                    raise ValueError("steering ablation still exposes a steering feature")
                if self.variant=="no-mask":
                    if not bits.all():
                        raise ValueError("no-mask actor received a restricted mask")
                elif not np.array_equal(bits,hard):
                    raise ValueError("masked actor did not receive the hard-safety mask")
                bc=spec["stage"]!="ppo"
                guided=(rng.random()<spec["mix"] if bc else
                        n<spec["prefix"] and actor[SLICES["phase"]]==0)
                label=int(self.expert(actor.copy(),hard.copy())) if bc or guided else -1
                if (bc or guided) and (not 0<=label<7 or not hard[label]):
                    raise ValueError("expert proposed a physically masked action")
                if guided:
                    action=label
                else:
                    with torch.inference_mode():
                        law=self.model.policy.get_distribution(torch.as_tensor(actor)[None],action_masks=bits[None])
                        action=int(law.get_actions(deterministic=bc).item())
                expected=action if hard[action] else (6 if hard[6] else 5)
                req=dict(kind="request",actor=actor.tolist(),critic=obs["critic"].tolist(),mask=bits.tolist(),
                         hard_mask=hard.tolist(),action=action,label=label,teacher=bool(guided),executed_action=expected)
                if native:
                    old=env.packet
                    if self.audit_demo and spec["id"]<3 and spec["stage"]=="bc":
                        req["pivot_options"]=old["pivot_options"]
                    req.update(time=old["public"]["t"],collected_p1=env.collected_p1,
                               potential=potential(old["score"]["remaining_m"],old["score"]["heading_error_rad"]))
                append(journal,req)
                obs,reward,term,trunc,info=env.step(action)
                reason=info["reason"]
                if trunc or term != (reason is not None) or info["executed_action"]!=expected:
                    raise ValueError("truncation, terminal or physical shield disagreement")
                detail=({"actual_pivot":env.packet["public"]["pivot"]} if self.audit_demo and native
                        and spec["id"]<3 and spec["stage"]=="bc" else {})
                append(journal,dict(**detail,kind="response",reward=float(reward),tau_s=float(info["tau_s"]),
                                    reason=reason,physics=info.get("physics",{}),executed_action=expected,
                                    shield_intervention=bool(info["shield_intervention"]),
                                    reward_terms=info.get("reward_terms",{})))
                n+=1
                if term:
                    break
        row=seal(base,path,spec,weights)
        if row is None:
            raise RuntimeError("completed episode has no durable record")
        return row
