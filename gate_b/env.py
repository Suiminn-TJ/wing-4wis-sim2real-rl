"""Event-level Gym interface. The driver owns physics, safety scoring and simulation time."""
from copy import deepcopy
import math
from typing import Protocol

import gymnasium as gym
import numpy as np

from gate_h16.receipt import canonical_reason

from .actions import action_mask, pivot_and_margin
from .observations import FRAME_N, HISTORY_N, HISTORY_EXTENDED, History, critic, require_ready
from .reward import GAMMA, LOCAL_LIMIT_S, ROUTE_LIMIT_S, TERMINAL_BONUS, potential, transition_reward


class MacroDriver(Protocol):
    def reset(self, seed: int, options: dict) -> dict: ...
    def advance(self, action: int, pivot: tuple, deadline: float) -> dict: ...
    def close(self): ...


class GateBEnv(gym.Env):
    """Gym broker; the deployable actor receives only obs['actor'] and action_masks()."""
    metadata={"render_modes":[]}

    def __init__(self,driver: MacroDriver,*,training=True,limit_s=None,
                 use_mask=True,observe_steering=True,fixed_action=None,history_length=HISTORY_N):
        super().__init__()
        if limit_s is not None and (not math.isfinite(limit_s) or limit_s<=0):
            raise ValueError("invalid episode limit")
        self.driver=driver
        self.training=training
        self.automatic_limit=limit_s is None
        self.limit_s=ROUTE_LIMIT_S if self.automatic_limit else float(limit_s)
        self.fixed_action=fixed_action
        self.use_mask=use_mask
        self.observe_steering=observe_steering
        if history_length not in (HISTORY_N,HISTORY_EXTENDED):
            raise ValueError("unsupported public history length")
        self.history_length=history_length
        self.action_space=gym.spaces.Discrete(7)
        self.observation_space=gym.spaces.Dict({
            "actor":gym.spaces.Box(-1.,1.,(FRAME_N+16*history_length,),dtype=np.float32),
            "critic":gym.spaces.Box(-1.,1.,(4,),dtype=np.float32)})
        self.packet=None
        self.done=True

    def _obs(self):
        p=self.packet
        onboard=self.history.actor(p["public"],max(0.,self.deadline-p["public"]["t"]),self.limit_s)
        if not self.observe_steering:
            onboard[:8]=0.
            for h in range(self.history_length):
                onboard[52+16*h:56+16*h]=0.
        extra=critic(p["critic"]) if self.training else np.zeros(4,dtype=np.float32)
        return {"actor":onboard,"critic":extra}

    def _verify_map_options(self,packet):
        if not getattr(self.driver,"requires_sweep_options",False):
            return
        choices=packet.get("pivot_options")
        if not isinstance(choices,dict) or set(choices)!={"3","4"}:
            raise RuntimeError("simulator did not return both public pivot sweep results")
        for q in choices.values():
            if (type(q.get("authorized")) is not bool or not math.isfinite(q["margin_m"])
                    or len(q["pivot"])!=2 or any(axis not in (-1,0,1) for axis in q["pivot"])
                    or q["authorized"] and not q["detail"]["observable"]):
                raise RuntimeError("invalid public swept-footprint evidence")

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.done=True
        env_seed=int(self.np_random.integers(2**31-1)) if seed is None else int(seed)
        opts=dict(options or {})
        if self.training and opts.get("independent_exam"):
            raise ValueError("the private examiner is evaluation-only")
        if self.automatic_limit:
            local=opts.get("diagnostic_p4",False) or opts.get("diagnostic_p5",False)
            self.limit_s=LOCAL_LIMIT_S if local else ROUTE_LIMIT_S
        p=self.driver.reset(env_seed,opts)
        self._verify_map_options(p)
        now=float(p["public"]["t"])
        require_ready(p["ready"],now)
        if p["generation"]!=p["ready"]["generation"] or p["score"]["outcome"] is not None:
            raise ValueError("reset did not return a live packet for this epoch")
        self.packet=p
        self.start=now
        self.deadline=now+self.limit_s
        self.history=History(self.history_length)
        self.collected_p1=False
        self.done=False
        return self._obs(),{"seed":env_seed,"sim_start_s":now}

    def physical_mask(self):
        mask = action_mask(self.packet["public"],self.packet.get("pivot_options"),fixed_action=self.fixed_action)
        compatible = self.packet.get("fast_compatible")
        if compatible is not None:
            # Preserve a legal way out whenever the certified fast option is
            # unavailable, including fixed-mode controllers used as controls.
            trimmed = mask & np.asarray(compatible,dtype=bool)
            if trimmed.any():
                return trimmed
        return mask

    def action_masks(self):
        if self.packet is None:
            raise RuntimeError("reset before mask lookup")
        if self.done:
            return np.zeros(7,dtype=bool)
        if not self.use_mask:
            return np.ones(7,dtype=bool)
        return self.physical_mask()

    def resolve_action(self, action):
        legal = self.physical_mask()
        if legal[action]:
            return action
        if self.use_mask:
            raise ValueError(f"masked action {action}")
        # The mask ablation still uses the physical deployment shield.
        return next(i for i in (6, 5, 0, 1, 2, 3, 4) if legal[i])

    def step(self,action):
        if self.done:
            raise RuntimeError("reset before the next transition")
        if not self.action_space.contains(action):
            raise ValueError(f"unknown action {action!r}")
        action=int(action)
        old=self.packet
        onboard=old["public"]
        options=old.get("pivot_options")
        requested=action
        action=self.resolve_action(action)
        pivot=pivot_and_margin(onboard,action,options)[0] if action in (3,4) else (0,0)
        p=self.driver.advance(action,pivot,self.deadline)
        self._verify_map_options(p)
        now=float(p["public"]["t"])
        tau=now-float(onboard["t"])
        if p["generation"]!=old["generation"] or not 0<tau<=self.limit_s+1e-8 or now>self.deadline+1e-8:
            raise ValueError("new epoch, invalid duration or physics crossed the hard deadline")
        score=p["score"]
        reason=canonical_reason(score["outcome"])
        if reason is not None and reason not in TERMINAL_BONUS:
            raise ValueError(f"unknown driver outcome {reason!r}")
        if reason=="timeout" and now<self.deadline-1e-8:
            raise ValueError("early wall-clock timeout cannot be scored as mission timeout")
        if now>=self.deadline-1e-8 and reason is None:
            reason="timeout"
        stage_first=bool(score["p1_reached"]) and not self.collected_p1
        before=old["score"]
        value0=potential(before["remaining_m"],before["heading_error_rad"])
        value1=potential(score["remaining_m"],score["heading_error_rad"])
        r,parts=transition_reward(tau,value0,value1,score["min_clearance_m"],stage_first,reason)
        self.collected_p1 |= stage_first
        self.history.append(onboard,p["public"],action,tau,self.limit_s)
        self.packet=p
        self.done=reason is not None
        info={"tau_s":tau,"discount":GAMMA**tau,"elapsed_s":now-self.start,
              "reason":reason,"reward_terms":parts,"requested_action":requested,
              "executed_action":action,"shield_intervention":requested!=action}
        if "metrics" in p:
            info["physics"]=deepcopy(p["metrics"])
        return self._obs(),r,self.done,False,info

    def close(self):
        self.driver.close()
