"""Deployable masked planners and digest-checked model loading. No ROS or reward imports."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math
import os
import numpy as np

from ..native import ROOT
from .fsm import Hysteresis, goal, inputs
from .model import DT, FEATURES, GAMMA, estimate_time, one_option, option, progress_phi, project

METHODS=("B3","B4","B4-2","M1","M1-no-residual")
RUNTIME=("build/gate-b/libgate_allocator.so","vendor/chassis_sdk/config/chassis.rk3588.yaml")
PUBLIC_SOURCE=("gate_b/planning/__init__.py","gate_b/planning/policy.py","gate_b/planning/model.py",
               "gate_b/planning/fsm.py","gate_b/actions.py","gate_b/native.py","gate_b/observations.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def small_net(params, key, features):
    hidden=np.maximum(0.,params[key+"_w0"]@features+params[key+"_b0"])
    return float((params[key+"_w1"]@hidden+params[key+"_b1"]).item())


def residual_input(x, a):
    # History contains measured steering/RPM changes, prior actions and actual tau.
    return np.concatenate((x[:12],x[19:22],x[52:],np.eye(7,dtype=np.float32)[a]))


def servo_time(error, tolerance, cap, gain):
    """Time to tolerance under the same capped proportional approach law."""
    if error<=tolerance:
        return 0.
    knee=cap/gain
    cruise=max(0.,error-max(tolerance,knee))/cap
    approach=math.log(max(1.,min(error,knee)/tolerance))/gain
    return cruise+approach


def local_cost(x, timing):
    dx,dy,e=goal(x)
    bearing=int(round(math.atan2(dy,dx)/(math.pi/4)))%8
    unknown=x[43+bearing]<=0
    speed=.08 if unknown else (.16 if x[27]<.5 else .22)
    yaw=.12 if unknown else .30
    move=servo_time(math.hypot(dx,dy),.023,speed,.85)
    turn=servo_time(abs(e),math.radians(1.5 if x[27]<.5 else 3.),yaw,1.6)
    # Roll out the public omni finishing policy at the leaf. Delaying movement
    # in repeated instant options must not erase the unavoidable steering/setup.
    finish=one_option(x,5,(0,0))
    setup=float(finish.physical[[0,2,3,4,5]]@timing[[0,2,3,4,5]])
    return setup+max(move,turn)


class Planner:
    def __init__(self, method, coefficients, network=None):
        self.method=method
        self.coefficients=np.asarray(coefficients,dtype=float)
        if self.coefficients.shape!=(len(FEATURES),) or not np.isfinite(self.coefficients).all() or (self.coefficients<0).any():
            raise ValueError("invalid calibrated nonnegative timing coefficients")
        self.network=network
        self.depth=3 if method=="B4" else 2

    def reset(self):
        pass

    def terminal_value(self,x):
        if self.network is None:
            return -local_cost(x,self.coefficients)
        return 20.*small_net(self.network,"value",x)

    def act(self,public,mask):
        x,m=inputs(public,mask)
        # (state, predicted mask, accumulated reward, compound discount, actions, leaf)
        beam=[(x,m,0.,1.,(),False)]
        for _ in range(self.depth):
            children=[]
            for parent,legal,score,discount,path,leaf in beam:
                if leaf:
                    children.append((parent,legal,score,discount,path,True))
                    continue
                for a in np.flatnonzero(legal):
                    a=int(a)
                    q=option(parent,a)
                    tau=estimate_time(q,self.coefficients)
                    if self.method=="M1":
                        lower=min(q.remaining,max(DT,q.physical[[0,3,6,7]].sum()))
                        tau=float(np.clip(tau+small_net(self.network,"residual",residual_input(parent,a)),lower,q.remaining))
                    nxt,m1=project(parent,legal,q,tau)
                    disc=GAMMA**tau
                    dx,dy,_=goal(parent)
                    d1,d2,_=goal(nxt)
                    # Stop the preview at an observed waypoint. Later route geometry
                    # and fresh scan/tag results must come from a real observation.
                    waypoint=(parent[27]>.5 and math.hypot(dx,dy)>.03 and
                              math.hypot(d1,d2)>math.hypot(dx,dy)+.05)
                    timed_out=q.remaining<=tau+1.e-8
                    horizon=q.terminal_exit or timed_out
                    stage_edge=bool(q.physical[6]>=.5 and parent[27]<.5)
                    reward=-tau
                    if self.network is not None:
                        reward += disc*(0. if horizon else progress_phi(nxt))-progress_phi(parent)
                        if stage_edge:
                            reward +=15.
                        if horizon:
                            # A high-angle exit has censored protective aborts in QA.
                            # Only award theoretical success for already-centred,
                            # stationary wheels; a deadline always wins a tie.
                            centered=abs(parent[:4]).max() <= .01 and parent[19]>.5
                            reward += -20. if timed_out else (40. if centered else 0.)
                    # Directional public clearance evidence only; zero is unknown.
                    vx,vy,w,px,py=q.motion
                    sx,sy=vx+w*py,vy-w*px
                    if sx or sy:
                        direction=int(round(math.atan2(sy,sx)/(math.pi/4)))%8
                        gap=float(parent[43+direction])*5
                        if gap>0:
                            reward-=1000.*max(0.,.05-gap+math.hypot(sx,sy)*min(tau,q.physical[1]))**2
                    new_discount=0. if horizon else discount*disc
                    children.append((nxt,m1,score+discount*reward,new_discount,path+(a,),horizon or stage_edge or waypoint))
            children.sort(key=lambda item:(-(item[2]+item[3]*self.terminal_value(item[0])),item[4]))
            # B4 ablation retains identical width; M1 enumerates both complete levels.
            beam=children if self.method.startswith("M1") else children[:3]
        return int(beam[0][4][0])


def load_policy(manifest_path):
    file=Path(manifest_path)
    meta=json.loads(file.read_text())
    method=meta["method"]
    if method not in METHODS or meta.get("abi")!="public100-mask7" or (meta["train_seed"] is None)!=method.startswith("B"):
        raise ValueError("unsupported planner manifest")
    expected=set() if method=="B3" else {"timing.json"}
    if method.startswith("M1"):
        expected.add("networks.npz")
    if set(meta["files"])!=expected:
        raise ValueError("planner payload list mismatch")
    for name,checksum in meta["files"].items():
        if sha(file.parent/name)!=checksum:
            raise ValueError(f"planner payload changed: {name}")
    source=meta.get("public_source")
    if source is not None or meta.get("probe") is not True:
        if not isinstance(source,dict) or set(source)!=set(PUBLIC_SOURCE) or any(sha(ROOT/k)!=v for k,v in source.items()):
            raise ValueError("public planner implementation hash mismatch")
    if method=="B3":
        return Hysteresis()
    if set(meta["runtime"])!=set(RUNTIME) or any(sha(ROOT/p)!=v for p,v in meta["runtime"].items()):
        raise ValueError("frozen allocator or geometry digest mismatch")
    timing=json.loads((file.parent/"timing.json").read_text())
    if timing.get("features")!=list(FEATURES):
        raise ValueError("timing feature order mismatch")
    net=None
    if method.startswith("M1"):
        with np.load(file.parent/"networks.npz",allow_pickle=False) as f:
            net={k:f[k] for k in f.files}
        for prefix,n in (("value",100),("residual",70)):
            for suffix,shape in (("w0",(32,n)),("b0",(32,)),("w1",(1,32)),("b1",(1,))):
                if net[prefix+"_"+suffix].shape!=shape or not np.isfinite(net[prefix+"_"+suffix]).all():
                    raise ValueError(f"invalid exported {prefix} network")
    return Planner(method,timing["coefficients"],net)


def load_expert(path):
    model=load_policy(path)
    if not isinstance(model,Planner) or model.method!="B4":
        raise ValueError("DAgger teacher must be the calibrated three-step B4")
    return model.act


@lru_cache(maxsize=2)
def _cached_expert(path):
    return load_expert(path)


def expert(public, mask):
    return _cached_expert(os.environ["WING_B4_MANIFEST"])(public,mask)
