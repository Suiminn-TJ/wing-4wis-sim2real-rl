"""Short analytic, vector-environment and archived-feedback checks; never launches a Gazebo server."""
import argparse
from collections import defaultdict
import csv
from functools import partial
import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from .actions import action_mask, pivot_and_margin, stop_event
from .env import GateBEnv
from .observations import FRAME_N, History, frame, require_ready
from .reward import route_terms, smdp_gae, transition_reward, potential
from .safety import SteeringSafety

ROOT=Path(__file__).resolve().parents[1]


class ContractFixture:
    """Synthetic protocol boundary. Its fake plant has no relation to route performance."""
    def __init__(self,slot=0):
        self.slot=slot
        self.epoch=0
        self.time=0.
        self.actions=[]

    def packet(self):
        p=dict(t=self.time,angles=[0.]*4,rpm=[0.]*4,mode=5,pivot=[0,0],settled=True,
               stream_active=False,since_switch_s=self.time,twist=[0.,0.,0.],attitude=[0.,0.],
               phase=0,p1=[.12,0.,.02,True,.04],lookahead=[0.]*4,heading_rad=.02,
               corner_m=.2,corner_rad=0.,sectors=[0.,0.,0.,0.,0.,0.,0.,0.])
        return dict(public=p,critic=[.8,1.,.01,.23],generation=self.epoch,
                    score=dict(remaining_m=.4,heading_error_rad=.02,min_clearance_m=.23,
                               p1_reached=False,outcome=None))

    def reset(self,seed,options):
        self.epoch+=1
        self.time=.20
        packet=self.packet()
        packet["ready"]=dict(generation=self.epoch,source_generation=self.epoch,after_t=.02,
                             cloud_t=.14,imu_t=.18,joint_t=[.18]*8,finite_xyz=24)
        return packet

    def advance(self,action,pivot,deadline):
        self.actions.append((action,pivot))
        self.time=min(deadline,self.time+.04)
        return self.packet()

    def close(self):
        pass


def must_reject(fn):
    try:
        fn()
    except (ValueError,RuntimeError):
        return True
    raise AssertionError("expected rejection")


def analytic():
    r=np.asarray([[1.,-2.],[3.,4.],[5.,6.]])
    v=np.asarray([[.3,.7],[1.,.2],[1.2,2.4]])
    v1=np.asarray([[1.,.2],[1.2,2.4],[1.5,2.6]])
    tau=np.asarray([[.25,1.],[1.4,2.25],[.5,1.]])
    term=np.asarray([[False,False],[True,False],[False,True]])
    ends=term.copy()
    ends[0,1]=True  # external interruption bootstraps but severs the trace
    a,ret=smdp_gae(r,v,v1,tau,term,ends)
    expected=np.zeros_like(r)
    for start in range(3):
        for env in range(2):
            factor=1.
            for k in range(start,3):
                delta=r[k,env]-v[k,env]
                if not term[k,env]:delta+=.99**tau[k,env]*v1[k,env]
                expected[start,env]+=factor*delta
                if ends[k,env]:break
                factor*=.99**tau[k,env]*.95**tau[k,env]
    assert np.allclose(a,expected,atol=1e-12) and np.allclose(ret,v+expected)
    assert np.allclose(smdp_gae(r,v,v1,tau,term,ends,lam=0)[0],r+.99**tau*(~term)*v1-v)
    points=[(0.,0.),(1.,0.),(2.,.5)]
    jump=0.
    for angle in np.linspace(-math.pi,math.pi,25):
        xy=(.03*math.cos(angle),.03*math.sin(angle))
        for yaw in (math.pi-.001,-math.pi+.001,.1):
            scores=[potential(*route_terms(xy,yaw,points,i,.8,-.6)) for i in (0,1)]
            jump=max(jump,abs(scores[0]-scores[1]))
    assert jump<1e-10
    potentials=[-12.,-8.,-2.,-1.]
    times=[.8,.04,1.74]
    discount=1.
    acc=0.
    for i,t in enumerate(times):
        _,c=transition_reward(t,potentials[i],potentials[i+1],.05,False,"timeout" if i==2 else None)
        acc+=discount*c["shaping"]
        discount*=.99**t
    assert abs(acc+potentials[0])<1e-12
    assert transition_reward(1.,0.,0.,.05,False,"timeout")[0]==-21.
    for reason in ("early_finish","h16_fault"):
        assert transition_reward(1.,0.,0.,.05,False,reason)[0]==-1.
    safety=SteeringSafety()
    wheel=np.zeros(4)
    safety.update(0.,wheel,wheel,np.radians([90.]*4))
    safety.update(.02,wheel+.15,wheel,np.radians([-90.]*4))
    safety.update(.04,wheel+.15+.001,wheel,None)
    safety.update(.06,wheel,wheel,np.radians([90.]*4))
    assert must_reject(lambda:safety.update(.15,wheel,wheel,wheel))
    m=safety.summary()
    assert m["raw_comparable_intervals"]==1 and math.isclose(m["max_raw_request_jump_deg"],180.)
    assert math.isclose(m["tracking_excess_s"],.02) and m["max_actual_jump_deg"]==0
    assert all(math.isclose(x,.02) for x in m["tracking_excess_s_wheel"])
    assert stop_event(2,2.98,error_rad=math.radians(3.01)) is None
    assert stop_event(4,.04,error_rad=math.radians(2.99))=="heading"
    assert all(stop_event(act,3.,error_rad=sign*math.radians(179.))=="rotation_limit"
               for act in (2,3,4) for sign in (-1,1))
    assert all(stop_event(act,2.98,error_rad=sign*math.radians(179.)) is None
               for act in (2,3,4) for sign in (-1,1))
    # H16 changes mode for 2 seconds. The next 3 seconds of tracking exhaust the
    # rotation budget, producing a 5-second transition for the SMDP.
    reason=None
    active=0.
    for tick in range(1,251):
        executing=tick>100
        active+=.02*executing
        reason=stop_event(3,active,error_rad=2.,executing=executing)
        if tick<250:assert reason is None
    assert reason=="rotation_limit" and math.isclose(active,3.) and tick*.02==5.
    assert stop_event(3,3.,error_rad=2.,executing=False) is None
    assert stop_event(3,0.,error_rad=2.,alert=True,executing=False)=="clearance_alert"
    assert stop_event(6,1.,error_rad=0.,settled_duration_s=.199) is None
    assert stop_event(6,1.02,error_rad=0.,settled_duration_s=.20)=="settled"
    return dict(rotation_total_with_two_second_switch_s=tick*.02,rotation_active_s=active,
                rotation_limit_checked_actions=[2,3,4],rotation_limit_checked_signs=[-1,1],
                raw_unwrapped_jump_deg=m["max_raw_request_jump_deg"],raw_comparable_intervals=m["raw_comparable_intervals"],
                gae_max_absolute_error=float(abs(expected-a).max()),
                p1_boundary_max_potential_jump=jump,terminal_pbrs_telescope_error=abs(acc+potentials[0]))


def masks_and_observations():
    d=ContractFixture()
    e=GateBEnv(d,limit_s=.06)
    obs,_=e.reset(seed=7)
    assert e.observation_space.contains(obs) and not obs["actor"][52:].any()
    p=e.packet["public"]
    initial=frame(p,.06,.06)
    assert not initial[34:43].any()
    p={**p,"phase":1,"lookahead":[.4,0.,.9,0.],"sectors":[1.]*8,"heading_rad":.6}
    assert not frame(p,.06,.06)[28:34].any()
    assert pivot_and_margin(p,3)[0]==(1,1)
    assert pivot_and_margin({**p,"heading_rad":-.6},3)[0]==(-1,-1)
    assert pivot_and_margin(p,4)[0]==(1,-1) and pivot_and_margin({**p,"heading_rad":-.6},4)[0]==(-1,1)
    assert not action_mask({**p,"sectors":[0.]*8})[[3,4]].any()
    assert action_mask({**p,"settled":False})[6]
    assert must_reject(lambda:e.step(6))
    assert must_reject(lambda:frame({**p,"odom":[1,2,3]},.06,.06))
    ready=e.packet["ready"]
    for bad in ({"finite_xyz":0},{"source_generation":-1},{"imu_t":.0},
                {"cloud_t":1.},{"joint_t":[0.]*8},{"joint_t":[.18]*7}):
        assert must_reject(lambda:require_ready({**ready,**bad},.2))
    a1=obs["actor"].copy()
    e.packet["critic"]=[.11,.22,.33,.44]
    assert np.array_equal(a1,e._obs()["actor"])
    assert not np.array_equal(obs["critic"],e._obs()["critic"])
    obs,r,term,trunc,info=e.step(5)
    assert not term and not trunc and np.isclose(info["tau_s"],.04)
    assert obs["actor"][52:-16].sum()==0 and obs["actor"][-16+8+5]==1
    obs,r,term,trunc,info=e.step(5)
    assert term and not trunc and info["reason"]=="timeout" and info["reward_terms"]["terminal"]==-20.
    assert np.isclose(info["tau_s"],.02) and np.isclose(obs["actor"][51],0.)
    assert must_reject(lambda:e.step(5))
    unmasked=GateBEnv(ContractFixture(),limit_s=.06,use_mask=False)
    unmasked.reset(seed=1)
    _,_,_,_,i=unmasked.step(3)
    assert i["shield_intervention"] and i["executed_action"]==5
    eval_env=GateBEnv(ContractFixture(),training=False)
    assert not eval_env.reset(seed=3)[0]["critic"].any()
    def changed(field):
        env=GateBEnv(ContractFixture())
        env.reset(seed=1)
        old_step=env.driver.advance
        def replaced(*a):
            p=old_step(*a)
            if field=="generation":p[field]+=1
            else:p["public"]["t"]+=200
            return p
        env.driver.advance=replaced
        return must_reject(lambda:env.step(5))
    assert changed("generation") and changed("deadline")
    return dict(frame=FRAME_N,actor=100,critic=4,history=3,mask_at_closed_sectors=e.action_masks().tolist(),
                timeout_terminal_bonus=info["reward_terms"]["terminal"],
                reset_stale_cases_rejected=6,no_mask_shield_intervention=True)


def apply_archived_measurements():
    """Only Gate A samples with measured references can support the lag metric."""
    outputs={}
    for name in ("validated","single-fr"):
        path=ROOT/f"evidence/gate-a/h16/{name}/samples.jsonl.gz"
        group=defaultdict(lambda:{"elapsed_s":0.,"tracking_excess_s":0.,"max_command_jump_deg":0.,
                                  "max_actual_jump_deg":0.,"intervals":0,"excess_s_wheel":[0.]*4})
        prev=None
        with gzip.open(path,"rt") as f:
            for line in f:
                s=json.loads(line)
                if s["angle_targets"] is None:
                    prev=None
                    continue
                if (prev is None or s["generation"]!=prev["generation"] or s["group"]!=prev["group"]
                        or s["seq"]!=prev["seq"]+1 or abs(s["t"]-prev["t"]-.02)>1e-5):
                    prev=s
                    continue
                c=SteeringSafety()
                for a in (prev,s):c.update(a["t"],a["angle_targets"],a["angles"])
                z=c.summary()
                g=group[s["group"]]
                g["intervals"]+=1
                g["elapsed_s"]+=z["measured_s"]
                g["tracking_excess_s"]+=z["tracking_excess_s"]
                g["excess_s_wheel"]=[x+y for x,y in zip(g["excess_s_wheel"],z["tracking_excess_s_wheel"])]
                for field in ("max_command_jump_deg","max_actual_jump_deg"):
                    g[field]=max(g[field],z[field])
                prev=s
        outputs[name]={"source":str(path.relative_to(ROOT)),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                       "groups":dict(group)}
    routes=[]
    for p in sorted((ROOT/"evidence/gate-a/mission/runs/m1-route30/traces").glob("*.csv.gz")):
        with gzip.open(p,"rt") as f:
            rows=list(csv.DictReader(f))
        data=np.array([[float(row[k]) for k in ("fl_rad","fr_rad","rl_rad","rr_rad")] for row in rows])
        dt=np.diff([float(row["t"]) for row in rows])
        assert np.allclose(dt,.02)
        routes.append(dict(trace=str(p.relative_to(ROOT)),intervals=len(dt),
                           max_actual_jump_deg=float(np.degrees(np.abs(np.diff(data,axis=0))).max()),
                           max_command_jump_deg=None,tracking_excess_s=None,
                           unavailable="The original full-route trace omits per-wheel steering references."))
    assert len(routes)==2 and all(x["groups"] for x in outputs.values())
    return {"archived_h16_physics":outputs,"archived_full_routes":routes}


def new_worker(slot):
    return GateBEnv(ContractFixture(slot),limit_s=.06)


def vector_check():
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from sb3_contrib import MaskablePPO
    from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback
    from sb3_contrib.common.maskable.utils import get_action_masks
    import torch
    torch.set_num_threads(1)
    vec=SubprocVecEnv([partial(new_worker,i) for i in range(3)],start_method="forkserver")
    try:
        vec.seed(197)
        obs=vec.reset()
        mask=get_action_masks(vec)
        assert mask.shape==(3,7) and obs["actor"].shape==(3,100)
        assert not mask[:,[3,4,6]].any()
        obs,r,done,info=vec.step([5,5,5])
        assert not done.any()
        _,r,done,info=vec.step([5,5,5])
        assert done.all() and all(z["TimeLimit.truncated"] is False for z in info)
        model=MaskablePPO("MultiInputPolicy",vec,n_steps=2,batch_size=6,seed=101,device="cpu",verbose=0)
        # No optimizer update: this tests the callback's masking and evaluation API only.
        with tempfile.TemporaryDirectory() as tb:
            model._setup_learn(6,reset_num_timesteps=True)
            cb=MaskableEvalCallback(vec,n_eval_episodes=3,eval_freq=1,deterministic=True,
                                    best_model_save_path=None,log_path=tb,warn=False,verbose=0)
            cb.init_callback(model)
            assert cb.on_step()
            assert len(cb.evaluations_results)==1 and len(cb.evaluations_results[0])==3
        return dict(workers=3,mode="forkserver",mask_shape=list(mask.shape),
                    callback="MaskableEvalCallback",episodes=3,optimizer_updates=0)
    finally:
        vec.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    proof={"kind":"analytic, protocol-fixture and replay checks; no Gate B Gazebo measurement",
           "math":analytic(),"schema":masks_and_observations(),"replay":apply_archived_measurements(),
           "fixture_subproc":vector_check()}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(proof,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:proof[k] for k in ("kind","math","schema","fixture_subproc")},indent=2))

if __name__=="__main__":
    main()
