"""Physical calibration probes. No policy weights are optimized in these tests."""
import argparse
import json
import csv
import gzip
import hashlib
import shutil
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import numpy as np

from .env import make_env
from .gazebo_sequence import ACTIONS,SEED
from .h16_messages import ROOT

OUT=ROOT/"evidence/sim2sim"


class SequenceTape:
    def __init__(self,start):
        self.start=start
        self.times=[]
        self.pose=[]
    def tick(self,plant,*_):
        self.times.append(round((plant.row.t-self.start)*1e9))
        self.pose.append(plant.row.pose[:2])


def same_time(tape,start,source):
    rows=[]
    with gzip.open(source,"rt") as stream:
        for line in stream:
            rows.append(json.loads(line))
    target_start=rows[0]["start_s"]
    target_start_pose=json.loads((source.parent/"reset-placement.jsonl").read_text())["actual"][:2]
    target_ticks=[round((r["end_s"]-target_start)*1e9) for r in rows]
    span=min(len(target_ticks),len(tape.times))
    expected=np.arange(1,span+1)*20000000
    if not np.array_equal(tape.times[:span],expected) or not np.array_equal(target_ticks[:span],expected):
        raise RuntimeError("time mismatch or missing control tick in common trajectory")
    mujoco=np.asarray(tape.pose[:span])
    gz=np.asarray([r["true_pose"][:2] for r in rows[:span]])
    delta=(mujoco-start[:2])-(gz-target_start_pose)
    dist=np.linalg.norm(delta,axis=1)
    outfile=Path(OUT)/"common-control-trajectory.csv.gz"
    with gzip.open(outfile,"wt",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(("elapsed_ns","mu_x","mu_y","gz_x","gz_y","aligned_xy_error_m"))
        writer.writerows(zip(expected,mujoco[:,0],mujoco[:,1],gz[:,0],gz[:,1],dist))
    return dict(common_ticks=span,period_ns=20000000,common_end_s=span*.02,
                mujoco_ticks=len(tape.times),gazebo_ticks=len(target_ticks),
                start_xy_mujoco=start[:2],start_xy_gazebo=target_start_pose,
                aligned_xy_rms_m=float(np.sqrt(np.mean(dist**2))),aligned_endpoint_m=float(dist[-1]),
                absolute_endpoint_m=float(np.linalg.norm(mujoco[-1]-gz[-1])),
                abs_xy_rms_m=float(np.sqrt(np.mean(np.sum((mujoco-gz)**2,axis=1)))),
                gazebo_trace_sha256=hashlib.sha256(source.read_bytes()).hexdigest())


def sequence():
    target=json.loads((OUT/"gazebo-sequence.json").read_text())
    with make_env(training=False) as env:
        obs,_=env.reset(seed=SEED,options={"layout":"parallel"})
        start=time.monotonic()
        p=env.driver
        native_start=p.row.pose
        p.scorer_tape=tape=SequenceTape(p.row.t)
        rows=[]
        for serial,a in enumerate(ACTIONS,1):
            mask=env.action_masks()
            if not mask[a]:
                return dict(complete=False,reason="action_masked",action=a,events=rows)
            obs,_,done,_,info=env.step(a)
            m=info["physics"]
            gaz=target["events"][serial-1]
            row=dict(serial=serial,action=a,mask_before=mask.tolist(),elapsed_s=info["elapsed_s"],
                     tau_s=info["tau_s"],active_s=m["option_active_s"],end=m["option_end"],
                     full_steps=m["native_four_wheel_steps"],native_steps=m["native_scored_steps"],
                     public_steer_rad=env.packet["public"]["angles"],public_wheel_rpm=env.packet["public"]["rpm"],
                     true_pose=p.row.pose,true_min_clearance_m=m["min_clearance_m"])
            row["gazebo_xy_error_m"]=math.dist(row["true_pose"][:2],gaz["true_pose"][:2])
            row["gazebo_yaw_error_deg"]=abs(math.degrees(math.remainder(row["true_pose"][5]-gaz["true_pose"][5],2*math.pi)))
            row["gazebo_elapsed_error_s"]=abs(row["elapsed_s"]-gaz["elapsed_s"])
            rows.append(row)
            if done:
                return dict(complete=False,reason=info["reason"],events=rows)
        elapsed=time.monotonic()-start
        gz,=(Path.home()/"wing_mujoco_runs"/"seq-483021").rglob("controls.jsonl.gz")
        common=same_time(tape,native_start,gz)
        return dict(complete=True,common_time=common,seed=SEED,route=-30,layout="parallel",actions=list(ACTIONS),events=rows,
                    native_start=native_start,rtf=rows[-1]["elapsed_s"]/elapsed,wall_s=elapsed,
                    max_xy_error_m=max(r["gazebo_xy_error_m"] for r in rows),
                    max_yaw_error_deg=max(r["gazebo_yaw_error_deg"] for r in rows),
                    max_elapsed_error_s=max(r["gazebo_elapsed_error_s"] for r in rows),
                    four_wheel_contact_fraction=rows[-1]["full_steps"]/rows[-1]["native_steps"])


def h16():
    from gate_h16.selftest import Run
    with TemporaryDirectory() as tmp,make_env(training=False) as env:
        p=env.driver
        runner=Run(p.sim,Path(tmp))
        try:
            runner.read()
            result=runner.measure(rate=0.,angle_deg=.5)
            gaze=json.loads((OUT/"gazebo-h16.json").read_text())
            if result.get("completed"):
                result["abs_sim2sim_delta_s"]={k:abs(result[k]-gaze[k]) for k in
                                          ("fast_next_feedback_s","moving_switch_s","exit_s")}
            return result
        finally:
            runner.trace.close()


def p1():
    # The target reference used the continuous Mode 5 B2, represented by A5.
    ref=json.loads((OUT/"gazebo-p1-extreme.json").read_text())
    with make_env(training=False,mu=.30,steer_rpm=25.,delay_ms=80,fixed_action=5) as env:
        obs,_=env.reset(seed=ref["seed"],options={"layout":"parallel"})
        p=env.driver
        while not env.done and p.leg==0:
            mask=env.action_masks()
            a=5 if mask[5] else 6
            obs,_,done,_,info=env.step(a)
        return dict(seed=ref["seed"],method="B2",route=-30,mu=.30,steer_rpm=25.,delay_ms=80,
                    elapsed_s=info["elapsed_s"],p1_true=bool(p.p1_true),
                    public_phase=p.public()["phase"],end=info["reason"],
                    command_delay=p.command_link.summary(),observation_delay=p.observation_link.summary(),
                    gazebo_p1_s=ref["p1_elapsed_s"])


def route_support():
    summaries=[]
    for seed in (101,102):
        with make_env(training=False,fixed_action=5) as env:
            p=env.driver
            _,_=env.reset(seed=seed)
            stage={}
            class RouteTape:
                def tick(self,plant,*_):
                    leg=str(plant.leg)
                    visits=stage.setdefault(leg,[0,0])
                    masks=plant.row.contact_masks
                    visits[0]+=sum(v==15 for v in masks)
                    visits[1]+=len(masks)
            p.scorer_tape=RouteTape()
            start=time.monotonic()
            while not env.done:
                mask=env.action_masks()
                a=5 if mask[5] else 6
                _,_,_,_,info=env.step(a)
            m=info["physics"]
            summaries.append(dict(seed=seed,angle=-30,layout="parallel" if seed%2 else "diagonal",
                     terminal=info["reason"],elapsed_s=info["elapsed_s"],
                     true_p5_mm=env.packet["score"]["true_p5_mm"],min_clearance_m=m["min_clearance_m"],
                     scored_steps=m["native_scored_steps"],four_wheel_steps=m["native_four_wheel_steps"],
                     four_wheel_fraction=m["native_four_wheel_steps"]/m["native_scored_steps"],
                     segment_counts=stage,wall_s=time.monotonic()-start))
            print("route",summaries[-1],flush=True)
    return dict(method="B2",timing="after claim through terminal, 1 ms native",runs=summaries)


def reset_cycle():
    checks=[]
    previous=None
    epochs=[]
    with make_env(training=False,limit_s=.32,fixed_action=5) as env:
        for seed,mu,rpm,ms in ((701897,.3,25.,80),(701899,.83,42.,20),(701901,1.,50.,0)):
            _,_=env.reset(seed=seed,options=dict(mu=mu,steer_rpm=rpm,delay_ms=ms))
            p=env.driver
            native=p.physics
            edge=p.start_audit["ready"]
            if previous is not None:
                try:p.command_link.send(previous,p.row.t,("stale",))
                except ValueError:pass
                else:raise AssertionError("old epoch was accepted by new command FIFO")
            before=p.native.steps
            epoch=p.epoch
            if epoch in epochs:raise AssertionError("reused sensor generation")
            epochs.append(epoch)
            packet=env.packet
            if (packet["ready"]["source_generation"]!=list(epoch) or packet["ready"]["finite_xyz"]<=0
                    or edge["joint_count"]!=8 or p.native.steps!=0 or p.map.travel>.001
                    or p.command_link.delay_ms!=ms or p.observation_link.delay_ms!=ms
                    or native.mu!=mu or native.steer_rpm!=rpm):
                raise AssertionError("new epoch/physical sensor clock/domain contract failed")
            while not env.done:
                mask=env.action_masks()
                _,_,_,_,info=env.step(5 if mask[5] else 6)
            checks.append(dict(seed=seed,generation=epoch,mu=mu,steer_rpm=rpm,delay_ms=ms,
                               arrival_delay=p.observation_link.summary(),reason=info["reason"],
                               fresh_encoders=edge["joint_count"],finite_xyz=edge["finite_xyz"]))
            previous=epoch
    return dict(passed=all(r["reason"]=="timeout" for r in checks),epochs=checks)


def isolation():
    with make_env(training=False) as env:
        obs,_=env.reset(seed=SEED,options={"layout":"parallel"})
        p=env.packet
        actor=obs["actor"].copy()
        mask=env.action_masks().copy()
        p["critic"]=[.30,.50,.08,-1.]
        p["score"].update(remaining_m=9000.,heading_error_rad=77.,min_clearance_m=-11.)
        repeat=env._obs()
        a=np.array_equal(actor,repeat["actor"]) and np.array_equal(mask,env.action_masks())
        return dict(actor_shape=list(actor.shape),mask_shape=list(mask.shape),independent=a,
                    deployed_critic_zero=bool(np.all(repeat["critic"]==0)),action_mask=mask.tolist())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("probe",choices=["sequence","h16","p1","isolation","route-support","reset-cycle"])
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    probes={"sequence":sequence,"h16":h16,"p1":p1,"isolation":isolation,"route-support":route_support,"reset-cycle":reset_cycle}
    result=probes[args.probe]()
    from .env_manifest import runtime_manifest
    result["runtime_manifest"]=runtime_manifest()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    serialized=json.dumps(result,indent=2,allow_nan=False)+"\n"
    args.out.write_text(serialized)
    snapshot=OUT/"diagnosis"/result["runtime_manifest"]["model_id"][:16]
    snapshot.mkdir(parents=True,exist_ok=True)
    (snapshot/args.out.name).write_text(serialized)
    if args.probe=="sequence":
        shutil.copyfile(OUT/"common-control-trajectory.csv.gz",snapshot/"common-control-trajectory.csv.gz")
    print(args.probe,{k:v for k,v in result.items() if k not in ("events","command_delay","observation_delay","runtime_manifest")})

if __name__=="__main__": main()
