"""Private per-frame diagnosis of source-domain navigation and physical odometry."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from .env import make_env
from .protocol import TEACHER


class TruthTape:
    def __init__(self,folder,p):
        self.out=gzip.open(folder,"wt",newline="")
        self.writer=csv.writer(self.out)
        self.writer.writerow(["t","leg","action","active","guard","x","y","z","roll","pitch","yaw",
               "nav_x","nav_y","nav_yaw","wheel_x","wheel_y","wheel_yaw","gyro_yaw_rate","tag_latest",
               *["steer_"+w for w in ("fl","fr","rl","rr")],*["rpm_"+w for w in ("fl","fr","rl","rr")],
               "ref_vx","ref_vy","ref_w","public_goal_m","post_clearance","edge_clearance",
               "four_contact_steps","native_steps"])
        self.start=p.row.t
        self.by_leg={}

    def tick(self,p,action,delivered,selected,prior,phase,selection,guard,raw):
        row=p.row
        counts=self.by_leg.setdefault(str(p.leg),[0,0])
        counts[0]+=sum(v==15 for v in row.contact_masks)
        counts[1]+=len(row.contact_masks)
        command=p.sim.forwarded_velocity or (0,0,0,0,0)
        self.writer.writerow([round(row.t-self.start,9),p.leg,action,selected,guard,*row.pose,*p.xy,*p.map_pose,
            p.board["rates"][-1][1] if p.board["rates"] else None,p.nav.last_tag,*row.angles,*row.rpm,
            *command[:3],prior["corner_m"],p.clearances["obstacle_m"],p.clearances["edge_m"],
            sum(v==15 for v in row.contact_masks),len(row.contact_masks)])


def run(method,seed,folder):
    from gate_b.planning.policy import load_policy
    folder.mkdir(parents=True,exist_ok=True)
    teacher=load_policy(TEACHER) if method=="B4" else None
    fixed=5 if method=="B2" else None
    with make_env(training=False,fixed_action=fixed) as env:
        o,_=env.reset(seed=seed)
        p=env.driver
        manifest=folder/(f"{method}-{seed}-runtime.json")
        manifest.write_text(json.dumps(p.runtime_manifest,indent=2,allow_nan=False)+"\n")
        p.scorer_tape=tape=TruthTape(folder/(f"{method}-{seed}.csv.gz"),p)
        try:
            while not env.done:
                mask=env.action_masks()
                a=teacher.act(o["actor"].copy(),mask.copy()) if teacher else (5 if mask[5] else 6)
                o,_,_,_,info=env.step(a)
        finally:
            tape.out.close()
        record=dict(seed=seed,method=method,model_id=p.runtime_manifest["model_id"],segment_counts=tape.by_leg,angle=-30,p1_true=p.p1_true,reason=info["reason"],elapsed_s=info["elapsed_s"],
             true_p5_mm=env.packet["score"]["true_p5_mm"],public_error_m=p.public()["corner_m"],
             private_final_pose=p.row.pose,est_final_pose=p.xy,points=p.points,guard=p.public_guard_reasons,
             p5_exit=p.exiting,h16_phase=p.sim.control.phase,physics=info["physics"])
        (folder/f"{method}-{seed}.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
        print(method,seed,info["reason"],info["elapsed_s"],record["true_p5_mm"],flush=True)
        return record


def frozen_route_suite(folder):
    from .protocol import OUT
    from .env_manifest import runtime_manifest
    summaries=[]
    for method,seed in (("B2",101),("B2",102),("B4",383029)):
        row=run(method,seed,folder)
        m=row["physics"]
        summaries.append(dict(method=method,seed=seed,model_id=row["model_id"],angle=-30,
            layout="parallel" if seed%2 else "diagonal",terminal=row["reason"],elapsed_s=row["elapsed_s"],
            true_p5_mm=row["true_p5_mm"],min_clearance_m=m["min_clearance_m"],
            scored_steps=m["native_scored_steps"],four_wheel_steps=m["native_four_wheel_steps"],
            four_wheel_fraction=m["native_four_wheel_steps"]/m["native_scored_steps"],
            post_contact_control_ticks=m["post_contact_control_ticks"],body_contact_control_ticks=m["body_contact_control_ticks"],
            post_contact=bool(m["post_contact_control_ticks"]),body_contact=bool(m["body_contact_control_ticks"]),
            segment_counts=row["segment_counts"],early_report=row["reason"]=="early_finish"))
    summary=dict(method="B2",timing="after claim through terminal, 1 ms native",
                 runs=summaries[:2],separate_teacher=summaries[-1],runtime_manifest=runtime_manifest())
    serialized=json.dumps(summary,indent=2,allow_nan=False)+"\n"
    (folder/"route-support.json").write_text(serialized)
    (OUT/"mujoco-route-support.json").write_text(serialized)
    return summary


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("method",choices=("B2","B4","frozen-suite"))
    a.add_argument("seed",type=int)
    a.add_argument("folder",type=Path)
    b=a.parse_args()
    if b.method=="frozen-suite": frozen_route_suite(b.folder)
    else: run(b.method,b.seed,b.folder)
