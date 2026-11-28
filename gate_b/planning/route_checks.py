"""Paired offline R1/R2 audit on the twelve development routes and synthetic boundary cases."""
import argparse
from contextlib import contextmanager
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from .checks import example
from .collect import retrieve, digest
from .fit import save_json
from .fsm import goal
from . import model as new_model
from . import policy as new_policy

ROOT=new_model.ROOT
OLD_REF="7144542"
OLD_SHA="c9d949336e7c51df56dd24c84151e06ed4cf25d266c07e3d2895e68e5c137dfe"


@contextmanager
def legacy(manifest, revision=OLD_REF, expected_sha=OLD_SHA):
    if digest(manifest)!=expected_sha:
        raise ValueError("wrong historical mentor/model")
    with tempfile.TemporaryDirectory() as temp:
        work=Path(temp)
        for src in new_policy.PUBLIC_SOURCE:
            dest=work/src
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(subprocess.check_output(["git","-C",str(ROOT),"show",revision+":"+src]))
        for src in new_policy.RUNTIME:
            dest=work/src
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.symlink_to(ROOT/src)
        # Import under a separate namespace; each loader checks the exact source
        # bytes against its own original, immutable manifest.
        package="archived_gate_b"
        spec=importlib.util.spec_from_loader(package,loader=None,is_package=True)
        pkg=importlib.util.module_from_spec(spec)
        pkg.__path__=[str(work/"gate_b")]
        sys.modules[package]=pkg
        try:
            policy=importlib.import_module(package+".planning.policy")
            model=importlib.import_module(package+".planning.model")
            yield policy.load_policy(manifest),model
        finally:
            for name in tuple(sys.modules):
                if name==package or name.startswith(package+"."):
                    sys.modules.pop(name)


def distance(x):
    return math.hypot(*goal(x)[:2])


def bracket(rows):
    patrol=next(i for i,x in enumerate(rows) if x[27]>.5)
    # Transition to the following, already-public waypoint. The current goal
    # changes from a short first leg to a long next leg in these twelve records.
    next_leg=next(i for i in range(patrol+1,len(rows))
                  if distance(rows[i-1])<.50 and distance(rows[i])>distance(rows[i-1])+1.)
    return patrol,next_leg


def held(policy,model,x,mask,steps):
    start=distance(x)
    total=0.
    actions=[]
    for _ in range(steps):
        a=policy.act(x,mask)
        q=model.option(x,a)
        tau=model.estimate_time(q,policy.coefficients)
        y,mask=model.project(x,mask,q,tau)
        actions.append(a)
        total+=tau
        x=y
        if a not in (2,6) or start-distance(x)>.001:
            break
    return dict(actions=actions,model_s=total,progress_m=start-distance(x),
                repeated=len(actions)==steps and set(actions)<={2,6} and abs(start-distance(x))<=.001)


def per_route(episode,old,new):
    meta,rows=retrieve(episode)
    obs=rows["actor"]; masks=rows["mask"]; acts=rows["action"]; durations=rows["tau"]
    p1,p2=bracket(obs)
    record=dict(episode=meta["episode"],seed=meta["seed"],layout=meta["layout"],input_sha256=digest(episode),
                physical_p1_event_after_step=p1-1,physical_first_patrol_waypoint_after_step=p2-1,
                p1_to_next_aligned_count=0,r1_aligned_a2=0,r2_aligned_a2=0,
                behavior_physical_a2_in_first_leg=0,behavior_physical_20ms_a2_in_first_leg=0)
    for name,(first,last) in {"ingress":(0,p1),"first_patrol_leg":(p1,p2)}.items():
        runs={version:[] for version in ("r1","r2")}
        snapshot_counts={version:[0]*7 for version in ("r1","r2")}
        checks=0
        for i in range(first,last):
            x=obs[i];m=masks[i]
            eligible=distance(x)>.030+1.e-7 and abs(goal(x)[2])<math.radians(3)
            checks+=int(eligible)
            for version,(p,mod) in (("r1",old),("r2",new)):
                a=p.act(x,m)
                assert m[a]
                snapshot_counts[version][a]+=1
                if name=="first_patrol_leg" and abs(goal(x)[2])<math.radians(3):
                    record[version+"_aligned_a2"]+=int(a==2)
                if eligible and a in (2,6):
                    probe=held(p,mod,x,m,8)
                    if probe["repeated"]:
                        runs[version].append(i)
            if name=="first_patrol_leg":
                record["p1_to_next_aligned_count"]+=int(abs(goal(x)[2])<math.radians(3))
                record["behavior_physical_a2_in_first_leg"]+=int(acts[i]==2)
                record["behavior_physical_20ms_a2_in_first_leg"]+=int(acts[i]==2 and abs(durations[i]-.020)<1.e-7)
        record[name]=dict(public_snapshots=last-first,aligned_translation_needed=checks,
                          chosen_action_counts=snapshot_counts,model_repeat_a2_a6_8_steps=runs)
    return record


def boundaries(p):
    x=example()
    x[27]=1.;x[19]=1.;x[20]=0.;x[38:40]=(0.,1.)
    x[34:38]=(.029/8,0.,5.029/8,0.)
    m=np.array([1,1,1,0,0,1,0],bool)
    root=new_model.PublicHorizon.from_root(x)
    q=new_model.option(x,2)
    tau=new_model.estimate_time(q,p.coefficients)
    y,_=new_model.project(x,m,q,tau)
    assert root.crossed(x) and root.crossed(y)
    # Zero physical motion on the two sides of handoff with the same published
    # endpoint and heading must yield identical continuation and potential.
    c0=new_policy.local_cost(x,p.coefficients,root)
    c1=new_policy.local_cost(y,p.coefficients,root)
    assert abs(root.phi(x)-root.phi(y))<1.e-8 and abs(c0-c1)<1.e-8
    assert np.linalg.norm(y[34:36]*8)<.031 and np.linalg.norm(y[36:38]*8)>5
    suffixes=[]
    for length in (.8,3.,5.):
        z=x.copy();z[34]=.045/8;z[36]=(.045+length)/8
        h=new_model.PublicHorizon.from_root(z)
        costs=[];ranking=[]
        for a in (0,2,5):
            o=new_model.option(z,a);t=new_model.estimate_time(o,p.coefficients)
            end,_=new_model.project(z,m,o,t)
            costs.append(-t-new_policy.local_cost(end,p.coefficients,h)+h.tail_s)
            # V0 is arbitrary; telescoping must work for every possible value.
            base=-t; end_value=3.7; disc=.99**t
            r=base+disc*h.phi(end)-h.phi(z)
            gauged=r+disc*(end_value-h.phi(end))
            assert abs(gauged-(base+disc*end_value-h.phi(z)))<1e-10
            ranking.append(gauged+h.phi(z))
        suffixes.append(dict(suffix_m=length,b4_relative_candidates=costs,m1_relative_candidates=ranking))
    assert all(np.allclose(suffixes[0][key],item[key],atol=1e-7)
               for item in suffixes for key in ("b4_relative_candidates","m1_relative_candidates"))
    p1=example()
    p1[28:30]=(.005/6,0.)
    p1q=new_model.option(p1,5)
    assert p1q.physical[6]>=.5 and not p1q.terminal_exit and new_model.PublicHorizon.from_root(p1).tail_m==0
    p5=x.copy();p5[34:38]=(.005/8,0.,.005/8,0.)
    assert new_model.PublicHorizon.from_root(p5).final and new_model.option(p5,5).terminal_exit
    for terminal_bonus in (-20.,40.):
        actual_base=-.7+terminal_bonus
        assert math.isclose(actual_base-root.phi(x)+root.phi(x),actual_base)
    return dict(equal_pose_fixed_endpoint_m=5.,b4_before_after_s=[c0,c1],phi_before_after=[root.phi(x),root.phi(y)],
                entering_p1_phase_boundary=True,p5_auto_exit=True,suffix_invariance=suffixes)


def controls(p):
    # Three identical translations are not forced. Rotation and braking retain
    # independently feasible use cases with the regular production mask.
    cases=[(2,2,(.16726384,.03307691,.48333157),[.012506,-.044484,.008308,.024646],
                  [.001,0,.06,.001,0,.06,.06,0]),
           (6,5,(-.01156523,.22533513,1.07697495),[-.037879,-.034247,.046206,-.027656],
                  [.06,0,.06,0,.001,.06,.06,.06])]
    output=[]
    for action,mode,(dx,dy,yaw),rpm,sectors in cases:
        x=example();x[12:17]=0.;x[11+mode]=1.;x[19]=0.;x[20]=1.
        x[8:12]=rpm;x[28:32]=(dx/6,dy/6,math.sin(yaw),math.cos(yaw));x[43:51]=sectors
        m=np.array([1,1,1,0,0,1,1],bool)
        chosen=p.act(x,m)
        assert chosen==action
        output.append(dict(action=chosen,heading_error_deg=math.degrees(yaw),max_rpm=max(abs(x[8:12]))*450.,
                           legal=np.flatnonzero(m).tolist()))
    paired=[]
    for angles in ([.9]*4,[-.9,.9,.9,-.9]):
        z=example();z[27]=1;z[34:38]=(.13/8,0.,.13/8,5./8);z[38:40]=(0.,1.);z[43:51]=0.
        z[:4]=angles;z[4:8]=1.-np.abs(z[:4])
        m=np.array([1,1,1,0,0,1,0],bool)
        a=p.act(z,m);q=new_model.option(z,a);t=new_model.estimate_time(q,p.coefficients)
        end,_=new_model.project(z,m,q,t)
        assert a in (0,1,5) and distance(end)<distance(z)-.01
        paired.append(dict(steering_normalized=angles,action=a,predicted_progress_m=distance(z)-distance(end)))
    return dict(positive_rotation_and_hold=output,identical_geometry_layouts=paired)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--old-manifest",type=Path,required=True)
    ap.add_argument("--new-manifest",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    policy=new_policy.load_policy(args.new_manifest)
    paths=sorted((args.data/"episodes").glob("*.npz"))
    if len(paths)!=12:
        raise ValueError("only the reserved twelve development episodes may be audited")
    with legacy(args.old_manifest) as old:
        rows=[]
        for i,ep in enumerate(paths):
            meta,_=retrieve(ep)
            if meta["seed"]!=381001+i or meta["kind"]!="b4" or meta["episode"]!=i:
                raise ValueError("wrong development episode")
            rows.append(per_route(ep,old,(policy,new_model)))
        _,z=retrieve(paths[0]);x=z["actor"][15];m=z["mask"][15]
        control={k:held(p,mod,x,m,64) for k,(p,mod) in (("r1",old),("r2",(policy,new_model)))}
    assert control["r1"]["repeated"] and not control["r2"]["repeated"]
    tally={}
    for phase in ("ingress","first_patrol_leg"):
        tally[phase]=dict(public_snapshots=sum(v[phase]["public_snapshots"] for v in rows),
            aligned_translation_needed=sum(v[phase]["aligned_translation_needed"] for v in rows),
            repeat_counts={version:sum(len(v[phase]["model_repeat_a2_a6_8_steps"][version]) for v in rows)
                           for version in ("r1","r2")})
        assert tally[phase]["repeat_counts"]["r2"]==0,(phase,tally)
    assert sum(v["r2_aligned_a2"] for v in rows)==0
    report=dict(scope="fixed offline mentor decisions on development public observations; recursive repetitions are model forecasts",
             previous_model_sha256=OLD_SHA,new_model_sha256=digest(args.new_manifest),
             retained_no_op_control=control,tally=tally,per_episode=rows,
             boundary_checks=boundaries(policy),action_controls=controls(policy))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    save_json(args.out,report)
    print(json.dumps(tally))


if __name__=="__main__":
    main()
