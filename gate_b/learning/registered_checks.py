"""CPU-only release/registration/resume tests with an explicitly synthetic Gym plant."""
import argparse
import json
from pathlib import Path
import tempfile

import gymnasium as gym
import numpy as np
import torch

from .episode_store import atomic_json, read, seal, sha
from .registered_workers import TrainingSlot
from .run import run
from .training_job import PROTOCOL, RELEASE, assignments, verified_expert, verified_release, wave_progress
from .smdp_ppo import TimedMaskablePPO


class ShortEpisode(gym.Env):
    def __init__(self,slot,observe_steering,use_mask):
        self.slot,self.observe_steering,self.use_mask=slot,observe_steering,use_mask

    def obs(self):
        p=np.full(100,.086,dtype=np.float32)
        p[27]=float(self.n>=2)
        if not self.observe_steering:
            p[:8]=0
            for h in range(3):
                p[52+16*h:56+16*h]=0
        return dict(actor=p,critic=np.full(4,.25,np.float32))

    def reset(self,*,seed,options):
        self.n=0
        return self.obs(),{"seed":seed}

    def physical_mask(self):
        bits=np.ones(7,dtype=bool)
        bits[(self.n+self.slot)%5]=False
        return bits

    def action_masks(self):
        return self.physical_mask() if self.use_mask else np.ones(7,dtype=bool)

    def step(self,a):
        actual=a if self.physical_mask()[a] else 6
        self.n+=1
        term=self.n==4+self.slot
        return self.obs(),-1.,term,False,dict(tau_s=.3,reason="h16_fault" if term else None,
                executed_action=actual,shield_intervention=a!=actual,physics={"fixture":True})


def make(slot,angle,seed,run_root,training,observe_steering,use_mask):
    assert angle==-30 and training
    return ShortEpisode(slot,observe_steering,use_mask)


def expert(cal):
    return lambda public,bits:int(np.flatnonzero(bits)[0])


def check_calibration_layout(root):
    """Exercise the fit receipt reader used by verified_expert, using temporary synthetic bytes."""
    from gate_b.tournament import Stages
    data=root/"retained-calibration"/"episodes"
    data.mkdir(parents=True)
    revision=root/"new-revision"
    models=revision/"planning-models"
    model=models/"b4/model.json"
    atomic_json(model,{"fixture":True})
    (revision/"calibration").symlink_to(data.parent,target_is_directory=True)
    episodes=[]
    for i in range(12):
        item=data/f"{i:04d}.npz"
        item.write_bytes(f"synthetic-{i}".encode())
        episodes.append({"episode":i,"sha256":sha(item)})
    atomic_json(models/"fit.json",dict(kind="b4",train_seed=None,release_sha256=sha(RELEASE),
                episodes=episodes,model_sha256={"b4":sha(model)}))
    assert Stages.fitted(models,revision/"calibration","b4",None)
    (data/"0011.npz").write_bytes(b"changed synthetic bytes")
    try: Stages.fitted(models,revision/"calibration","b4",None)
    except ValueError: return
    raise AssertionError("the twelfth linked calibration hash was not verified")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but unavailable")
    seed=7321
    protocol=verified_release(seed)
    assigned=assignments(seed,"m2",protocol)
    assert len(assigned)==1000 and len({s["scene_seed"] for s in assigned})==1000
    assert [r["slot"] for r in assigned[:6]]==[0,1,2,0,1,2]
    assert len(assignments(seed,"b5",protocol))==250
    kl=[.1*wave_progress(i,len(assigned)) for i in range(0,len(assigned),3)]
    assert len(kl)==334 and kl[0]==.1 and kl[-1]==0 and all(a>b for a,b in zip(kl,kl[1:]))
    assert all(s["prefix"]==round(6*wave_progress(s["id"],len(assigned))) for s in assigned)
    assert assigned[0]["prefix"]==6 and assigned[-1]["prefix"]==0
    full_seeds=protocol["training"]["seeds"]
    reserved=set(range(381001,381013)) | set(protocol["training"]["selection_seeds"])
    for idx in range(len(full_seeds)):
        reserved.update(range(1000000+idx*1000,1000250+idx*1000))
    scene_sets=[{s["scene_seed"] for s in assignments(train_seed,method,protocol)}
                for train_seed in full_seeds for method in ("b5","m2")]
    assert all(not (g & reserved) for g in scene_sets)
    assert len(set.union(*scene_sets))==sum(map(len,scene_sets))==6250
    short={**protocol,"training":{**protocol["training"],"demonstrations":4,
                                  "dagger_episodes_per_round":1,"m2_episodes":7}}
    run_fn=lambda path,j,items,stop=None:run(path,j,items,factory="gate_b.learning.registered_checks:make",
                                            stop_after_wave=stop)
    with tempfile.TemporaryDirectory(prefix="wing-learning-resume-fixture-") as tmp:
        root=Path(tmp)
        check_calibration_layout(root)
        cal=root/"cal.json"
        atomic_json(cal,{"fixture":True})
        probe=root/"bad-teacher.json"
        atomic_json(probe,{"method":"B4","probe":True})
        try: verified_expert(probe)
        except ValueError: pass
        else: raise AssertionError("production accepted a diagnostic B4 teacher")
        job=dict(method="b5",variant="primary",seed=seed,angle=-30,source="synthetic_fixture",device=args.device,
                 expert_loader="gate_b.learning.registered_checks:expert",calibration=str(cal),calibration_sha256=sha(cal),
                 release_sha256=sha(RELEASE),protocol_sha256=sha(PROTOCOL),warm=None)
        b5=root/"b5"
        bspec=assignments(seed,"b5",short)
        first=run_fn(b5,job,bspec,1)
        assert first["finished"]==3
        prev=[sha(p) for p in sorted((b5/"episodes").glob("*/episode.json"))]
        meta=run_fn(b5,job,bspec)
        assert [sha(b5/"episodes"/f"{i:05d}"/"episode.json") for i in range(3)]==prev
        assert sorted(meta["artifacts"])==["bc","dagger","dagger-round-3"] and len(meta["episodes"])==8
        m2=root/"m2"
        pjob=dict(job,method="m2",variant="no-warmstart",warm=str(b5))
        mspec=assignments(seed,"m2",short)
        interrupted=run_fn(m2,pjob,mspec,1)
        assert interrupted["finished"]==3
        final=run_fn(m2,pjob,mspec)
        assert run_fn(m2,pjob,mspec)==final
        short_kl=[u["anchor_beta"] for u in final["updates"]]
        assert short_kl==[.1,.05,0.]
        assert [x["prefix"] for x in mspec]==[6,6,6,3,3,3,0]
        uninterrupted=run_fn(root/"m2-reference",pjob,mspec)
        assert uninterrupted["artifacts"]["m2"]["actor_sha256"]==final["artifacts"]["m2"]["actor_sha256"]
        loaded=TimedMaskablePPO.load(str(m2/"m2.zip"),device=args.device).policy
        pub=torch.linspace(-.7,.7,100,device=loaded.device)[None].repeat(7,1)
        masks=torch.eye(7,device=loaded.device,dtype=torch.bool)
        left=dict(actor=pub,critic=torch.zeros(7,4,device=loaded.device))
        right=dict(actor=pub,critic=torch.ones(7,4,device=loaded.device))
        with torch.inference_mode():
            d1=loaded.get_distribution(left,masks)
            d2=loaded.get_distribution(right,masks)
            assert torch.equal(d1.get_actions(True),torch.arange(7,device=loaded.device))
            assert torch.equal(d1.distribution.probs,d2.distribution.probs)
            all_masks=torch.ones_like(masks)
            assert torch.equal(loaded.get_distribution(left,all_masks).distribution.probs,
                               loaded.get_distribution(right,all_masks).distribution.probs)
            vdiff=float((loaded.predict_values(left)-loaded.predict_values(right)).abs().max())
            assert vdiff>0
        start=final["initial"]
        assert start["online_actor_sha256"]==start["random_actor_sha256"]!=start["kl_anchor_sha256"]
        assert start["kl_anchor_sha256"]==meta["artifacts"]["dagger"]["actor_sha256"]
        assert sum(u["optimizer_rows"]+u["excluded_prefix"] for u in final["updates"])==sum(
            r["steps"] for r in map(json.loads,(m2/"episodes.jsonl").read_text().splitlines()))
        assert sum(u["terminal_zero_bootstraps"] for u in final["updates"])==7
        duplicate={(r["assignment"]["id"],r["assignment"]["slot"]) for r in map(
            json.loads,(m2/"episodes.jsonl").read_text().splitlines())}
        assert len(duplicate)==7
        # Exercise the worker inputs directly, including a no-mask actor and a hard-mask teacher.
        ablations={}
        for variant in ("no-steering","no-mask"):
            out=root/variant
            worker=TrainingSlot(0,out,variant,cal,job["expert_loader"],"gate_b.learning.registered_checks:make")
            try:
                spec=dict(bspec[0],mix=0.)
                answer=worker.collect_wave({0:spec},b5/"dagger.zip",sha(b5/"dagger.zip"))
                assert answer["ok"],answer
                traj=out/"episodes/00000/trajectory.npz"
                with np.load(traj,allow_pickle=False) as tr:
                    assert tr["hard_mask"][np.arange(len(tr["label"])),tr["label"]].all()
                    if variant=="no-mask":
                        assert tr["mask"].all() and not tr["hard_mask"].all()
                    else:
                        assert not tr["actor"][:,:8].any() and not any(
                            tr["actor"][:,52+16*i:56+16*i].any() for i in range(3))
                    ablations[variant]=dict(expert_all_hard_legal=True,
                            physical_interventions=answer["terminal"]["shield_interventions"])
            finally:
                worker.close()
        # Simulate power loss after physical worker fsynced the terminal, before Gym
        # returned the final reward. Use distinct synthetic data and retain the two sources.
        base=root/"native-terminal-window"
        last=base/"attempt-0001"
        last.mkdir(parents=True)
        spec=bspec[0]
        phys=last/"sealed-native.json"
        score=dict(remaining_m=.02,heading_error_rad=.01,min_clearance_m=.1,p1_reached=False)
        atomic_json(phys,dict(seed=spec["scene_seed"],options={"layout":spec["layout"]},
             generation=["fixture",1],slot=0,terminal_s=3.5,start_s=3.,score=score,
             outcome="h16_fault",metrics={"synthetic_terminal":True}))
        atomic_json(last/"reset.json",dict(assignment=spec,behavior_sha256="fixture",source="gazebo",
                    generation=["fixture",1],terminal_path=str(phys)))
        req=dict(kind="request",time=3.,potential=0.,collected_p1=False,executed_action=2,action=2,
                 actor=[0.]*100,critic=[0.]*4,mask=[True]*7,hard_mask=[True]*7,label=2,teacher=True)
        (last/"actions.jsonl").write_text(json.dumps(req)+"\n")
        recovered=seal(base,last,spec,"fixture")
        assert recovered==seal(base,last,spec,"fixture") and recovered["native_sha256"]==sha(phys)
        assert recovered["steps"]==1 and recovered["sim_s"]==.5 and recovered["reason"]=="h16_fault"
        evidence=dict(source="synthetic Gym; three real CPU SB3 subprocesses; no physical or performance claim",
                      optimizer_device=args.device,accelerator=torch.cuda.get_device_name() if args.device=="cuda" else None,
                      diagnostic_teacher_rejected=True,calibration_symlink_12_hashes_checked=True,
                      resumed_actor_equals_uninterrupted=True,
                      critic_changes_actor_max_difference=0.,critic_value_change=vdiff,singleton_mask_actions=list(range(7)),
                      distinct_training_scenes=6250,calibration_or_m1_overlap=0,
                      formal_budget=5*(3*250+250+4*1000),
                      registered_schedule=dict(waves=len(kl),first_kl=kl[0],penultimate_kl=kl[-2],
                                               final_kl=kl[-1],strictly_decreasing=True,
                                               first_prefix=assigned[0]["prefix"],final_prefix=assigned[-1]["prefix"]),
                      short_optimizer_kl=short_kl,short_final_wave_learners=final["updates"][-1]["optimizer_rows"],
                      ablation_inputs=ablations,native_fsync_before_broker_reply_recovered=True,
                      formal_m2_assignments=1000,formal_b5_assignments=250,short_b5_episodes=8,
                      short_m2_episodes=7,resume_preserved_first_three_terminals=True,
                      no_warm_online_random=True,matched_anchor_sha256=start["kl_anchor_sha256"],
                      anchor_equals_teacher=True,ppo_prefix_excluded=sum(i["excluded_prefix"] for i in final["updates"]),
                      parent_optimizer_rows=sum(i["optimizer_rows"] for i in final["updates"]),
                      terminal_zero_bootstraps=7,duplicate_terminals=0,onnx_parity=final["artifacts"]["m2"]["onnx_parity"],
                      candidate_sets={k:[x["name"] for x in v] for k,v in meta["selection_candidates"].items()})
    atomic_json(args.evidence,evidence)
    print(json.dumps(evidence,indent=2))


if __name__=="__main__":
    main()
