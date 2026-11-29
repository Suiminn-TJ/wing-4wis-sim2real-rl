"""Admission, preassigned scenarios, checkpoints, and PPO updates for the tournament."""
import hashlib
from pathlib import Path
import subprocess

import numpy as np
import torch
from stable_baselines3.common.logger import configure

from .episode_store import atomic_json, read, sha, synced_replace
from .export import export_actor
from .imitation import EPISODE_SAMPLE_CAP, STAGES, episode_indices, example_weights, fit_bc, mission_stages
from .smdp_ppo import TimedBuffer, TimedMaskablePPO

ROOT=Path(__file__).resolve().parents[2]
PROTOCOL=ROOT/"evidence/tournament/protocol.json"
RELEASE=ROOT/"evidence/tournament/upstream-5d324254/release.json"
BASELINE="9f5ca4e"
MIX=(1.,.75,.5,.25,0.)


def verified_release(seed):
    for path in (RELEASE,PROTOCOL):
        committed=subprocess.check_output(["git","show",f"{BASELINE}:{path.relative_to(ROOT)}"],cwd=ROOT)
        if hashlib.sha256(committed).hexdigest()!=sha(path):
            raise RuntimeError("training release or registered protocol differs from the signed local baseline")
    admission=read(RELEASE)
    if not (admission["formal_training_released"] and admission["physical_pass"] and admission["p0_pass"]
            and admission["checks"] and all(admission["checks"].values())):
        raise RuntimeError("formal physical and P0 release required")
    for f,expected in admission["sha256"].items():
        if sha(ROOT/f)!=expected:
            raise RuntimeError(f"signed release evidence changed: {f}")
    build=read(ROOT/"evidence/tournament/upstream-5d324254/final-build.json")
    for f,expected in {**build["binary_sha256"],**build["source_sha256"]}.items():
        if sha(ROOT/f)!=expected:
            raise RuntimeError(f"signed simulator input changed: {f}")
    protocol=read(PROTOCOL)
    if protocol["training_route"]!=-30 or seed not in protocol["training"]["seeds"]:
        raise ValueError("unregistered training seed or route")
    return protocol


def verified_expert(manifest):
    """Accept the published 12-episode calibration of the three-step teacher."""
    from gate_b.tournament import Stages
    from gate_b.planning import load_expert

    manifest=Path(manifest).resolve(strict=True)
    model=read(manifest)
    if model.get("probe") or model.get("fixture") or model.get("method")!="B4":
        raise ValueError("only a formally calibrated three-step B4 may teach production learning")
    models=manifest.parent.parent
    if manifest.parent.name!="b4" or manifest.name!="model.json" or not Stages.fitted(
            models,models.parent/"calibration","b4",None):
        raise ValueError("B4 must match the signed fit and all twelve physical episode hashes")
    report=read(models/"fit.json")
    if report["model_sha256"].get("b4")!=sha(manifest):
        raise ValueError("three-step B4 is absent from the fit receipt")
    load_expert(manifest)
    return sha(models/"fit.json")


def wave_progress(episode_id,total):
    """Fraction of KL/prefix strength left at the start of a registered three-slot wave."""
    last_wave=(total-1)//3
    if not 0<=episode_id<total:
        raise ValueError("episode outside registered wave schedule")
    if last_wave==0:
        return 0.  # A one-wave diagnostic is already the final wave.
    return (last_wave-episode_id//3)/last_wave


def assignments(seed,method,protocol):
    config=protocol["training"]
    if method=="b5":
        phases=[("bc",config["demonstrations"],1.)]+[
            (f"dagger-{i}",config["dagger_episodes_per_round"],mix) for i,mix in enumerate(MIX[1:],1)]
        if config["dagger_rounds"]!=len(phases)-1:
            raise ValueError("DAgger round schedule changed")
    else:
        phases=[("ppo",config["m2_episodes"],0.)]
    excluded=set(config["seeds"]+config["selection_seeds"]+[r["seed"] for r in config["held_out"]]+[202])
    specs=[]
    for stage,count,mix in phases:
        for pos in range(count):
            i=len(specs)
            entropy=[seed,1 if method=="b5" else 2,i]
            if "training_scene_namespace" in protocol:entropy.insert(0,protocol["training_scene_namespace"])
            rng=np.random.default_rng(np.random.SeedSequence(entropy))
            scene=int(rng.integers(1,2**31-1))
            while scene in excluded:
                scene=int(rng.integers(1,2**31-1))
            excluded.add(scene)
            specs.append(dict(id=i,slot=i%3,angle=-30,train_seed=seed,stage=stage,scene_seed=scene,
                              layout="parallel" if i%2==0 else "diagonal",mix=mix,
                              prefix=round(6*wave_progress(pos,count)) if method=="m2" else 0,
                              policy_seed=int(rng.integers(1,2**31-1))))
    return specs


def state_sha(module):
    h=hashlib.sha256()
    for name,t in sorted(module.state_dict().items()):
        h.update(name.encode()+b"\0"+t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def warm_artifact(job):
    path=Path(job["warm"])
    meta=read(path/"training.json")
    reg=read(path/"registration.json")
    expected="primary" if job["variant"]=="no-warmstart" else job["variant"]
    if job.get("focus_root"):
        from .focus_protocol import bound, safe_output
        focus=Path(job["focus_root"])
        protocol,_=bound(focus)
        safe_output(focus,path)
        if reg.get("focus_root")!=str(focus) or reg["protocol_sha256"]!=sha(focus/"focus-protocol.json"):
            raise ValueError("B5 warm-start does not belong to this focused batch")
    else:
        protocol=read(PROTOCOL) if job["source"]=="gazebo" else None
    matching=("seed","angle","calibration_sha256","release_sha256","protocol_sha256","expert_loader","source")
    if (any(reg[k]!=job[k] for k in matching) or reg["method"]!="b5" or reg["variant"]!=expected
            or reg.get("calibration_fit_sha256")!=job.get("calibration_fit_sha256")
            or meta["episodes"]!=list(range(reg["quota"]))
            or (job["source"]=="gazebo" and reg["quota"]!=len(assignments(job["seed"],"b5",protocol)))
            or meta["registration_sha256"]!=sha(path/"registration.json")
            or meta["ledger_sha256"]!=sha(path/"episodes.jsonl")
            or meta["artifacts"]["dagger"]["zip_sha256"]!=sha(path/"dagger.zip")
            or job["warm_zip_sha256"]!=meta["artifacts"]["dagger"]["zip_sha256"]):
        raise ValueError("unmatched/incomplete B5 teacher or modified warm-start artifact")
    loaded=TimedMaskablePPO.load(str(path/"dagger.zip"),device="cpu")
    if state_sha(loaded.policy.actor)!=meta["artifacts"]["dagger"]["actor_sha256"]:
        raise ValueError("loaded B5 actor differs from its published tensor digest")
    return loaded


def new_model(env,job):
    model=TimedMaskablePPO(env=env,start_horizon=6 if job["method"]=="m2" else 0,
        anchor_beta=.1 if job["method"]=="m2" else 0.,n_steps=64,batch_size=64,n_epochs=4,
        gamma=.99,gae_lambda=.95,device=job["device"],seed=job["seed"])
    initial=state_sha(model.policy.actor)
    if job["method"]=="m2":
        teacher=warm_artifact(job).policy.actor
        if job["variant"]!="no-warmstart":
            model.policy.actor.load_state_dict(teacher.state_dict())
        model.policy.anchor.load_state_dict(teacher.state_dict())
        model.policy.anchor_ready.fill_(True)
        if state_sha(model.policy.anchor)!=state_sha(teacher):
            raise AssertionError("KL teacher differs from matched B5 seed")
        if job["variant"]=="no-warmstart" and state_sha(model.policy.actor)!=initial:
            raise AssertionError("no-warmstart online actor was changed by warm loading")
    return model,dict(random_actor_sha256=initial,online_actor_sha256=state_sha(model.policy.actor),
                      kl_anchor_sha256=state_sha(model.policy.anchor) if job["method"]=="m2" else None)


def bc_dataset(out, records, seed):
    examples, stages, episode_ids, receipts = [], [], [], []
    n_stages = len(STAGES)
    available = np.zeros((n_stages, 7), dtype=int)
    for row in sorted(records, key=lambda rec: rec["assignment"]["id"]):
        episode_id = row["assignment"]["id"]
        path = out/"episodes"/f"{episode_id:05d}"/"trajectory.npz"
        if sha(path) != row["trajectory_sha256"]:
            raise ValueError(f"source trajectory changed for BC episode {episode_id}")
        with np.load(path, allow_pickle=False) as trajectory:
            actor, masks, labels = (trajectory[k] for k in ("actor", "mask", "label"))
            if (not len(labels) or labels.shape != (len(actor),) or masks.shape != (len(actor), 7)
                    or not ((labels >= 0) & (labels < 7)).all()
                    or not masks[np.arange(len(labels)), labels].all()):
                raise ValueError(f"invalid expert trajectory in episode {episode_id}")
            phase = mission_stages(actor)
            np.add.at(available, (phase, labels), 1)
            indices = episode_indices(phase, labels, seed, episode_id)
            examples.extend(zip(actor[indices], masks[indices], labels[indices], strict=True))
            stages.extend(phase[indices])
            episode_ids.extend([episode_id] * len(indices))
            receipts.append(dict(episode=episode_id, source_sha256=row["trajectory_sha256"],
                                 collected=len(labels), selected_indices=indices.tolist()))
    labels = np.asarray([label for _, _, label in examples])
    stages = np.asarray(stages)
    weights = example_weights(stages, labels, episode_ids)
    selected = np.zeros_like(available)
    weighted = np.zeros_like(available, dtype=float)
    np.add.at(selected, (stages, labels), 1)
    np.add.at(weighted, (stages, labels), weights / weights.sum())
    proof = dict(schema="wing-bc-stage-action-v1", seed=seed, per_episode_cap=EPISODE_SAMPLE_CAP,
                 stages=list(STAGES), columns="teacher action A0..A6", collected=available.tolist(),
                 selected=selected.tolist(), objective_mass=weighted.tolist(), episodes=receipts)
    return examples, weights, proof


def bc_fit(model, out, records, seed, epochs):
    examples, weights, audit = bc_dataset(out, records, seed)
    receipt = out/f"bc-sampling-{len(records):05d}.json"
    if receipt.exists():
        if read(receipt) != audit:
            raise ValueError("BC sampling receipt differs on resume")
    else:
        atomic_json(receipt, audit)
    losses = fit_bc(model.policy, examples, epochs=epochs, seed=seed, sample_weights=weights)
    return dict(examples=len(examples), collected=sum(map(sum, audit["collected"])), epochs=epochs,
                loss_last=losses[-1], sampling=receipt.name, sampling_sha256=sha(receipt))


def ppo_fit(model,out,records,finished,total,seed,*,progress=None):
    # Each wave's behavior stays frozen until all of its preassigned whole episodes finish.
    # Flatten full episodes into a 1-column buffer; true terminal boundaries split GAE.
    n=sum(row["steps"] for row in records)
    buf=TimedBuffer(n,model.observation_space,model.action_space,device=model.device,
                    gamma=model.gamma,gae_lambda=model.gae_lambda,n_envs=1)
    eligible=0
    for row in records:
        path=out/"episodes"/f'{row["assignment"]["id"]:05d}'/"trajectory.npz"
        with np.load(path,allow_pickle=False) as tr:
            k=len(tr["tau_s"])
            obs={a:tr[a] for a in ("actor","critic")}
            masks=tr["mask"]
            actions=tr["action"].astype(np.int64)
            teaches=tr["teacher"]
            expected=((np.arange(k)<row["assignment"]["prefix"]) & (obs["actor"][:,27]==0))
            if not np.array_equal(teaches,expected) or np.any(teaches[1:] & ~teaches[:-1]):
                raise ValueError("teacher rows outside the registered contiguous JSRL prefix")
            tensors={a:torch.as_tensor(v,device=model.device) for a,v in obs.items()}
            with torch.no_grad():
                values=model.policy.predict_values(tensors).flatten()
                law=model.policy.get_distribution(tensors,action_masks=masks)
                logp=law.log_prob(torch.as_tensor(actions,device=model.device))
            for i in range(k):
                done=i+1==k
                buf.add({a:v[i:i+1] for a,v in obs.items()},actions[i:i+1,None],tr["reward"][i:i+1],
                        np.asarray([i==0]),values[i:i+1],logp[i:i+1],action_masks=masks[i:i+1],
                        duration=tr["tau_s"][i:i+1],next_values=[0. if done else float(values[i+1])],
                        terminated=[done],episode_ends=[done],learner=[not teaches[i]])
            eligible+=int((~teaches).sum())
    buf.finish()
    if int(buf.learner.sum())!=eligible:
        raise ValueError("PPO training included non-learner rows")
    model.set_logger(configure(format_strings=[]))
    model.rollout_buffer=buf
    model.num_timesteps+=n
    # All final-wave learner transitions still train PPO with a zero KL coefficient.
    model._current_progress_remaining=wave_progress(finished-len(records),total) if progress is None else progress
    np.random.seed(seed)
    torch.manual_seed(seed)
    model.train()
    return dict(decisions=n,optimizer_rows=eligible,excluded_prefix=n-eligible,
               terminal_zero_bootstraps=len(records),progress=model._current_progress_remaining,
               anchor_beta=model.anchor_beta*model._current_progress_remaining)


def checkpoint(model,out,index):
    path=out/"checkpoints"/f"after-{index:05d}.zip"
    synced_replace(path,lambda f:model.save(f))
    return dict(path=str(path.relative_to(out)),sha256=sha(path),actor_sha256=state_sha(model.policy.actor))


def publish(model,out,name,rng_seed):
    path=out/(name+".zip")
    synced_replace(path,lambda f:model.save(f))
    rng=np.random.default_rng(rng_seed)
    sample=rng.uniform(-1,1,(127,100)).astype("float32")
    masks=np.asarray([[(i>>j)&1 for j in range(7)] for i in range(1,128)],dtype=bool)
    tmp=out/(name+".partial.onnx")
    proof=export_actor(model.policy,tmp,sample,masks)
    onnx=out/(name+".onnx")
    synced_replace(onnx,lambda f:f.write(tmp.read_bytes()))
    tmp.unlink()
    return dict(zip=path.name,zip_sha256=sha(path),onnx=onnx.name,onnx_sha256=sha(onnx),
                actor_sha256=state_sha(model.policy.actor),onnx_parity=proof)
