"""Award imitation and PPO updates only to eligible source episode rows."""
import hashlib

import numpy as np
import torch
from stable_baselines3.common.logger import configure

from .episode_store import atomic_json, read, sha, synced_replace
from .export import export_actor
from .imitation import EPISODE_SAMPLE_CAP, STAGES, episode_indices, example_weights, fit_bc, mission_stages
from .smdp_ppo import TimedBuffer

def wave_progress(episode_id,total):
    """Fraction of KL/prefix strength left at the start of a registered three-slot wave."""
    last_wave=(total-1)//3
    if not 0<=episode_id<total:
        raise ValueError("episode outside registered wave schedule")
    if last_wave==0:
        return 0.  # A one-wave diagnostic is already the final wave.
    return (last_wave-episode_id//3)/last_wave


def state_sha(module):
    h=hashlib.sha256()
    for name,t in sorted(module.state_dict().items()):
        h.update(name.encode()+b"\0"+t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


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


def publish(model,out,name,rng_seed):
    path=out/(name+".zip")
    synced_replace(path,lambda f:model.save(f))
    rng=np.random.default_rng(rng_seed)
    sample=rng.uniform(-1,1,(127,*model.observation_space["actor"].shape)).astype("float32")
    masks=np.asarray([[(i>>j)&1 for j in range(7)] for i in range(1,128)],dtype=bool)
    tmp=out/(name+".partial.onnx")
    proof=export_actor(model.policy,tmp,sample,masks)
    onnx=out/(name+".onnx")
    synced_replace(onnx,lambda f:f.write(tmp.read_bytes()))
    tmp.unlink()
    return dict(zip=path.name,zip_sha256=sha(path),onnx=onnx.name,onnx_sha256=sha(onnx),
                actor_sha256=state_sha(model.policy.actor),onnx_parity=proof)
