"""Matched vector budgets and short native alignment with restartable wave receipts."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing as mp
import os
import time

import numpy as np
import torch

from wing_mj.collect import digest, write_json
from wing_mj.protocol import TEACHER, freeze, seed_for
from .learn import Learner, imitate, masked_log_probs, select, update
from .route import FIT_SEEDS, LEVELS, domain, training_route
from .vector import VectorRoutes

PLANAR, DEMOS, WARMUP, NATIVE = 2_500_000, 250_000, 125_000, 20_000
WAVES, BATCH = 10, 256
ARM_IDS = (1, 2, 3)


def deadline(end):
    if end is not None and time.time() >= end:
        raise TimeoutError("V3 reserved wall-clock window reached")


@lru_cache(maxsize=1)
def _teacher():
    from gate_b.planning.policy import load_policy
    return load_policy(TEACHER)


def teacher_batch(job):
    xx, masks = job
    policy = _teacher()
    return [policy.act(x, m) for x, m in zip(xx, masks, strict=True)]


def expert_data(seed, budget, batch, device, workers, end=None):
    accepted = [[] for _ in LEVELS]
    receipts = []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for level in range(len(LEVELS)):
            env = VectorRoutes(seed, batch, device, workers, bank=1, baseline=True)
            env.level = level
            env.reset(torch.ones(batch, dtype=torch.bool, device=env.device))
            complete = [0] * 7
            episodes = [[] for _ in range(batch)]
            consumed = 0
            quota = (budget * (level + 1)) // len(LEVELS) - (budget * level) // len(LEVELS)
            while consumed < quota:
                deadline(end)
                x, mask, _ = env.observe()
                take = min(batch, quota - consumed)
                features = x[:take].cpu().numpy().copy()
                legal = mask[:take].cpu().numpy().copy()
                baseline = env.old[:take].cpu().numpy().copy()
                chunk = max(4, (take + workers - 1) // workers)
                requests = [(baseline[i:i + chunk], legal[i:i + chunk]) for i in range(0, take, chunk)]
                actions = np.concatenate(list(pool.map(teacher_batch, requests))).astype(np.int64)
                command = torch.full((batch,), -1, device=env.device)
                command[:take] = torch.as_tensor(actions, device=env.device)
                result = env.step(command).cpu().numpy()
                for i in range(take):
                    episode = episodes[i]
                    episode.append((features[i], legal[i], actions[i], float(result[i, 0])))
                    outcome = int(result[i, 2])
                    if outcome:
                        complete[outcome] += 1
                        if outcome == 1:
                            accepted[level].append((sum(r[3] for r in episode), episode))
                        episodes[i] = []
                consumed += take
                env.reset(env.output[:, 2] > 0)
            receipts.append(dict(level=level, used=consumed, outcomes=complete,
                                 truncated=sum(bool(ep) for ep in episodes)))
    kept = []
    for level, episodes in enumerate(accepted):
        episodes.sort(key=lambda x: -x[0])
        selected = episodes[:(len(episodes) + 3) // 4]
        kept.extend(row for _, episode in selected for row in episode)
        receipts[level]["selected"] = len(selected)
        receipts[level]["selected_return_floor"] = selected[-1][0] if selected else None
    if not kept:
        raise RuntimeError(f"no safe completed expert trajectory qualified for SFT: {receipts}")
    xx, mask, action, _ = zip(*kept)
    return (torch.from_numpy(np.stack(xx)), torch.from_numpy(np.stack(mask)), torch.tensor(action)), dict(
        interactions=budget, levels=receipts, transitions=len(kept), teacher_sha256=digest(TEACHER))


def vector_update(model, optimizer, seed, budget, level, batch, device, workers, *,
                  bank, warm=False, start=0, total=0, end=None):
    env = VectorRoutes(seed, batch, device, workers, bank=bank, auxiliary=model.aux is not None and not warm)
    env.level = level
    env.reset(torch.ones(batch, dtype=torch.bool, device=env.device))
    used, outcomes, physics_ticks, aux_count = 0, np.zeros(7, dtype=int), 0, 0
    step_index = torch.arange(batch, device=env.device)
    rows, dense = [], []
    finished = None
    while used < budget:
        deadline(end)
        x, m, c = env.observe()
        active = step_index < budget - used
        with torch.no_grad():
            act, old = select(model, x, m, env.rng)
            values = model.value(x, c)
        result = env.step(torch.where(active, act, -1))
        reason = result[:, 2]
        done = reason > 0
        rows.append((x.clone(), m, c.clone(), act, old, result[:, 0].clone(), result[:, 1].clone(),
                     done, values, active))
        if env.auxiliary:
            lanes, stamps = torch.where(torch.arange(env.dense.shape[1], device=env.device)[None] <
                                       result[:, 4, None])
            dense.append((x[:, -80:].contiguous().cpu(), env.dense[lanes, stamps].cpu().half(), lanes.cpu()))
        used += min(batch, budget - used)
        outcomes += torch.bincount(reason[done].long(), minlength=7).cpu().numpy()
        physics_ticks += int(result[:, 4].sum().item())
        env.reset(done)
        if len(rows) == 24 or used == budget:
            with torch.no_grad():
                nx, _, nc = env.observe()
                bootstrap = model.value(nx, nc)
            beta = .10 * max(0., 1 - (start + used) / total) if total and model.anchor is not None else 0.
            finished = update(model, optimizer, rows, bootstrap, env.rng, warming=warm, beta=beta, dense=dense)
            aux_count += finished["aux_samples"]
            rows.clear()
            dense.clear()
    return dict(interactions=used, physics_ticks=physics_ticks, outcomes=outcomes.tolist(),
                dense_samples=aux_count, optimizer=finished, route_bank=env.fingerprints)


@torch.no_grad()
def validation(model, seed, level, device, workers, episodes=64, end=None):
    env = VectorRoutes(seed_for(seed, "v3-source-validation"), episodes, device, workers, bank=31)
    env.level = level
    live = torch.ones(episodes, dtype=torch.bool, device=env.device)
    env.reset(live)
    causes = torch.zeros(episodes, device=env.device)
    stages = torch.zeros_like(causes)
    minimum = torch.ones_like(causes) * 100
    for _ in range(800):
        if not live.any():
            break
        deadline(end)
        x, mask, _ = env.observe()
        action = masked_log_probs(model.actor(x), mask).argmax(-1)
        out = env.step(torch.where(live, action, -1))
        minimum = torch.where(live, torch.minimum(minimum, out[:, 3]), minimum)
        stages = torch.where(live, out[:, 6], stages)
        causes = torch.where(live, out[:, 2], causes)
        live = live & (out[:, 2] == 0)
    return dict(episodes=episodes, completion=float((causes == 1).float().mean()),
                mean_progress=float(stages.mean()), min_clearance=float(minimum.min()),
                unfinished=int(live.sum()))


def _model_state(model):
    return {k: value.detach().cpu() for k, value in model.state_dict().items()}


def wave(folder, model, optimizer, parent, expected, spec, run):
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(spec, parent=parent)
    receipt = folder / "wave.json"
    payload = folder / "checkpoint.pt"
    if receipt.exists():
        saved = json.loads(receipt.read_bytes())
        if (saved["inputs"] != identity or saved["checkpoint_sha256"] != digest(payload) or
                saved["output"]["interactions"] != expected):
            raise RuntimeError(f"checkpoint provenance or quota differs: {folder}")
        state = torch.load(payload, map_location=next(model.parameters()).device, weights_only=True)
        if model.anchor is None and any(k.startswith("anchor.") for k in state["model"]):
            model.freeze_anchor()
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        return saved
    began = time.monotonic()
    output = run()
    if output["interactions"] != expected:
        raise ValueError("collector did not charge the registered quota")
    temp = payload.with_suffix(".tmp")
    torch.save(dict(model=_model_state(model), optimizer=optimizer.state_dict()), temp)
    os.replace(temp, payload)
    result = dict(inputs=identity, output=output, checkpoint_sha256=digest(payload),
                  wall_s=time.monotonic() - began)
    write_json(receipt, result)
    print(json.dumps(dict(wave=str(folder), interactions=expected, wall_s=result["wall_s"],
                          validation=output.get("validation"), outcomes=output.get("outcomes"))), flush=True)
    return result


def _native_rollout(job):
    from .native import NativeRoute

    torch.set_num_threads(1)
    arm, seed, level, model_state, quota, end = job
    model = Learner(arm, seed)
    model.load_state_dict(model_state)
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    rows, dense, episodes, outcomes, frames = [], [], 0, [0] * 7, 0
    while len(rows) < quota:
        deadline(end)
        rollout_seed = seed_for(seed, "v3-native-rollout", episodes)
        episodes += 1
        ref = training_route(rollout_seed, level)
        settings = domain(rollout_seed, level, native=True)
        with NativeRoute(ref, settings, rollout_seed) as plant:
            while len(rows) < quota and not plant.outcome:
                deadline(end)
                x, mask, _ = plant.observe()
                critic = plant.critic()
                xx, mm, c = torch.from_numpy(x[None]), torch.from_numpy(mask[None]), torch.from_numpy(critic[None])
                with torch.no_grad():
                    action, old = select(model, xx, mm, generator)
                    value = model.value(xx, c)
                result = plant.step(int(action.item()), auxiliary=arm == 3)
                frames += len(result.dense)
                if plant.outcome:
                    outcomes[plant.outcome] += 1
                rows.append((x, mask, critic, int(action), float(old), result.reward, result.tau,
                             bool(plant.outcome), float(value)))
                if arm == 3:
                    dense.append(result.dense)
            if plant.outcome:
                tail = 0.
            else:
                x, _, _ = plant.observe()
                with torch.no_grad():
                    tail = float(model.value(torch.from_numpy(x[None]), torch.from_numpy(plant.critic()[None])))
    return rows, dense, tail, outcomes, frames


def native_update(model, optimizer, arm, seed, budget, level, pool, workers, end):
    from gate_b.reward import GAMMA

    device = next(model.parameters()).device
    state = {k: v for k, v in _model_state(model).items() if not k.startswith("anchor.")}
    parts = min(workers, budget)
    quota = [budget * (i + 1) // parts - budget * i // parts for i in range(parts)]
    jobs = [(arm, seed_for(seed, "v3-native-worker", i), level, state, q, end) for i, q in enumerate(quota)]
    inputs = list(pool.map(_native_rollout, jobs))
    time_rows, aux = [], []
    for t in range(max(quota)):
        batch = []
        for trace, dense, tail, _, _ in inputs:
            if t >= len(trace):
                batch.append((*trace[-1][:5], 0., .02, True, 0., False))
                continue
            x, mask, critic, action, old, reward, tau, done, value = trace[t]
            cutoff = t == len(trace) - 1 and not done
            if cutoff:
                reward += GAMMA ** tau * tail
            batch.append((x, mask, critic, action, old, reward, tau, done or cutoff, value, True))
            if dense and len(dense[t]):
                aux.append((torch.from_numpy(x[-80:][None]), torch.from_numpy(dense[t]).half(),
                            torch.zeros(len(dense[t]), dtype=torch.long)))
        time_rows.append(tuple(torch.as_tensor(np.stack(a), device=device,
                                                dtype=(torch.float32 if j in (0, 2, 4, 5, 6, 8) else None))
                               for j, a in enumerate(zip(*batch))))
    rng = torch.Generator(device=device).manual_seed(seed)
    result = update(model, optimizer, time_rows, torch.zeros(parts, device=device), rng, dense=aux)
    return dict(interactions=budget, outcomes=np.sum([v[3] for v in inputs], axis=0).tolist(),
                dense_samples=sum(v[4] for v in inputs), optimizer=result)


def run_seed(root, seed, *, batch, device, workers, end=None, smoke=False, source_id=None):
    if (seed in FIT_SEEDS) == smoke:
        raise ValueError("the pilot and registered formal seeds must be distinct")
    torch.set_num_threads(1)
    root.mkdir(parents=True, exist_ok=True)
    n_vectors, demo_steps, warm_steps, native_steps, waves = (
        (4800, 3600, 240, 8, 2) if smoke else (PLANAR, DEMOS, WARMUP, NATIVE, WAVES))
    models = [Learner(arm, seed).to(device) for arm in ARM_IDS]
    optimizers = [torch.optim.Adam(model.parameters(), lr=3.e-4) for model in models]
    parents = [None, None, None]
    expert_path = root / "expert.pt"
    fit_spec = dict(seed=seed, batch=batch, device=device, workers=workers, smoke=smoke, source_id=source_id)
    freeze(root / "fit.json", fit_spec)

    def initialize(arm):
        source_path = root / "expert.json"
        if source_path.is_file():
            source = json.loads(source_path.read_bytes())
            if source["sha256"] != digest(expert_path) or source["interactions"] != demo_steps:
                raise ValueError("expert source changed")
            examples = torch.load(expert_path, map_location="cpu", weights_only=True)
        else:
            examples, source = expert_data(seed, demo_steps, batch, device, workers, end=end)
            temporary = expert_path.with_suffix(".tmp")
            torch.save(examples, temporary)
            os.replace(temporary, expert_path)
            source["sha256"] = digest(expert_path)
            write_json(source_path, source)
        loss = imitate(models[arm-1], examples, device, seed)
        return dict(interactions=demo_steps, source=source, losses=loss)

    for arm in (2, 3):
        model, optimizer = models[arm-1], optimizers[arm-1]
        directory = root / f"arm-{arm}"
        got = wave(directory / "sft", model, optimizer, None, demo_steps,
                   dict(stage="sft", **fit_spec), lambda: initialize(arm))
        parents[arm-1] = got["checkpoint_sha256"]
        got = wave(directory / "warmup", model, optimizer, parents[arm-1], warm_steps,
                   dict(stage="critic", **fit_spec), lambda: vector_update(
                       model, optimizer, seed, warm_steps, 0, batch, device, workers, bank=2, warm=True, end=end))
        parents[arm-1] = got["checkpoint_sha256"]

    level = streak = 0
    for n in range(waves):
        status = []
        for arm in ARM_IDS:
            model, optimizer = models[arm-1], optimizers[arm-1]
            total = n_vectors if arm == 1 else n_vectors - demo_steps - warm_steps
            lo, hi = n * total // waves, (n + 1) * total // waves
            path = root / f"arm-{arm}" / f"planar-{n+1:02d}"

            def collect_wave():
                result = vector_update(model, optimizer, seed, hi-lo, level, batch, device, workers, bank=n+3,
                                       start=lo, total=total, end=end)
                result["validation"] = validation(model, seed, level, device, workers,
                                                  episodes=2 if smoke else 64, end=end)
                return result

            got = wave(path, model, optimizer, parents[arm-1], hi-lo,
                       dict(stage="ppo", index=n, level=level, **fit_spec), collect_wave)
            parents[arm-1] = got["checkpoint_sha256"]
            status.append(got["output"]["validation"]["completion"])
        streak = streak + 1 if min(status) >= .80 else 0
        if streak == 2 and level < len(LEVELS) - 1:
            level, streak = level + 1, 0

    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for arm in ARM_IDS:
            model, optimizer = models[arm-1], optimizers[arm-1]
            native_waves = 1 if smoke else WAVES
            directory = root / f"arm-{arm}"
            for n in range(native_waves):
                n_steps = ((n+1) * native_steps) // native_waves - (n * native_steps) // native_waves
                got = wave(directory / f"native-{n+1:02d}", model, optimizer, parents[arm-1], n_steps,
                           dict(stage="native", index=n, level=level, **fit_spec),
                           lambda: native_update(model, optimizer, arm, seed_for(seed, "align", n),
                                                 n_steps, level, pool, workers, end))
                parents[arm-1] = got["checkpoint_sha256"]
            env = VectorRoutes(seed, 96, device, workers, bank=40)
            x, m, _ = env.observe()
            path, receipt = directory / "actor.onnx", directory / "export.json"
            if receipt.exists():
                old = json.loads(receipt.read_bytes())
                if old["checkpoint_sha256"] != parents[arm-1] or old["onnx_sha256"] != digest(path):
                    raise ValueError("export does not match its final fit")
            else:
                deadline(end)
                parity = model.publish(path, x.cpu().numpy(), m.cpu().numpy())
                write_json(receipt, dict(checkpoint_sha256=parents[arm-1], onnx_sha256=digest(path), parity=parity))
    return parents
