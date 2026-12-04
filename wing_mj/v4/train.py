"""Three-seed Arm-2 training with an isolated source curriculum and native alignment."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gate_b.learning.policy import DeployActor
from wing_mj.v3.learn import masked_log_probs, select, update
from .control import MODES, expert
from .observation import WIDTH
from .planar import PlanarWing
from .route import FAMILIES, FIT_SEEDS, FLOOR, LEVELS, source_domain, source_fixture

HISTORY_SLICE = slice(117, 213)
ACTIONS = len(MODES)


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = nn.Sequential(nn.Linear(96, 32), nn.Tanh())
        self.policy = nn.Sequential(nn.Linear(WIDTH - 96 + 32, 96), nn.Tanh(),
                                    nn.Linear(96, 64), nn.Tanh(), nn.Linear(64, ACTIONS))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=.01 if module is self.policy[-1] else 1.414)
                nn.init.zeros_(module.bias)

    def forward(self, public):
        history = self.history(public[..., HISTORY_SLICE])
        return self.policy(torch.cat((public[..., :HISTORY_SLICE.start], public[..., HISTORY_SLICE.stop:], history), -1))


class Learner(nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.actor = Actor()
        self.critic = nn.Sequential(nn.Linear(WIDTH + 4, 96), nn.Tanh(), nn.Linear(96, 64),
                                    nn.Tanh(), nn.Linear(64, 1))
        self.anchor = None

    def value(self, public, privileged):
        return self.critic(torch.cat((public, privileged), -1)).squeeze(-1)


def mask_for(features):
    """Fail closed on a missing public frame. Motion gets a common swept envelope."""
    return np.array([features[8] > .5] * (ACTIONS - 1) + [True])


def _world(family, seed, difficulty, native):
    fixture = source_fixture(family, seed, difficulty)
    domain = source_domain(seed, difficulty)
    if native:
        from .native import NativeWing

        return NativeWing(fixture, domain, seed)
    return nullcontext(PlanarWing(fixture, domain, seed))


def _specs(count, seed, phase, level):
    rng = np.random.default_rng(np.random.SeedSequence([seed, phase, level]))
    scenes = [int(seed) * 10**10 + phase * 10**6 + level * 10**5 + i + 100_000_000
              for i in rng.choice(80_000, size=count, replace=False)]
    return [(FAMILIES[i % len(FAMILIES)], case, level) for i, case in enumerate(scenes)]


def _teacher_episode(spec):
    with _world(*spec, False) as env:
        rows, score = [], 0.
        while env.outcome == "live":
            x = env.observe()
            a = expert(env.fixture, env.current, env.leg)
            value, _, _ = env.step(a)
            score += value
            rows.append((x, mask_for(x), a))
        return env.outcome, env.minimum, score, rows


def _sft(model, seed, episodes):
    selected, receipts = [], []
    for level in LEVELS:
        group = {family: [] for family in FAMILIES}
        outcomes = Counter()
        for spec in _specs(episodes, seed, 1, level):
            result, minimum, score, rows = _teacher_episode(spec)
            outcomes[result] += 1
            if result == "success" and minimum >= FLOOR:
                group[spec[0]].append((score, rows))
        for family, successes in group.items():
            winners = sorted(successes, key=lambda run: -run[0])[:(len(successes) + 3) // 4]
            if not winners:
                raise RuntimeError(f"no safe successful expert example for {family}, curriculum level {level}: {outcomes}")
            selected.extend(row for _, rows in winners for row in rows)
            receipts.append(dict(level=level, family=family, successful_episodes=len(successes),
                                 top_quartile_kept=len(winners), cutoff_return=winners[-1][0],
                                 all_family_outcomes=dict(outcomes)))
    x, mask, a = zip(*selected, strict=True)
    data = torch.from_numpy(np.stack(x)), torch.from_numpy(np.stack(mask)), torch.tensor(a)
    rng = torch.Generator().manual_seed(seed + 29)
    opt = torch.optim.Adam(model.actor.parameters(), lr=.001)
    weight = torch.bincount(data[2], minlength=ACTIONS).clamp_min(1).float().rsqrt()
    for _ in range(28):
        for idx in torch.randperm(len(a), generator=rng).split(128):
            xx, mm, aa = (d[idx] for d in data)
            loss = F.nll_loss(masked_log_probs(model.actor(xx), mm), aa, weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.actor.parameters(), .5)
            opt.step()
    model.anchor = deepcopy(model.actor).eval().requires_grad_(False)
    with torch.no_grad():
        accuracy = (masked_log_probs(model.actor(data[0]), data[1]).argmax(-1) == data[2]).float().mean()
    return data, dict(transitions=len(a), examples=receipts, fit_accuracy=float(accuracy),
                      class_counts=torch.bincount(data[2], minlength=ACTIONS).tolist())


def _rollout(model, rng, specs, *, native=False, greedy=False):
    rows, outcomes, modes = [], Counter(), Counter()
    minimum, switches, total, total_score = float("inf"), 0, 0, 0.
    for spec in specs:
        with _world(*spec, native) as env:
            while env.outcome == "live":
                features = env.observe()
                xx = torch.from_numpy(features[None])
                mm = torch.from_numpy(mask_for(features)[None])
                cc = torch.from_numpy(env.critic()[None])
                with torch.no_grad():
                    if greedy:
                        logits = masked_log_probs(model.actor(xx), mm)
                        act = logits.argmax(-1)
                        old = logits.gather(1, act[:, None]).squeeze(1)
                    else:
                        act, old = select(model, xx, mm, rng)
                    value = model.value(xx, cc)
                result, dt, changes = env.step(int(act.item()))
                outcomes[env.outcome] += int(env.outcome != "live")
                terminal = torch.tensor([env.outcome != "live"])
                rows.append((xx, mm, cc, act, old, torch.tensor([result], dtype=torch.float32),
                             torch.tensor([dt], dtype=torch.float32), terminal, value, torch.ones_like(terminal)))
                total_score += result
                switches += changes
            total += 1
            minimum = min(minimum, env.exam.minimum if native else env.minimum)
            if native:
                modes.update(env.mode_steps)
    return rows, dict(episodes=total, outcomes={k: v for k, v in outcomes.items() if v}, transitions=len(rows),
                      minimum_gap_m=minimum, confirmed_switches=switches, sum_return=total_score,
                      native_mode_steps=dict(modes))


def _deploy(model, path, features, masks):
    import onnx
    import onnxruntime as ort

    actor = DeployActor(deepcopy(model.actor).cpu().eval())
    with torch.no_grad():
        expected, choices = actor(features, masks)
        torch.onnx.export(actor, (features[:1], masks[:1]), str(path), opset_version=17, dynamo=False,
                          input_names=["public", "masks"], output_names=["probabilities", "action"],
                          dynamic_axes={name: {0: "n"} for name in ("public", "masks", "probabilities", "action")})
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    if [i.name for i in graph.graph.input] != ["public", "masks"] or any(
            "critic" in i.name or "anchor" in i.name for i in graph.graph.initializer):
        raise RuntimeError("V4 deployment includes a privileged input or parameter")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    predicted, selected = session.run(None, dict(public=features.numpy(), masks=masks.numpy()))
    np.testing.assert_allclose(predicted, expected.numpy(), atol=1e-6, rtol=3e-6)
    np.testing.assert_array_equal(selected, choices.numpy())
    assert np.count_nonzero(predicted[~masks.numpy()]) == 0
    return dict(rows=len(choices), same_actions=len(choices), observation_width=WIDTH, actions=ACTIONS,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), max_probability_error=float(
                    np.max(abs(predicted - expected.numpy()))))


def _write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def fit(job):
    seed, output, demo_count, waves, wave_count, alignment_count = job
    torch.set_num_threads(1)
    output = output / str(seed)
    output.mkdir(parents=True, exist_ok=True)
    model = Learner(seed)
    rng = torch.Generator().manual_seed(seed + 71)
    demos, sft = _sft(model, seed, demo_count)
    receipt = dict(seed=seed, sft=sft, warmups=[], ppo=[], alignment=[])
    print(json.dumps(dict(seed=seed, stage="sft", success=sft["fit_accuracy"], rows=sft["transitions"])), flush=True)
    opt = torch.optim.Adam([dict(params=model.actor.parameters(), lr=5e-5),
                            dict(params=model.critic.parameters(), lr=.001)])
    original = deepcopy(model.actor.state_dict())
    for level in LEVELS:
        rows, summary = _rollout(model, rng, _specs(10, seed, 2, level))
        summary["optimizer"] = update(model, opt, rows, torch.zeros(1), rng, warming=True)
        receipt["warmups"].append(summary)
    if not all(torch.equal(t, model.actor.state_dict()[name]) for name, t in original.items()):
        raise RuntimeError("actor changed during critic warmup")

    level = 0
    for wave in range(waves):
        rows, summary = _rollout(model, rng, _specs(wave_count, seed, 10 + wave, level))
        beta = .10 * (1. - (wave + 1.) / waves)
        summary["optimizer"] = update(model, opt, rows, torch.zeros(1), rng, beta=beta)
        _, validation = _rollout(model, rng, _specs(10, seed, 100 + wave, level), greedy=True)
        summary.update(level=level, validation=validation)
        receipt["ppo"].append(summary)
        if (validation["outcomes"].get("success", 0) >= .80 * validation["episodes"]
                and validation["minimum_gap_m"] >= FLOOR):
            level = min(LEVELS[-1], level + 1)
        _write(output / "training.json", receipt)
        print(json.dumps(dict(seed=seed, stage="ppo", wave=wave, next_level=level, **summary)), flush=True)

    for wave in range(2):
        rows, summary = _rollout(model, rng, _specs(alignment_count, seed, 150 + wave, LEVELS[-1]), native=True)
        summary["optimizer"] = update(model, opt, rows, torch.zeros(1), rng, beta=0.)
        receipt["alignment"].append(summary)
        print(json.dumps(dict(seed=seed, stage="native_alignment", wave=wave, **summary)), flush=True)
    native, validation = _rollout(model, rng, _specs(10, seed, 199, LEVELS[-1]), native=True, greedy=True)
    receipt["native_validation"] = validation
    torch.save(model.actor.state_dict(), output / "actor.pt")
    validate_x = torch.cat([demos[0], *(row[0] for row in native)])
    validate_m = torch.cat([demos[1], *(row[1] for row in native)])
    receipt["onnx"] = _deploy(model, output / "actor.onnx", validate_x, validate_m)
    _write(output / "training.json", receipt)
    print(json.dumps(dict(seed=seed, stage="exported", validation=validation, onnx=receipt["onnx"])), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=FIT_SEEDS)
    parser.add_argument("--demo-episodes-per-level", type=int, default=50)
    parser.add_argument("--waves", type=int, default=8)
    parser.add_argument("--wave-episodes", type=int, default=20)
    parser.add_argument("--alignment-episodes", type=int, default=10)
    args = parser.parse_args()
    if args.waves < 3 or min(args.demo_episodes_per_level, args.wave_episodes, args.alignment_episodes) < 5:
        parser.error("training requires distinct episodes across all five families and at least three PPO waves")
    if any(seed not in FIT_SEEDS for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("use distinct registered V4 training seeds")
    jobs = [(seed, args.output, args.demo_episodes_per_level, args.waves,
             args.wave_episodes, args.alignment_episodes) for seed in args.seeds]
    with ProcessPoolExecutor(len(jobs), mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(fit, jobs))


if __name__ == "__main__":
    main()
