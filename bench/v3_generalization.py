"""Preregister, profile, train and evaluate the three-seed V3 campaign (WSL)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch

from wing_mj.collect import controller, digest, write_json
from wing_mj.protocol import freeze
from wing_mj.v3.evaluate import assignments, evaluate, pilot_case, wing_reference
from wing_mj.v3.learn import Learner
from wing_mj.v3.report import render
from wing_mj.v3.route import CONDITIONS, FIT_SEEDS, TARGET_SEEDS, target_route
from wing_mj.v3.train import ARM_IDS, BATCH, DEMOS, NATIVE, PLANAR, WARMUP
from wing_mj.v3.train import deadline, native_update, run_seed, vector_update
from wing_mj.v3.vector import VectorRoutes

ROOT = Path(__file__).resolve().parents[1]
PILOT_SEED = 31101
HARD_CAP_S = 8 * 3600
PILOT_S = 30 * 60
# V2's paired native wing set recorded 132 receipts in 33.5 minutes.
WING_WALL_SECONDS_PER_CASE = 33.5 * 60 / 132


def register(root, batch, workers):
    paths = sorted((ROOT / "wing_mj/v3").glob("*.py"))
    paths.extend([ROOT / "wing_mj/v3/vector.cc", Path(__file__).resolve()])
    source = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    source_id = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    manifest = dict(fit_seeds=list(FIT_SEEDS), heldout_seeds=list(TARGET_SEEDS),
                    target_fingerprints={f"{k}-{s}": target_route(k, s).fingerprint
                                         for k in "ABC" for s in TARGET_SEEDS},
                    wing_fingerprint=wing_reference().fingerprint,
                    conditions={k: list(v) for k, v in CONDITIONS.items()}, cases=list(assignments()),
                    planar_per_arm=PLANAR, native_per_arm=NATIVE, expert_charge=DEMOS,
                    critic_warmup_charge=WARMUP, source=source, source_id=source_id,
                    batch=batch, workers=workers, wall_time_limit_s=HARD_CAP_S)
    freeze(root / "protocol.json", manifest)
    return source_id


def profile(root, source_id, workers, batch, end):
    path = root / "budget.json"
    if path.is_file():
        result = json.loads(path.read_bytes())
        if result["source_id"] != source_id:
            raise ValueError("source changed after the pilot")
        return result
    started = time.monotonic()
    trial = root / "pilot"
    run_seed(trial, PILOT_SEED, batch=8, device="cuda", workers=min(workers, 4),
             end=end, smoke=True, source_id=source_id)
    smoke_outputs = []
    vector_rate, native_rate = {}, {}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for arm in ARM_IDS:
            torch.set_num_threads(1)
            learner = Learner(arm, PILOT_SEED).cuda()
            path_fit = trial / f"arm-{arm}" / "native-01/checkpoint.pt"
            model = torch.load(path_fit, map_location="cuda", weights_only=True)["model"]
            if arm > 1:
                learner.freeze_anchor()
            learner.load_state_dict(model)
            optimizer = torch.optim.Adam(learner.parameters(), lr=3.e-4)
            deadline(end)
            t0 = time.monotonic()
            vector_size = 12_288
            planar = vector_update(learner, optimizer, PILOT_SEED, vector_size, 1, batch,
                                   "cuda", workers, bank=60, start=0, total=vector_size + 1, end=end)
            vector_rate[str(arm)] = (time.monotonic()-t0) / vector_size
            deadline(end)
            t0 = time.monotonic()
            native_size = 144
            native = native_update(learner, optimizer, arm, PILOT_SEED, native_size, 1, pool, workers, end)
            native_rate[str(arm)] = (time.monotonic()-t0) / native_size
            smoke_outputs.append(dict(arm=arm, vector_interactions=planar["interactions"],
                                      native_interactions=native["interactions"], native_outcomes=native["outcomes"]))

        jobs = []
        for i in range(workers * 2):
            arm = 1 + i % 3
            case = dict(method=f"Arm-{arm}", topology="source", scenario=PILOT_SEED + 100 + i, level=i % 3)
            jobs.append((case, trial / f"arm-{arm}/actor.onnx", end))
        t0 = time.monotonic()
        evaluation = list(pool.map(pilot_case, jobs))
        eval_s = time.monotonic() - t0
    source = json.loads((trial / "expert.json").read_bytes())
    expert_wall = json.loads((trial / "arm-2/sft/wave.json").read_bytes())["wall_s"]
    vector_s = (vector_rate["1"] * PLANAR +
                sum(vector_rate[str(arm)] * (PLANAR - DEMOS) for arm in (2, 3))) * len(FIT_SEEDS)
    native_s = sum(native_rate.values()) * NATIVE * len(FIT_SEEDS)
    expert_s = expert_wall / source["interactions"] * DEMOS * len(FIT_SEEDS)
    corridor_s = eval_s / len(evaluation) * sum(c["topology"] != "D" for c in assignments())
    wing_s = WING_WALL_SECONDS_PER_CASE * sum(c["topology"] == "D" for c in assignments())
    remaining_s = vector_s + native_s + expert_s + corridor_s + wing_s + 240
    result = dict(source_id=source_id, projected_hours=(remaining_s + time.monotonic() - started) / 3600,
                  remaining_s=remaining_s, elapsed_s=time.monotonic()-started, vector_s=vector_s,
                  native_s=native_s, expert_s=expert_s, corridor_eval_s=corridor_s, wing_eval_s=wing_s,
                  reserve_s=240, vector_seconds_per_macro=vector_rate, native_seconds_per_macro=native_rate,
                  native_pilot=smoke_outputs, expert=source, evaluation_cases=len(evaluation))
    write_json(path, result)
    print(json.dumps({k: result[k] for k in ("projected_hours", "elapsed_s", "vector_s", "native_s",
                                            "expert_s", "corridor_eval_s", "wing_eval_s")}), flush=True)
    return result


def latency_suite(root, workers, end):
    env = VectorRoutes(PILOT_SEED, 384, device="cpu", threads=workers, bank=51)
    public, masks, _ = env.observe()
    samples, bits = public.numpy(), masks.numpy()
    graphs = {f"Arm-{arm}/{fit}": controller(str(root / "fits" / str(fit) / f"arm-{arm}/actor.onnx"))
              for fit in FIT_SEEDS for arm in ARM_IDS}
    results = {key: [] for key in graphs}
    for _ in range(3):
        for x, m in zip(samples, bits, strict=True):
            deadline(end)
            for name, graph in graphs.items():
                start = time.perf_counter_ns()
                graph.run(None, {"public": x[None], "masks": m[None]})
                results[name].append((time.perf_counter_ns() - start) / 1.e6)
    return {name: dict(calls=len(data), p50_ms=float(np.quantile(data, .5)),
                       p95_ms=float(np.quantile(data, .95))) for name, data in results.items()}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("register", "pilot", "run", "report"))
    cli.add_argument("--run-root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--batch", type=int, default=BATCH)
    args = cli.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    run = args.run_root.resolve()
    if run.is_relative_to(ROOT):
        cli.error("store simulation artifacts outside the Git checkout")
    run.mkdir(parents=True, exist_ok=True)
    source_id = register(run, args.batch, args.workers)
    if args.stage == "register":
        return 0
    if args.stage == "report":
        return report(run, args.workers)
    window_path = run / "window.json"
    if window_path.is_file():
        limit = json.loads(window_path.read_bytes())
    else:
        limit = dict(started=time.time(), max_s=HARD_CAP_S)
        freeze(window_path, limit)
    end = limit["started"] + limit["max_s"]
    budget = profile(run, source_id, args.workers, args.batch, min(end, limit["started"] + PILOT_S))
    if args.stage == "pilot":
        return 0
    if time.time() + budget["remaining_s"] > end and not (run / "admitted.json").is_file():
        print("V3 projected completion exceeds the registered 8 hour window. No formal training started.",
              flush=True)
        return 2
    freeze(run / "admitted.json", dict(source_id=source_id, window=limit))
    for seed in FIT_SEEDS:
        deadline(end)
        run_seed(run / "fits" / str(seed), seed, batch=args.batch, device="cuda", workers=args.workers,
                 end=end, source_id=source_id)
    evaluate(run, args.workers, end)
    return report(run, args.workers, end)


def report(run, workers, end=None):
    timing = latency_suite(run, workers, end)
    target = ROOT / "artifacts/v3-generalization"
    result = render(run, target, ROOT / "docs/v3_generalization_sft_report.md", timing)
    print(f"V3 paired safety gate: {result['safety_gate']}", flush=True)
    return 0 if result["safety_gate"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
