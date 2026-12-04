"""Resume the preregistered native paired holdout matrix from per-case receipts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from .baselines import BASELINES, Hysteresis, Mode1Shuffle, forward_search
from .control import CRAB, CRUISE, OMNI
from .native import NativeWing
from .route import CONDITIONS, FAMILIES, FIT_SEEDS, HOLDOUT_SEEDS, heldout_fixture

METHODS = BASELINES + ("V4-RL",)
TRACE_COLUMNS = ("time_s", "x_m", "y_m", "yaw_rad", "confirmed_mode", "action", "leg", "station_m",
                 "cross_track_m", "heading_error_rad", "minimum_clearance_m", "handover")
REPRESENTATIVE_SEED = HOLDOUT_SEEDS[0]


def _atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


@lru_cache(maxsize=len(FIT_SEEDS))
def _onnx(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])

    def select(plant, features, *, legal=None):
        legal = (plant.action_mask() if legal is None else legal)[None]
        return int(session.run(["action"], {"public": features[None], "masks": legal})[0][0])

    return select


def _controller(method, model, cache):
    def fixed(action):
        return lambda plant, features: action

    if method == "Mode-1-Shuffle":
        return fixed(CRUISE), Mode1Shuffle(cache)
    if method == "Mode-1-Direct":
        return lambda plant, features: CRAB if plant.leg == len(plant.fixture.deltas) - 1 else CRUISE, None
    if method == "Mode-2-Only":
        return fixed(CRAB), None
    if method == "B2":
        return fixed(OMNI), None
    if method == "B3":
        hysteresis = Hysteresis()
        return lambda plant, features: hysteresis(plant), None
    if method == "B4":
        return lambda plant, features: forward_search(plant), None
    return _onnx(model), None


def _csv(path, columns, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    temp.replace(path)


def group(job):
    output, training, family, seed, methods = job
    cache = {}
    fixture = heldout_fixture(family, seed)
    receipts = []
    for condition, domain in CONDITIONS.items():
        for method in methods:
            for fit_seed in FIT_SEEDS if method == "V4-RL" else (0,):
                tag = f"{family}-{seed}-{condition}-{method}-{fit_seed}"
                file = output / f"{tag}.json"
                model = training / str(fit_seed) / "actor.onnx"
                model_id = hashlib.sha256(model.read_bytes()).hexdigest() if fit_seed else None
                identity = dict(family=family, seed=seed, condition=condition, method=method, fit_seed=fit_seed,
                                source_fingerprint=fixture.fingerprint, model_sha256=model_id)
                if method == "V4-RL":
                    identity["terminal_corridor_alignment"] = True
                if file.exists():
                    previous = json.loads(file.read_text(encoding="utf-8"))
                    if any(previous.get(k) != v for k, v in identity.items()):
                        raise RuntimeError(f"evaluation identity changed at {file}")
                    receipts.append(previous)
                    continue
                policy, planner = _controller(method, model, cache)
                trace = seed == REPRESENTATIVE_SEED and condition in ("nominal", "extreme")
                with NativeWing(fixture, domain, seed, trace=trace, shuffle=planner is not None,
                                adaptive=method == "V4-RL", align_terminal=method == "V4-RL") as plant:
                    while plant.outcome == "live":
                        actor = plant.observe()
                        plant.step(policy(plant, actor), planner=planner)
                    row = identity | plant.result() | dict(switch_events=plant.events)
                    if trace:
                        _csv(output / f"{tag}.csv", TRACE_COLUMNS, plant.trace)
                _atomic_json(file, row)
                receipts.append(row)
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(args.output, args.training, family, seed, args.methods) for seed in HOLDOUT_SEEDS for family in FAMILIES]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(group, job): job for job in jobs}
        for future in as_completed(futures):
            cases = future.result()
            _, _, family, seed, _ = futures[future]
            print(json.dumps(dict(family=family, seed=seed, cases=len(cases),
                                  completed=sum(c["outcome"] == "success" for c in cases),
                                  minimum_gap_m=min(c["min_clearance_m"] for c in cases))), flush=True)


if __name__ == "__main__":
    main()
