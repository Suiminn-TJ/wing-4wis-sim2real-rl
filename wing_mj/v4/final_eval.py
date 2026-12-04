"""Native paired benchmark with time-resolved steering and trajectory receipts."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from gate_b.native import AllocationRejected, allocate
from gate_b.safety import SteeringSafety
from wing_mj.v3.route import wrap
from .control import CRUISE
from .evaluate import _atomic_json, _controller, _csv
from .native import NativeWing
from .route import CONDITIONS, FAMILIES, FIT_SEEDS, HOLDOUT_SEEDS, heldout_fixture

METHODS = ("Mode-1-Only", "Mode-1-Shuffle", "Mode-2-Only", "B2",
           "Mode-1-Direct", "B3", "B4", "V4-RL (PPO)")
RL = METHODS[-1]
SCENES = FAMILIES + ("D",)
TRACE_COLUMNS = ("time_s", "duration_s", "x_m", "y_m", "yaw_rad", "confirmed_mode", "leg",
                 "station_m", "cross_track_m", "heading_error_rad", "clearance_m",
                 "decoupling_rad", "handover")


def percentiles(values):
    if not len(values):
        return None, None
    return tuple(map(float, np.percentile(values, [50, 95])))


def weighted_p95(values, weights):
    ordered = np.argsort(values)
    ranked = np.cumsum(weights[ordered])
    return float(values[ordered[np.searchsorted(ranked, ranked[-1] * .95)]])


class RunTelemetry:
    def __init__(self):
        self.tape = []
        self.steering = SteeringSafety()
        self.decisions, self.inference = [], []
        self.rejected_allocations = 0

    def sample(self, time, duration, pose, mode, leg, station, lateral, yaw, gap, decoupling, handover):
        self.tape.append((time, duration, *pose, mode, leg, station, lateral, yaw, gap, decoupling, handover))

    def wheels(self, time, reference, angles, forwarded, previous):
        raw = None
        if forwarded is not None:
            try:
                raw, _ = allocate(forwarded, previous)
            except AllocationRejected:
                self.rejected_allocations += 1
        self.steering.update(time, reference, angles, raw)

    def summary(self, events):
        values = np.asarray([row[:12] for row in self.tape], dtype=float)
        _, weight, _, _, _, _, _, _, lateral, yaw, _, _ = values.T
        d50, d95 = percentiles(np.asarray(self.decisions) / 1e6)
        i50, i95 = percentiles(np.asarray(self.inference) / 1e6)
        steering = self.steering.summary()
        ineffective = set()
        times = values[:, 0]
        for i, (before, after) in enumerate(zip(events, events[1:])):
            if ({before["before"], before["after"]} != {3, 5} or after["after"] != before["before"]
                    or before["leg"] != after["leg"] or after["sim_s"] - before["sim_s"] > 1.8):
                continue
            a, b = np.minimum(len(values) - 1, np.searchsorted(times, [before["sim_s"], after["sim_s"]]))
            if (abs(wrap(values[b, 4] - values[a, 4])) < math.radians(5)
                    and abs(values[b, 7] - values[a, 7]) < .070):
                ineffective.update((i, i + 1))
        return dict(cte_p95_m=weighted_p95(abs(lateral), weight), cte_max_m=float(np.max(abs(lateral))),
                    yaw_p95_deg=math.degrees(weighted_p95(abs(yaw), weight)),
                    effective_switches=sum(e["ordinary"] and i not in ineffective for i, e in enumerate(events)),
                    ineffective_switches=len(ineffective), raw_steering_jump_deg=steering["max_raw_request_jump_deg"],
                    steering_excess_s=steering["tracking_excess_s"],
                    raw_steering_intervals=steering["raw_comparable_intervals"],
                    allocator_rejections=self.rejected_allocations, decision_p50_ms=d50, decision_p95_ms=d95,
                    onnx_p50_ms=i50, onnx_p95_ms=i95, decisions=len(self.decisions))


def _wing(fixture, domain, seed, method, model, cache, telemetry):
    adaptive = method == RL
    if method == "Mode-1-Only":
        policy = lambda plant, frame: CRUISE
        planner = None
    else:
        policy, planner = _controller("V4-RL" if adaptive else method, model, cache)
    initial = {"Mode-2-Only": 2, "B2": 5}.get(method, 1)
    with NativeWing(fixture, domain, seed, shuffle=planner is not None, adaptive=adaptive,
                    telemetry=telemetry, initial_mode=initial, align_terminal=adaptive) as plant:
        while plant.outcome == "live":
            began = perf_counter_ns()
            frame = plant.observe()
            legal = plant.action_mask() if adaptive else None
            inference = perf_counter_ns()
            action = policy(plant, frame, legal=legal) if adaptive else policy(plant, frame)
            decided = perf_counter_ns()
            if adaptive:
                telemetry.inference.append(decided - inference)
            # The hybrid A* runs lazily on its first controller tick. Charge that
            # planning and tracking time to the option decision that invoked it.
            planner_ns = 0
            if planner is not None:
                def timed_planner(*args):
                    nonlocal planner_ns
                    start = perf_counter_ns()
                    command = planner(*args)
                    planner_ns += perf_counter_ns() - start
                    return command
            plant.step(action, planner=None if planner is None else timed_planner)
            telemetry.decisions.append(decided - began + planner_ns)
        return plant.result(), plant.events


def group(job):
    output, training, family, seed, methods, conditions = job
    cache = {}
    if family == "D":
        from .compat_d import run_d, survey
        fixture = survey()
    else:
        fixture = heldout_fixture(family, seed)
    outcomes = []
    for condition in conditions:
        for method in methods:
            key = "V4-RL" if method == RL else method
            for fit in FIT_SEEDS if method == RL else (0,):
                tag = f"{family}-{seed}-{condition}-{key}-{fit}"
                file = output / (tag + ".json")
                model = training / str(fit) / "actor.onnx"
                identity = dict(family=family, seed=seed, condition=condition, method=method, fit_seed=fit,
                                fixture=fixture.fingerprint, schema=1,
                                model_sha256=hashlib.sha256(model.read_bytes()).hexdigest() if fit else None)
                if family != "D" and method == RL:
                    identity["terminal_corridor_alignment"] = True
                if file.exists():
                    row = json.loads(file.read_text())
                    if any(row.get(k) != v for k, v in identity.items()):
                        raise RuntimeError(f"frozen final case changed: {file}")
                else:
                    meter = RunTelemetry()
                    domain = CONDITIONS[condition]
                    if family == "D":
                        result, events = run_d(fixture, domain, seed, method, model, meter, output / "d-native" / tag)
                    else:
                        result, events = _wing(fixture, domain, seed, method, model, cache, meter)
                    row = identity | result | meter.summary(events) | dict(switch_events=events)
                    if family in ("W4", "W5") and condition in ("nominal", "extreme") and method in (RL, "Mode-1-Shuffle"):
                        _csv(output / (tag + ".csv"), TRACE_COLUMNS, meter.tape)
                    _atomic_json(file, row)
                outcomes.append(row["outcome"])
    return family, seed, len(outcomes), outcomes.count("success")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--scenes", choices=SCENES, nargs="+", default=SCENES)
    parser.add_argument("--seeds", choices=HOLDOUT_SEEDS, type=int, nargs="+", default=HOLDOUT_SEEDS)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=tuple(CONDITIONS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(args.output, args.training, family, seed, args.methods, batch)
            for seed in args.seeds for family in args.scenes
            for batch in ([(c,) for c in args.conditions] if family == "D" else [args.conditions])]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for pending in as_completed([pool.submit(group, job) for job in jobs]):
            print(json.dumps(pending.result()), flush=True)


if __name__ == "__main__":
    main()
