"""Paired, resumable MuJoCo evaluation. Policy interfaces receive public arrays only."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import multiprocessing as mp
import time

import numpy as np

from wing_mj.collect import controller, digest, write_json
from wing_mj.protocol import freeze
from .route import CONDITIONS, DURATION, FIT_SEEDS, FLOOR, TARGET_SEEDS, WIDTH, Public, make_reference, observation
from .route import target_route, telemetry_row
from .train import ARM_IDS, deadline

METHODS = ("Arm-1", "Arm-2", "Arm-3", "B2", "B3", "B4")
TOPOLOGIES = ("A", "B", "C", "D")
ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "evidence/milestone3-final/bundles"


def assignments():
    for method, topology, condition, scenario in product(METHODS, TOPOLOGIES, CONDITIONS, TARGET_SEEDS):
        for fit in FIT_SEEDS if method.startswith("Arm-") else (None,):
            yield dict(method=method, topology=topology, condition=condition, scenario=scenario, fit=fit)


def identity(case):
    return "/".join(str(case[key]) for key in ("topology", "condition", "scenario", "method", "fit"))


def _representative(case):
    return (case["topology"] in "ABC" and case["condition"] == "nominal" and
            case["scenario"] == TARGET_SEEDS[0] and case["fit"] == FIT_SEEDS[0] and case["method"] == "Arm-3")


class Controller:
    def __init__(self, method, actor):
        self.method = method
        self.actor = str(actor) if actor else None
        self.latencies = []
        if method.startswith("Arm-"):
            self.model = controller(self.actor)
            interface = [(i.name, i.shape[-1]) for i in self.model.get_inputs()]
            if interface != [("public", WIDTH), ("masks", 7)]:
                raise ValueError("unexpected V3 deployable interface")
        elif method != "B2":
            self.model = controller(str(STATIC / method / "static/model.json"))
            self.model.reset()

    def choose(self, public, mask, legacy):
        clock = time.perf_counter_ns()
        if self.method == "B2":
            action = 5 if mask[5] else 6
        elif self.method == "B3" or self.method == "B4":
            action = self.model.act(legacy, mask)
        else:
            output = self.model.run(["action"], {"public": public[None], "masks": mask[None]})
            action = int(output[0].item())
        self.latencies.append(time.perf_counter_ns() - clock)
        if not 0 <= action < len(mask) or not mask[action]:
            raise ValueError("controller selected an unavailable motion option")
        return action


def _corridor_case(case, policy, output, end, pilot=False):
    from .native import NativeRoute, REASONS
    from .route import domain, training_route

    key, seed = case["topology"], case["scenario"]
    if pilot:
        ref, settings = training_route(seed, case["level"]), domain(seed, case["level"], native=True)
    else:
        ref, settings = target_route(key, seed), CONDITIONS[case["condition"]]
    keep_trace = not pilot and _representative(case)
    began = time.monotonic()
    with NativeRoute(ref, settings, seed, trace=keep_trace) as plant:
        while not plant.outcome:
            deadline(end)
            public, mask, legacy = plant.observe()
            if policy.method == "B2" and not mask[5]:
                mask[6] = True
            action = policy.choose(public, mask, legacy)
            plant.step(action)
        result = dict(reason=REASONS[plant.outcome], time_s=plant.elapsed, clearance_m=plant.exam.minimum,
                      contacts=plant.exam.hits, native_steps=plant.exam.steps, switches=plant.switches,
                      examiner_valid=plant.exam.native.stop != 2,
                      safety_stop=plant.outcome == 3, domain=list(settings), route=ref.fingerprint,
                      wall_s=time.monotonic()-began)
        if plant.log is not None:
            if not output.is_dir():
                raise ValueError("trace must have a registered output directory")
            write_json(output / "trace.json", dict(log=plant.log, centerline=ref.samples[:, :2].tolist(),
                                                   walls=ref.boundary.tolist()))
            result["trace_sha256"] = digest(output / "trace.json")
    return result


@lru_cache(maxsize=1)
def wing_reference():
    from gate_b.fast_envelope import track
    from gate_scene.geometry import entry

    xy, _, _, minimum, _ = track(-30)
    start = np.linspace(np.asarray(entry(-30)), xy[0], 24, endpoint=False)
    sides = .20 + np.maximum(.02, minimum)
    return make_reference(np.vstack((start, xy)), np.r_[np.repeat(.36, len(start)), sides],
                          np.r_[np.repeat(.36, len(start)), sides])


def _wing_case(case, policy, output, end):
    # The signed V2 executor and independent native examiner own topology D,
    # including mandatory acquisition, final dwell and physical handback.
    from wing_mj.env import make_env
    from gate_b.exam_stop import ExamInterrupted
    from gate_b.route_runner import method_options
    from tests.test_four_conditions import NativeTape, source_score

    mu, rpm, delay = CONDITIONS[case["condition"]]
    operation = case["method"] if case["method"] in ("B2", "B3", "B4") else "M2"
    options = method_options(operation)
    options.pop("steering_trace", None)
    settings = dict(layout="parallel", fast_envelope=True, soft_switch=True, independent_exam=True)
    archive = output / "native"
    archive.mkdir()
    ref, cursor, history = wing_reference(), 0., deque(maxlen=6)
    began = time.monotonic()
    with make_env(archive=archive, mu=mu, steer_rpm=rpm, delay_ms=delay, training=False,
                  limit_s=DURATION, **options) as env:
        obs, _ = env.reset(seed=case["scenario"], options=settings)
        pkt = env.packet
        initial = dict(time=pkt["public"]["t"], generation=pkt["generation"])
        tape = NativeTape(initial["time"], env.driver.row.pose, case["scenario"], initial["generation"])
        env.driver.scorer_tape = tape

        def read_public():
            p = env.packet["public"]
            ranges = np.asarray(p["sectors"])
            sides = float(np.min(ranges[1:4])), float(np.min(ranges[5:8]))
            return Public(np.array(env.driver.xy), np.array(p["twist"]),
                          np.array(p["angles"]), np.array(p["rpm"]), p["mode"], side_limit=sides)

        try:
            while not env.done:
                deadline(end)
                old = read_public()
                actor, cursor = observation(ref, old, cursor, history)
                action = policy.choose(actor, env.action_masks(), obs["actor"][:100])
                obs, _, _, _, info = env.step(action)
                history.append(telemetry_row(old, read_public(), info["tau_s"]))
            terminal = dict(info, true_p5_mm=env.packet["score"]["true_p5_mm"])
        except ExamInterrupted:
            terminal = json.loads((archive / "independent-exam-stop.json").read_bytes())
            tail = np.asarray(terminal["native_final_xy_m"])
            terminal["true_p5_mm"] = float(1000 * np.linalg.norm(tail - ref.samples[-1, :2]))
        tape.save(archive / "native.npz")
        steps, contacts, geometry, distance = source_score(archive, initial, terminal)
        gap = min(geometry["edge_min_bracket_m"][0], geometry["post_min_m"])
        reason = terminal["reason"]
        return dict(reason=reason, time_s=terminal["elapsed_s"], clearance_m=gap, contacts=contacts,
                    native_steps=steps, switches=terminal.get("physics", {}).get("mode_switches"),
                    examiner_valid=geometry["max_corner_step_m"] <= .003,
                    safety_stop=reason in ("safety_stop", "exam_interrupted"), dock_error_mm=distance,
                    domain=list(CONDITIONS[case["condition"]]), route=ref.fingerprint,
                    wall_s=time.monotonic()-began)


def pilot_case(job):
    case, actor, end = job
    return _corridor_case(case, Controller(case["method"], actor), None, end, pilot=True)


def work_case(job):
    case, root, actor, model_hash, end = job
    path = root / identity(case)
    registration = dict(case, actor_sha256=model_hash, native_period_ms=1, clearance_floor_m=FLOOR)
    path.mkdir(parents=True, exist_ok=True)
    freeze(path / "case.json", registration)
    result_path = path / "result.json"
    if result_path.is_file():
        saved = json.loads(result_path.read_bytes())
        if saved["case"] != registration:
            raise ValueError("saved V3 case identity changed")
        if saved.get("trace_sha256") and digest(path / "trace.json") != saved["trace_sha256"]:
            raise ValueError("saved V3 trace has changed")
        return saved
    deadline(end)
    # A completed evidence directory is immutable. A job interrupted before
    # sealing can retry in a distinct directory; the failed attempt is retained.
    attempt = path / ("attempt-" + str(time.time_ns()))
    attempt.mkdir()
    policy = Controller(case["method"], actor)
    if case["topology"] == "D":
        result = _wing_case(case, policy, attempt, end)
    else:
        result = _corridor_case(case, policy, attempt, end)
    if "trace_sha256" in result:
        (attempt / "trace.json").replace(path / "trace.json")
    result.update(case=registration, success=result["reason"] == "success",
                  capped_time_s=result["time_s"] if result["reason"] == "success" else DURATION,
                  attempt=attempt.name, decision_count=len(policy.latencies),
                  latency_ms=np.quantile(policy.latencies, [.5, .95]).tolist())
    result["latency_ms"] = [v / 1.e6 for v in result["latency_ms"]]
    if abs(result["native_steps"] * .001 - result["time_s"]) > 1.e-8:
        raise ValueError("1 ms examiner timeline is incomplete")
    write_json(result_path, result)
    return result


def evaluate(root, workers, end):
    jobs = []
    artifacts = {}
    for arm, fit in product(ARM_IDS, FIT_SEEDS):
        path = root / "fits" / str(fit) / f"arm-{arm}" / "actor.onnx"
        receipt = json.loads(path.with_name("export.json").read_bytes())
        if digest(path) != receipt["onnx_sha256"]:
            raise ValueError("final ONNX digest changed")
        artifacts[f"Arm-{arm}", fit] = path, receipt["onnx_sha256"]
    for case in assignments():
        actor, model_hash = artifacts.get((case["method"], case["fit"]), (None, None))
        if actor is None:
            manifest = STATIC / case["method"] / "static/manifest.json"
            model_hash = digest(manifest)
        jobs.append((case, root / "paired", actor, model_hash, end))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        rows = []
        for row in pool.map(work_case, jobs, chunksize=1):
            rows.append(row)
            if len(rows) % 32 == 0:
                print(f"V3 physical evaluation {len(rows)}/{len(jobs)}", flush=True)
    write_json(root / "paired.json", rows)
    return rows
