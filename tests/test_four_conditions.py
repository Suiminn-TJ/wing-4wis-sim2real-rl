"""Fresh full-route M1 and B2 smoke tests, with the registered public route guard and native evidence."""
import csv
from contextlib import ExitStack
import hashlib
import gzip
import math
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from gate_b.route_runner import method_options, route_config, run as run_route

SMOKE = route_config()["smoke"]
SEED = SMOKE["seed"]
CASES = SMOKE["conditions"]
FLOOR_M = .050


class NativeTape:
    """Retain the source's actual 20 native poses at every Mode-Switch & Handover FSM tick."""
    def __init__(self, start, pose, seed, generation):
        self.seed = seed
        self.world_id, self.generation = generation
        self.start_pose = np.array(pose, dtype=np.float64)
        self.start_ns = round(start * 1e9)
        self.stamps, self.poses, self.mask, self.hits, self.rpm, self.leg = [], [], [], [], [], []

    def tick(self, plant, *_):
        frame = plant.sim.socket.frame
        if plant.seed != self.seed or list(plant.generation(plant.row.generation)) != [self.world_id, self.generation]:
            raise ValueError("MuJoCo native sample came from a different episode")
        stamp = round(plant.row.t * 1e9)
        if stamp != self.start_ns + (len(self.stamps) + 1) * 20_000_000:
            raise ValueError("missing source control tick")
        if frame.poses.shape != (20, 6) or len(frame.contact_masks) != 20:
            raise ValueError("missing source native pose or contact")
        self.stamps.append(stamp)
        self.poses.append(frame.poses.copy())
        self.mask.append(frame.contact_masks)
        self.leg.append(plant.leg)
        self.rpm.append(tuple(frame.rpm))
        self.hits.append([bool(frame.post_contact), bool(frame.body_contact)])

    def save(self, path):
        np.savez_compressed(path, seed=np.int64(self.seed), world_id=self.world_id, generation=np.int64(self.generation),
                            start_pose=self.start_pose, stamps=np.asarray(self.stamps, dtype=np.int64),
                            poses=np.asarray(self.poses).reshape(-1,20,6), masks=np.asarray(self.mask, dtype=np.uint8).reshape(-1,20),
                            hits=np.asarray(self.hits, dtype=bool).reshape(-1,2), rpm=np.asarray(self.rpm).reshape(-1,4),
                            leg=np.asarray(self.leg, dtype=np.uint8))


def source_score(area, initial, terminal):
    from gate_scene.score import ClearanceTrace
    from wing_mj.terrain import source_surface

    trace = ClearanceTrace(source_surface(), -30)
    start = round(initial["time"] * 1e9)
    expected = round(terminal["elapsed_s"] * 1000)
    with np.load(area / "native.npz", allow_pickle=False) as raw:
        shape = (len(raw["stamps"]), 20)
        if raw["poses"].shape != (*shape, 6) or raw["masks"].shape != shape:
            raise ValueError("incomplete MuJoCo native rows")
        assert raw["rpm"].shape == (shape[0], 4) and np.isfinite(raw["rpm"]).all()
        np.testing.assert_array_equal(raw["stamps"], start + np.arange(1, shape[0]+1)*20_000_000)
        poses=raw["poses"].reshape(-1,6)
        supported = int(np.count_nonzero(raw["masks"] == 15))
        contacts=int(np.count_nonzero(raw["hits"]))
        tail_path=area/"exam-native-tail.npz"
        if tail_path.exists():
            with np.load(tail_path,allow_pickle=False) as tail:
                if (int(tail["start_ns"])!=start or not 0<len(tail["poses"])<=20 or
                        tail["masks"].shape!=(len(tail["poses"]),)):
                    raise ValueError("bad terminal 1 ms source samples")
                poses=np.vstack((poses,tail["poses"]))
                supported += int(np.count_nonzero(tail["masks"] == 15))
                contacts+=int(np.count_nonzero(tail["hits"]))
        if len(poses)!=expected:
            raise ValueError("incomplete terminal 1 ms source window")
        for i, (x, y, _, roll, pitch, yaw) in enumerate(poses, start=1):
            trace.sample(dict(x=x, y=y, roll=roll, pitch=pitch, yaw=yaw), i,
                         start + i * 1_000_000, i > 1)
        from gate_b.exam_stop import motion_audit
        audit=motion_audit(np.vstack((raw["start_pose"],poses)),source_surface())
        from gate_scene.geometry import route
        p5_mm = 1000 * math.dist(poses[-1, :2], route(-30)[-1])
        assert p5_mm == pytest.approx(terminal["true_p5_mm"], abs=.001)
        return expected, contacts, dict(trace.result(),four_wheel_steps=supported,**audit), p5_mm


def target_score(area, slot, initial, terminal):
    from gate_b.real_contract import archive_contacts
    from gate_b.verify_native import verify_window
    from gate_b.tournament_eval.native import clearance

    archive_contacts(area)
    if terminal.get("reason") == "exam_interrupted":
        from .v2_interrupted_window import interrupted_window
        proof = interrupted_window(area, slot, initial, terminal)
    else:
        proof = verify_window(area, slot, initial, terminal)
    geometry = clearance(area, proof, -30)
    # Independently audit the exam's displacement domain and the last state
    # emitted by the positively stepped world, including any teardown frames.
    from gate_b.exam_stop import motion_audit
    from gate_b.tournament_eval.native import surface
    poses, last_ns = [], 0
    with gzip.open(area/proof["source"], "rt") as file:
        for row in csv.DictReader(file):
            stamp = int(row["sim_ns"])
            last_ns = max(last_ns, stamp)
            if proof["start_exclusive_ns"] <= stamp <= proof["end_inclusive_ns"]:
                poses.append(tuple(float(row[k]) for k in ("x","y","z","roll","pitch","yaw")))
    if len(poses) != proof["expected_steps"]+1:
        raise ValueError("incomplete corner-displacement window")
    geometry.update(**motion_audit(poses,surface()), four_wheel_steps=proof["four_wheel_steps"], teardown_tail_ms=(last_ns-proof["end_inclusive_ns"])/1e6)
    (area / "native-window.json").write_text(json.dumps(dict(proof, clearance=geometry)))
    return (proof["counted_steps"], sum(proof["contact_pairs_by_step"].values()),
            geometry, geometry["terminal_p5"]["true_p5_mm"])


def selected_m1(repo):
    from gate_b.tournament_eval.bundle import locate, sha, verify

    base = repo/"evidence/sim2sim"
    freeze = json.loads((base/"fast/source-freeze.json").read_bytes())
    release = base/"fast-target-release.json"
    if sha(release) != freeze["target_release_sha256"]:
        raise ValueError("frozen M1 source-validation release changed")
    fit = freeze["source_selected"]["M1"]
    manifest = locate(base/"fast-bundles", "M1", fit)
    digest = sha(manifest)
    if digest != json.loads(release.read_bytes())["artifacts"]["M1"][str(fit)]["manifest_sha256"]:
        raise ValueError("selected M1 manifest differs from the frozen release")
    spec = verify(manifest, "M1", fit)
    return manifest, dict(train_seed=fit, abi=spec["abi"], manifest_sha256=digest, payload_sha256=spec["files"])


def save_result(area, initial, result):
    from .v2_route_dwell import remaining_handoff_windows, verify_dwells, wheel_feedback

    try:
        result["wheel_feedback"] = wheel_feedback(
            area,result["engine"],round(initial["time"]*1e9),result["native_steps"],result["seed"],initial["generation"])
        if result.get("reason") == "timeout":
            result["remaining_handoff_windows"] = remaining_handoff_windows(area, result, round(initial["time"]*1e9))
        if result.get("reason") in ("success", "early_finish"):
            result["native_dwells"] = verify_dwells(area,result["engine"],result["angle"])
    except Exception as exc:
        key = "native_dwell_error" if "wheel_feedback" in result else "wheel_feedback_error"
        result[key] = repr(exc)
        raise
    finally:
        (area/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False))


@pytest.mark.parametrize("condition", CASES)
@pytest.mark.parametrize("engine", ["mujoco", "gazebo"])
def test_four_condition_full_route(engine, condition, monkeypatch):
    run_four_condition("M1",engine,condition,monkeypatch)


@pytest.mark.parametrize("condition", CASES)
@pytest.mark.parametrize("engine", ["mujoco", "gazebo"])
def test_b2_four_condition_full_route(engine, condition, monkeypatch):
    run_four_condition("B2",engine,condition,monkeypatch)


def run_four_condition(method, engine, condition, monkeypatch, *, release=None, allow_failures=False, fast_envelope=False, soft_switch=True, slot_override=None,
                       seed=SEED, inference_timing=False):
    mu, rpm, delay = CASES[condition]
    output = Path(os.environ.get("WING_SMOKE_ROOT",
                  Path.home() / "wing_mujoco_runs/v2-fast-minimal-verified/smoke"))
    if method == "B2":
        output = output/"B2"
    area = output / engine / condition / uuid4().hex
    area.mkdir(parents=True, exist_ok=False)
    slot = slot_override if slot_override is not None else (2 if condition in ("nominal", "friction") else 3)
    registration = dict(engine=engine, condition=condition, seed=seed, method=method,
                        slot=slot if engine=="gazebo" else None,
                        angle=SMOKE["angle"], layout=SMOKE["layout"], mu=mu, steer_rpm=rpm, delay_ms=delay,
                        route_guard="archive_public", braking_monitor=False, independent_exam=True,
                        p5_release_rule="public_capture_and_wheels", p5_localization_active=False, p1_public_capture_m=.023 if fast_envelope else .030, fast_envelope=fast_envelope,
                        soft_switch=fast_envelope and soft_switch, timeout_s=SMOKE["limit_s"], clearance_floor_m=FLOOR_M)
    repo = Path(__file__).resolve().parents[1]
    if release is not None:
        from gate_b.tournament_eval.bundle import sha, verify

        manifest, fit = release
        spec = verify(manifest, method, fit)
        registration.update(train_seed=fit, abi=spec["abi"], manifest_sha256=sha(manifest), payload_sha256=spec["files"])
    elif method == "M1":
        manifest, model = selected_m1(repo)
        registration.update(model)
    else:
        manifest = None
    registration["source_sha256"] = {
        name: hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in
        ("gate_b/plant.py", "gate_b/fast_envelope.py", "gate_b/routes.yaml", "gate_b/gate_trace.py", "gate_b/motion_guard.py", "gate_b/exam_stop.py", "gate_b/exam_geometry.h", "gate_b/scan.py",
         "gate_b/onboard_pose.py", "gate_h16/session.py", "gate_b/native_score.py", "gate_scene/score.py",
         "wing_mj/env.py", "wing_mj/physics_step.c", "tests/test_four_conditions.py")}
    (area / "case.json").write_text(json.dumps(registration, indent=2))
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    for name, value in (("WING_M3_MU", mu), ("WING_M3_STEER_RPM", rpm),
                        ("WING_GATE_DELAY_MS", delay)):
        monkeypatch.setenv(name, str(value))

    monkeypatch.setenv("WING_REPAIR_TRACE", "1")
    monkeypatch.setenv("WING_SIM2SIM_TRACE", "1")
    from gate_b.exam_stop import write_geometry
    from gate_scene.geometry import WingSurface
    geometry_file=write_geometry(area,WingSurface(),-30)
    if engine=="gazebo":
        monkeypatch.setenv("WING_EXAM_CONFIG",str(geometry_file))
    tape = None
    options = dict(training=False, limit_s=SMOKE["limit_s"], **method_options(method))
    if registration.get("abi")=="public148-mask7":
        from gate_b.observations import HISTORY_EXTENDED
        options["history_length"]=HISTORY_EXTENDED
    options.pop("steering_trace", None)  # Both engines already log all native wheels for this examination.
    try:
        if engine == "gazebo":
            from wing_mj.fast_gazebo import make_env
            from wing_mj.v2_plugin import build_manifest
            monkeypatch.setenv("WING_V2_GAZEBO_MANIFEST", str(build_manifest()))
            env = make_env(slot, -30, area, **options)
        else:
            from wing_mj.env import make_env
            env = make_env(archive=area, mu=mu, steer_rpm=rpm, delay_ms=delay, **options)
        with env, ExitStack() as stack:
            actor = None
            if manifest is not None:
                from gate_b.tournament_eval.deployment import TournamentActor, abi_negatives
                actor = stack.enter_context(TournamentActor(manifest,method,registration["train_seed"]))
                deployment = dict(identity=actor.identity,ready=actor.ready,rejected=abi_negatives(actor))
                (area/"deployment.json").write_text(json.dumps(deployment,indent=2,allow_nan=False))
            obs, _ = env.reset(seed=seed, options={"layout":SMOKE["layout"], "independent_exam":True,
                                                      "fast_envelope":fast_envelope, "soft_switch":soft_switch})
            initial = dict(time=env.packet["public"]["t"],generation=env.packet["generation"],seed=seed)
            (area/"initial.json").write_text(json.dumps(initial,indent=2))
            if engine == "mujoco":
                env.driver.scorer_tape = tape = NativeTape(initial["time"],env.driver.row.pose,seed,initial["generation"])
            decisions = stack.enter_context((area/"decisions.jsonl").open("x"))
            with (area / "decisions.csv").open("x", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(["phase", "time_s", "action", "tau_s", "native_min_m", "reason"])
                def record(public, action, info):
                    writer.writerow([public["phase"], info["elapsed_s"], action, info["tau_s"],
                                     info["physics"]["min_clearance_m"], info["reason"]])

                policy = actor.act if actor is not None else lambda _obs, mask: 5 if mask[5] else 6
                info = run_route(env, policy, obs, decisions, step=record, timing=inference_timing)
            terminal = dict(info, true_p5_mm=env.packet["score"]["true_p5_mm"])
            (area / "terminal.json").write_text(json.dumps(terminal))
        if engine == "gazebo":
            steps, hits, geometry, p5 = target_score(area, slot, initial, terminal)
        else:
            tape.save(area / "native.npz")
            steps, hits, geometry, p5 = source_score(area, initial, terminal)
        from gate_b.exam_stop import CORNER_STEP_M
        assert geometry["max_corner_step_m"] <= CORNER_STEP_M, area
        minimum = min(geometry["edge_min_bracket_m"][0], geometry["post_min_m"])
        result = dict(**registration, reason=info["reason"], elapsed_s=info["elapsed_s"],
                      native_steps=steps, observed_hits=hits, min_clearance_m=minimum,
                      min_post_m=geometry["post_min_m"], min_edge_m=geometry["edge_min_bracket_m"][0],
                      four_wheel_support_fraction=geometry["four_wheel_steps"]/steps,
                      max_center_mps=geometry["max_center_mps"], max_corner_step_m=geometry["max_corner_step_m"],
                      preferred_clearance_pass=minimum >= .070, true_p5_mm=p5,
                      ordinary_guard_holds=info["physics"]["public_guard_holds"],
                      caution_ticks=info["physics"]["public_caution_ticks"],
                      braking_holds=info["physics"]["braking_holds"],
                      safety_stop=info["physics"]["safety_stop"],
                      fast_effective_friction_min=info["physics"]["fast_effective_friction_min"])
        fsm=info["physics"]
        result["handover_fsm"]=dict(centered=fsm["handover_fsm_centered"],phase=fsm["handover_fsm_phase"],owner_present=fsm["owner_present"])
        save_result(area,initial,result)
        if info["reason"] in ("success", "early_finish"):
            assert result["handover_fsm"] == {"centered": True, "phase": "idle", "owner_present": False}, result
        if info["reason"] == "safety_stop":
            stop = result["safety_stop"]
            assert stop["actuator_received_s"] >= stop["request_s"], result
            assert stop["settled_s"] >= stop["actuator_received_s"] + .2 - 1e-8, result
        for key in ("route_guard", "braking_monitor", "independent_exam", "p5_release_rule", "p5_localization_active", "p1_public_capture_m", "fast_envelope", "soft_switch"):
            assert info["physics"][key] == registration[key], (area, key)
        assert steps == round(info["elapsed_s"] * 1000), area
        assert hits == 0 and minimum >= FLOOR_M, result
        # The batch gate counts safe failures separately. A single-case test stays strict.
        if (allow_failures or method == "M1" and os.environ.get("WING_ROUTE_COHORT") == "1") and info["reason"] != "success":
            return area / "result.json"
        assert info["reason"] == "success" and p5 <= 50., result
        assert all(w["qualified"] for w in result["native_dwells"].values()), result
        return area / "result.json"
    except BaseException as exc:
        (area / "failure.txt").write_text(repr(exc))
        if tape and not (area / "native.npz").exists():
            tape.save(area / "native.npz")
        cutoffs = list(area.rglob("independent-exam-stop.json"))
        if len(cutoffs) == 1 and not (area / "result.json").exists():
            receipt = json.loads(cutoffs[0].read_text())
            from gate_b.exam_stop import CORNER_STEP_M
            from gate_scene.geometry import route
            receipt["true_p5_mm"] = 1000*math.dist(receipt["native_final_xy_m"], route(-30)[-1])
            if engine == "gazebo":
                steps, hits, geometry, p5 = target_score(area, slot, initial, receipt)
            else:
                steps, hits, geometry, p5 = source_score(area, initial, receipt)
            minimum = min(geometry["edge_min_bracket_m"][0], geometry["post_min_m"])
            receipt.update(native_steps=steps, observed_hits=hits, min_clearance_m=minimum,
                      min_post_m=geometry["post_min_m"], min_edge_m=geometry["edge_min_bracket_m"][0],
                      four_wheel_support_fraction=geometry["four_wheel_steps"]/steps,
                           preferred_clearance_pass=minimum >= .070, true_p5_mm=p5,
                           max_center_mps=geometry["max_center_mps"], max_corner_step_m=geometry["max_corner_step_m"],
                           teardown_tail_ms=geometry.get("teardown_tail_ms", 0.))
            save_result(area,initial,{**registration, **receipt, "success":False, "complete_route":False})
            assert steps == round(receipt["elapsed_s"]*1000), area
            assert hits == 0 and minimum >= FLOOR_M and geometry["max_corner_step_m"] <= CORNER_STEP_M, area
            assert receipt["teardown_tail_ms"] == 0., area
            if allow_failures:
                return area / "result.json"
        raise
