"""Fresh full-route B2 smoke tests, with public pre-braking and native evidence."""
import csv
import hashlib
import gzip
import math
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

# Shared development scene used in the archived dual-engine P1 test. Freeze the
# seed across conditions and engines to separate dose effects from scene variance.
SEED = 4832991
CASES = {"nominal": (1., 50, 0), "friction": (.30, 50, 0),
         "steer": (1., 25, 0), "extreme": (.30, 25, 80)}
FLOOR_M = .050


class NativeTape:
    """Retain the source's actual 20 native poses at every H16 tick."""
    def __init__(self, start, pose):
        self.start_pose = np.array(pose, dtype=np.float64)
        self.start_ns = round(start * 1e9)
        self.stamps, self.poses, self.mask, self.hits, self.rpm, self.leg = [], [], [], [], [], []

    def tick(self, plant, *_):
        frame = plant.sim.socket.frame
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
        np.savez_compressed(path, start_pose=self.start_pose, stamps=np.asarray(self.stamps, dtype=np.int64),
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


@pytest.mark.parametrize("condition", CASES)
@pytest.mark.parametrize("engine", ["mujoco", "gazebo"])
def test_four_condition_full_route(engine, condition, monkeypatch):
    mu, rpm, delay = CASES[condition]
    output = Path(os.environ.get("WING_SMOKE_ROOT",
                  Path.home() / "wing_mujoco_runs/v2-fast-minimal-verified/smoke"))
    area = output / engine / condition / uuid4().hex
    area.mkdir(parents=True, exist_ok=False)
    slot = 2 if condition in ("nominal", "friction") else 3
    registration = dict(engine=engine, condition=condition, seed=SEED, method="B2",
                        angle=-30, layout="parallel", mu=mu, steer_rpm=rpm, delay_ms=delay,
                        braking_monitor=True, independent_exam=True, timeout_s=135., clearance_floor_m=FLOOR_M)
    repo = Path(__file__).resolve().parents[1]
    registration["source_sha256"] = {
        name: hashlib.sha256((repo/name).read_bytes()).hexdigest() for name in
        ("gate_b/plant.py", "gate_b/motion_guard.py", "gate_b/exam_stop.py", "gate_b/exam_geometry.h", "gate_b/scan.py",
         "gate_b/onboard_pose.py", "gate_b/terminal_localization.py", "gate_b/native_score.py", "gate_scene/score.py",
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
    try:
        if engine == "gazebo":
            from wing_mj.fast_gazebo import make_env
            from wing_mj.v2_plugin import build_manifest
            monkeypatch.setenv("WING_V2_GAZEBO_MANIFEST", str(build_manifest()))
            env = make_env(slot, -30, area, training=False, fixed_action=5)
        else:
            from wing_mj.env import make_env
            env = make_env(training=False, fixed_action=5, archive=area,
                           mu=mu, steer_rpm=rpm, delay_ms=delay)
        with env:
            env.reset(seed=SEED, options={"layout": "parallel", "braking_monitor": True, "independent_exam": True})
            initial = dict(time=env.packet["public"]["t"], generation=env.packet["generation"])
            if engine == "mujoco":
                env.driver.scorer_tape = tape = NativeTape(initial["time"], env.driver.row.pose)
            with (area / "decisions.csv").open("x", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(["phase", "time_s", "action", "tau_s", "native_min_m", "reason"])
                while not env.done:
                    mask = env.action_masks()
                    action = 5 if mask[5] else 6
                    assert mask[action]
                    _, _, _, truncated, info = env.step(action)
                    assert not truncated
                    writer.writerow([env.packet["public"]["phase"], info["elapsed_s"], action,
                                     info["tau_s"], info["physics"]["min_clearance_m"], info["reason"]])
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
                      safety_stop=info["physics"]["safety_stop"])
        if info["reason"] == "success":
            from .v2_route_dwell import verify_dwells
            result["native_dwells"] = verify_dwells(area, engine, registration["angle"])
        (area / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        if info["reason"] == "safety_stop":
            stop = result["safety_stop"]
            assert stop["actuator_received_s"] >= stop["request_s"], result
            assert stop["settled_s"] >= stop["actuator_received_s"] + .2 - 1e-8, result
        assert info["physics"]["braking_monitor"], area
        assert steps == round(info["elapsed_s"] * 1000), area
        assert hits == 0 and minimum >= FLOOR_M, result
        assert info["reason"] == "success" and p5 <= 50., result
        assert all(w["qualified"] for w in result["native_dwells"].values()), result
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
            (area / "result.json").write_text(json.dumps(dict(registration, **receipt,
                      success=False, complete_route=False), indent=2, allow_nan=False))
            assert steps == round(receipt["elapsed_s"]*1000), area
            assert hits == 0 and minimum >= FLOOR_M and geometry["max_corner_step_m"] <= CORNER_STEP_M, area
            assert receipt["teardown_tail_ms"] == 0., area
        raise
