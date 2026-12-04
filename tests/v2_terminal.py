"""Mission-boundary proofs and regressions for two traced Gazebo counterexamples."""
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

import pytest
import z3

from gate_b.actions import progress_mask
from gate_b.onboard_pose import capture_geometry, primitive_velocity
from gate_b.onboard_pose import endpoint_captured, marker_in_capture_band
from gate_b.terminal_score import within_truth_tolerance
from gate_scene.geometry import route

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "evidence/sim2sim/fast"
RUNS = Path(os.environ.get("WING_ARCHIVED_GAZEBO", Path.home() / "wing_mujoco_runs/sim2sim-01/fast-target"))


def test_mask_totality_and_terminal_exclusion():
    # progress_mask only removes from motion bits 0..5. Its last assignment
    # (A6) is a total fallback even when the mask restricts to a fixed mode.
    motion = z3.Bools("a0 a1 a2 a3 a4 a5")
    settled, done = z3.Bools("settled done")
    hold = z3.Or(z3.Not(settled), z3.Not(z3.Or(*motion)))
    advertised = [z3.And(z3.Not(done), b) for b in [*motion, hold]]
    solver = z3.Solver()
    solver.add(z3.Or(*advertised) != z3.Not(done))
    assert solver.check() == z3.unsat
    # Each returned native macro consumes at least one 20 ms control tick.
    # This inductive rank bounds live decisions by 6750 on a 135s mission.
    # It is separate from successful task progress, which can fail at timeout.
    old, new, deadline = z3.Ints("old_tick new_tick deadline_tick")
    rank = z3.Solver()
    rank.add(0 <= old, old < new, new <= deadline,
             z3.Or(deadline-new < 0, deadline-new >= deadline-old))
    assert rank.check() == z3.unsat
    # Exhaust the Boolean inputs to the actual hold assignment, including
    # the all-zero post-geometric mask, without relying on sampled states.
    import numpy as np
    for bits in range(64):
        for is_settled in (False, True):
            m = np.array([bool(bits & (1 << k)) for k in range(6)] + [False])
            legal = progress_mask(m, error_rad=1., final=False, distance_m=1., settled=is_settled)
            assert legal.any() and bool(legal[6]) == (not is_settled or not any(legal[:6]))


def test_fixed_no_mask_and_terminal_reset():
    from wing_mj.env import make_env

    # Normal MuJoCo reset, real actuator and real 40-ms deadline. At the
    # settled fixed-mode reset A0 is the sole physically allowed action.
    env = make_env(training=False, fixed_action=0, use_mask=False, limit_s=.040)
    try:
        env.reset(seed=1617404133, options={"layout": "diagonal"})
        assert env.physical_mask().tolist() == [True, False, False, False, False, False, False]
        _, _, done, _, info = env.step(1)
        assert info["executed_action"] == 0 and info["shield_intervention"]
        while not done:
            _, _, done, _, info = env.step(0)
        assert info["reason"] == "timeout" and not env.action_masks().any()
        for action in range(7):
            with pytest.raises(RuntimeError, match="reset"):
                env.step(action)
        env.reset(seed=1617404133, options={"layout": "diagonal"})
        assert env.action_masks().any()
    finally:
        env.close()


def recorded_decision_and_pose(method, seed, field, time_s):
    formal = json.loads((SCORES / "per-scenario.json").read_bytes())
    record, = (r for r in formal if r["method"] == method and r["seed"] == seed
               and r["train_seed"] is None and r["condition"] == field)
    trial = (RUNS / record["trace"]).parent
    proof = json.loads((trial / "native-window.json").read_bytes())
    native = trial / proof["source"]
    assert hashlib.sha256(native.read_bytes()).hexdigest() == proof["source_sha256"]
    with (RUNS / record["decisions_log"]).open() as f:
        decision, = (r for r in map(json.loads, f) if r["op"] == "request" and r["sim_t"] == time_s)
    with gzip.open(native, "rt") as f:
        pose = next(r for r in csv.DictReader(f) if int(r["sim_ns"]) == round(time_s * 1e9))
    return record, decision["public"], (float(pose["x"]), float(pose["y"]))


def test_p1_public_hold_does_not_stop_in_outer_capture_band():
    r, x, pose = recorded_decision_and_pose("B4", 1617404133, "nominal", 13.241)
    dx, dy = 6*x[28], 6*x[29]
    distance, yaw = math.hypot(dx, dy), math.atan2(x[30], x[31])
    valid = bool(x[32])
    assert x[27] == 0 and valid and 450*max(map(abs, x[8:12])) <= .5
    assert .0287 < distance < .0288 and math.dist(pose, route(r["route_angle"])[0]) > .030
    assert capture_geometry(distance, yaw, True, valid)  # archived stop
    assert not endpoint_captured(distance, yaw, True, valid)
    corrected = primitive_velocity(5, 0, dx, dy, yaw, False, marker_in_capture_band(distance, valid))
    assert math.hypot(*corrected[:2]) > 0
    from gate_b.plant import Plant
    plant = object.__new__(Plant)
    plant.leg = 0
    plant.fast_envelope = None
    plant.braking_monitor = True
    assert not plant.endpoint_reached(distance, yaw, valid)
    plant.braking_monitor = False
    assert plant.endpoint_reached(distance, yaw, valid)
    assert not within_truth_tolerance(math.dist(pose, route(r["route_angle"])[0]), yaw, p1=True)



def test_p5_public_capture_is_not_a_truth_certificate():
    r, x, pose = recorded_decision_and_pose("B2", 1749199715, "friction", 104.661)
    d = 8*math.hypot(x[34], x[35]); yaw = math.atan2(x[38], x[39])
    truth_distance = math.dist(pose, route(r["route_angle"])[-1])
    assert x[27] == 1 and x[34:36] == x[36:38]
    assert 450*max(map(abs, x[8:12])) <= .5
    assert r["delay_ms"] == 0 and endpoint_captured(d, yaw, False, False)
    assert .105 < truth_distance < .108
    assert not within_truth_tolerance(truth_distance, yaw, p1=False)
    assert r["reason"] == "early_finish"
    from gate_b.terminal_localization import EndpointLocalization
    assert not EndpointLocalization().ready(104.661, pose, route(r["route_angle"])[-1])


def test_multiple_matching_cloud_regions_block_release():
    import numpy as np
    from gate_b.terminal_localization import EndpointLocalization, consensus

    # Two geometric explanations with equally good range residual and support.
    first = (np.array([0., 0.]), .002, 400)
    second = (np.array([.071, .003]), .002, 400)
    assert consensus([first]*5 + [second]*4) is None
    assert consensus([first]*4) is None
    from gate_b.terminal_localization import choose_fix
    good = (np.array([0., 0.]), .005)
    distant = (np.array([.10, 0.]), .006)
    assert choose_fix(None, good) is good and choose_fix(good, distant) is None
    assert choose_fix(None, (good[0], .012)) is None
    shift, spread = consensus([first]*5)
    loc = EndpointLocalization()
    loc.last_fit = 10.
    loc.fix_pose = shift
    loc.spread = spread
    assert loc.ready(10.50, (0., 0.), (0., 0.))
    assert not loc.ready(11.20, (0., 0.), (0., 0.))
    assert not loc.ready(10.50, (.025, 0.), (0., 0.))
    # Three old scans cannot authorize a new fix from one isolated reception.
    loc.last_stamp = 10.
    loc.terminal = [np.empty((0,3))]*3
    loc.sample(11.5, np.empty((0,3)), (0.,0.,0.), (0.,0.,0.), leg=4,
               goal=(0.,0.), marker_fresh=False, stopped=True)
    assert not loc.terminal


def test_early_finish_audit_composition():
    audit = json.loads((SCORES / "early-finish-audit.json").read_bytes())
    rows = audit["rows"]
    assert audit["finalized"] == 176 and len(rows) == 43
    requests = early_requests = violations = 0
    for case in json.loads((SCORES / "per-scenario.json").read_bytes()):
        with (RUNS / case["decisions_log"]).open() as trace:
            for entry in map(json.loads, trace):
                if entry["op"] != "request":
                    continue
                requests += 1
                early_requests += case["reason"] == "early_finish"
                available = entry["masks"]
                action = entry["executing"]
                violations += not (any(available) and 0 <= action < len(available) and available[action])
    assert (requests, early_requests, violations) == (58651, 21053, 0)
    assert [sum(not r["p1_qualified"] for r in rows),
            sum(r["p5_qualified"] is False for r in rows),
            sum(r["p5_qualified"] is None for r in rows)] == [25, 19, 6]
    for r in rows:
        assert r["p1_qualified"] is False or r["p5_qualified"] is False
    # Once pose error is bounded and the dwell uses a synchronized observation,
    # the reserve needed by the business distance gate follows by triangle inequality.
    p, e, truth = z3.Reals("public_mm estimation_error_mm native_mm")
    bound = z3.Solver()
    bound.add(p >= 0, e >= 0, truth <= p + e, p <= 23, e <= 7, truth > 30)
    assert bound.check() == z3.unsat
