"""Compatibility adapter for the signed, sloped C919 inspection task D."""

from collections import deque
from contextlib import nullcontext
from functools import lru_cache
import json
import math
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from wing_mj.env import make_env
from gate_b import plant as original_plant
from gate_b.exam_stop import ExamInterrupted
from gate_b.onboard_pose import patrol_reference
from gate_b.plant import encode_body_velocity
from gate_h16.units import HIGH_GEAR
from gate_scene.geometry import TAG_YAW, entry, route
from tests.test_four_conditions import NativeTape, source_score
from wing_mj.v3.evaluate import Controller, wing_reference
from wing_mj.v3.route import Public, body, telemetry_row, wrap
from .baselines import Mode1Shuffle
from .control import action_mask
from .evaluate import _onnx
from .native import TIME_CAP
from .observation import decoupling, observation, reference_error
from .route import Fixture

NATIVE_ACTIONS = np.array([0, 1, 5, 2, 6])
LOCKED = {"Mode-1-Only": 0, "Mode-1-Shuffle": 0, "Mode-2-Only": 1, "B2": 5}


@lru_cache(maxsize=1)
def survey():
    points = route(-30)
    position = np.asarray([entry(-30), *points])
    yaw = [TAG_YAW] + [patrol_reference(points, leg, point, TAG_YAW)
                      for leg, point in enumerate(points)]
    samples = wing_reference().samples
    normal = np.column_stack((-np.sin(samples[:, 2]), np.cos(samples[:, 2])))
    sides = [samples[:, :2] + sign * normal * samples[:, column, None]
             for sign, column in ((1, 4), (-1, 5))]
    strip = np.vstack((sides[0][0] + .45 * (sides[0][0] - sides[0][1]) /
                       np.linalg.norm(sides[0][0] - sides[0][1]), sides[0], sides[1][::-1]))
    deck = np.stack((strip, np.roll(strip, -1, axis=0)), axis=1)
    return Fixture("D", 0, np.column_stack((position, np.unwrap(yaw))), deck, ())


def _public(driver, p):
    return Public(np.asarray(driver.xy), np.asarray(p["twist"]), np.asarray(p["angles"]),
                  np.asarray(p["rpm"]), int(p["mode"]))


class FinishedTape(NativeTape):
    def __init__(self, *args, meter, fixture, driver):
        super().__init__(*args)
        self.fixture, self.meter = fixture, meter
        self.last = np.array([driver.row.pose[i] for i in (0, 1, 5)])
        self.mode = int(driver.public(sectors=False)["mode"])
        self.start_mode = self.mode
        self.travel = 0.
        self.reversals = self.direction = 0
        self.events = []
        self.meter.steering.update(0., driver.row.angle_targets, driver.row.angles)

    def _sample(self, driver, pose, time_s, duration, gap, mode):
        leg = driver.leg
        delta = pose[:2] - self.last[:2]
        self.travel += float(np.linalg.norm(delta))
        forward = body(delta, pose[2])[0] / duration
        if mode == 1 and abs(forward) >= .030:
            sign = 1 if forward > 0 else -1
            self.reversals += int(self.direction not in (0, sign))
            self.direction = sign
        self.last = pose
        _, lateral, _, station, section = reference_error(self.fixture, pose, leg)
        desired = patrol_reference(driver.points, leg, pose[:2], TAG_YAW)
        yaw = float(wrap(desired - pose[2]))
        if mode != self.mode:
            self.events.append(dict(sim_s=time_s, before=self.mode, after=mode, leg=leg, ordinary=0 < leg < 4,
                                    x=float(pose[0]), y=float(pose[1])))
            self.mode = mode
        self.meter.sample(time_s, duration, pose, mode, leg, station, lateral, yaw, gap,
                          abs(float(wrap(desired - section[3]))), driver.sim.control.phase)

    def tick(self, driver, action, delivery, selected, prior, phase, selection, guard, raw):
        super().tick(driver)
        row = driver.row
        time_s = (round(row.t * 1e9) - self.start_ns) / 1e9
        self.meter.steering.update(time_s, row.angle_targets, row.angles, raw)
        mode = self.mode
        if driver.sim.control.phase == "drive" and driver.sim.control.selection is not None:
            mode = driver.sim.control.selection[0]
        pose = np.asarray(row.pose)[[0, 1, 5]]
        self._sample(driver, pose, time_s, .020, driver.physics.exam.native.window_minimum, mode)

    def interrupted(self, driver, directory):
        with np.load(directory / "exam-native-tail.npz") as tail:
            time_s = (int(tail["start_ns"]) - self.start_ns) / 1e9
            duration = len(tail["poses"]) * .001
            pose = tail["poses"][-1, [0, 1, 5]]
        self._sample(driver, pose, time_s + duration, duration,
                     driver.physics.exam.native.window_minimum, self.mode)


def run_d(fixture, domain, seed, method, model, meter, directory):
    from .final_eval import RL

    directory.mkdir(exist_ok=True, parents=True)
    # Each interrupted process keeps its native evidence in a separate attempt.
    import tempfile
    directory = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
    mu, rpm, delay = domain
    hold = LOCKED.get(method)
    history = deque(maxlen=6)
    static = Controller(method, None) if method in ("B3", "B4") else None
    actor = _onnx(model) if method == RL else None
    planner = Mode1Shuffle({}) if method == "Mode-1-Shuffle" else None
    with make_env(archive=directory, mu=mu, steer_rpm=rpm, delay_ms=delay, training=False, limit_s=TIME_CAP) as env:
        claim = original_plant.reset_and_claim
        initial_mode = {0: 1, 1: 2, 5: 5}.get(hold, 1 if method == "Mode-1-Direct" else 5)

        def claim_in_mode(session, surface, start, steering, _mode, sensors, **kwargs):
            return claim(session, surface, start, steering, initial_mode, sensors, **kwargs)

        if initial_mode != 5:
            # Gate B warms sensors and waits for its first delayed command in a
            # neutral Mode 5. Hold this strategy's claimed mode during that
            # interval while preserving both FIFOs and the original examiner.
            driver = env.driver
            tick = driver.sim.tick

            def tick_with_initial_mode(*args, **kwargs):
                if not args and kwargs == {"mode": 5} and not driver.command_link.received:
                    return tick(mode=initial_mode)
                return tick(*args, **kwargs)

            driver.sim.tick = tick_with_initial_mode

        with patch.object(original_plant, "reset_and_claim", claim_in_mode):
            obs, _ = env.reset(seed=seed, options=dict(layout="parallel", fast_envelope=True,
                                                      soft_switch=False, independent_exam=True))
        driver = env.driver
        initial = dict(time=env.start, generation=env.packet["generation"])
        tape = FinishedTape(env.start, driver.row.pose, seed, initial["generation"],
                            meter=meter, fixture=fixture, driver=driver)
        driver.scorer_tape = tape
        original_mask = env.physical_mask
        original_primitives = original_plant.primitives

        def mask():
            available = original_mask()
            if hold is None:
                return available
            restricted = np.zeros_like(available)
            if available[hold]:
                restricted[hold] = True
            else:
                restricted[6] = True
            return restricted

        env.physical_mask = mask
        planner_ns = 0

        def shuffled(action, state, pivot, units, **kwargs):
            nonlocal planner_ns
            if action != 0 or driver.leg == 0:
                return original_primitives(action, state, pivot, units, **kwargs)
            began = perf_counter_ns()
            command = planner(fixture, _public(driver, state), driver.leg)
            planner_ns += perf_counter_ns() - began
            return encode_body_velocity(units, 1, (0, 0), *map(float, command), HIGH_GEAR)

        with patch.object(original_plant, "primitives", shuffled) if planner else nullcontext():
            try:
                while not env.done:
                    began = perf_counter_ns()
                    p = env.packet["public"]
                    before = _public(driver, p)
                    allowed = env.action_masks()
                    if hold is not None:
                        action = hold if allowed[hold] else 6
                    elif static:
                        action = static.choose(None, allowed, obs["actor"][:100])
                    elif method == RL:
                        leg = driver.leg
                        frame = observation(fixture, before, leg, history)
                        legal = action_mask(fixture, before, leg) & allowed[NATIVE_ACTIONS]
                        if legal.any():
                            inference = perf_counter_ns()
                            option = actor(None, frame, legal=legal)
                            meter.inference.append(perf_counter_ns() - inference)
                            action = int(NATIVE_ACTIONS[option])
                        else:
                            action = 6
                    else:
                        desired = 1 if driver.leg == 4 else 0
                        action = desired if allowed[desired] else 6
                    decision_ns = perf_counter_ns() - began
                    planner_ns = 0
                    if not allowed[action]:
                        if action != 6:
                            raise RuntimeError("D attempted to bypass a physical movement mask")
                        env.physical_mask = lambda: np.array([False] * 6 + [True])
                    try:
                        obs, _, _, _, info = env.step(action)
                    finally:
                        env.physical_mask = mask
                        meter.decisions.append(decision_ns + planner_ns)
                    if method == RL:
                        history.append(telemetry_row(before, _public(driver, env.packet["public"]), info["tau_s"]))
                terminal = dict(info, true_p5_mm=env.packet["score"]["true_p5_mm"])
            except ExamInterrupted:
                terminal = json.loads((directory / "independent-exam-stop.json").read_text())
                tape.interrupted(driver, directory)
                terminal["true_p5_mm"] = 1000 * math.dist(tape.last[:2], driver.points[-1])

        tape.save(directory / "native.npz")
        steps, contacts, geom, terminal_mm = source_score(directory, initial, terminal)
        elapsed = terminal["elapsed_s"]
        if steps != driver.physics.exam.count or not math.isclose(steps / 1000, elapsed, abs_tol=1e-7):
            raise RuntimeError("D native monitor and signed scorer disagree about exposure")
        rows = np.asarray([r[:12] for r in meter.tape])
        yaw = np.abs(rows[:, 9])
        lateral = np.abs(rows[:, 8])
        weights = rows[:, 1]
        reason = terminal["reason"]
        gap = min(geom["edge_min_bracket_m"][0], geom["post_min_m"], float(rows[:, 10].min()))
        meter.rejected_allocations = driver.rejected_allocations
        return dict(outcome=reason, elapsed_s=elapsed, min_clearance_m=gap, collisions=contacts or int(reason == "collision"),
                    off_wing=int(reason == "off_wing"), protection=int(reason in ("safety_stop", "exam_interrupted")),
                    examiner_steps=steps, max_corner_step_m=geom["max_corner_step_m"], travelled_m=tape.travel,
                    reversals=tape.reversals, terminal_position_m=terminal_mm / 1000,
                    terminal_heading_deg=math.degrees(abs(wrap(tape.last[2] - TAG_YAW))),
                    cte_rms_m=float(np.sqrt(np.average(lateral**2, weights=weights))),
                    yaw_rms_deg=math.degrees(float(np.sqrt(np.average(yaw**2, weights=weights)))),
                    switches=len(tape.events), ordinary_switches=sum(e["ordinary"] for e in tape.events),
                    interlock_blocks=0, **{f"mode_{m}_fraction": float(weights[rows[:, 5] == m].sum() / elapsed)
                                           for m in (1, 2, 3, 4, 5)}), tape.events
