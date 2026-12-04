"""Native MuJoCo corridor rollouts with released H16 control and an isolated 1 ms examiner."""
from collections import deque
import ctypes as ct
from dataclasses import dataclass
import math

import numpy as np

from wing_mj.h16_bridge import LocalSession

from gate_a.mission import claim_after_reset, tick_option
from gate_b.actions import MODE, MOVE_LIMIT_S, ROTATION, ROTATION_LIMIT_S
from gate_b.exam_stop import NativeExam
from gate_b.plant import encode_body_velocity
from gate_h16.units import HIGH_GEAR, ModeArbiterUnits
from wing_mj.physics import ChassisPhysics, RPM
from .route import DURATION, FLOOR, Public, body, observation, telemetry_row, wrap
from .vector import command, legacy, library, meta

TICK = .02
REASONS = ("live", "success", "timeout", "exam_interrupted", "collision", "dock_miss", "handover_fault")


class _ExamStop(RuntimeError):
    pass


class CorridorExam:
    """Private shadow of the registered walls. Stop before a new 1 ms step."""
    def __init__(self, ref, physics):
        self.boundary = ref.boundary
        self.native = NativeExam((ct.c_double * 3)(1.e8, 1.e8, 0.),
                                 self.boundary.ctypes.data, len(self.boundary))
        pose = np.ascontiguousarray(physics.frame().pose, dtype=np.float64)
        physics._arm_exam(ct.byref(self.native), pose.ctypes.data)
        self.initial_gap = float(self.native.clearance)
        self.minimum, self.steps, self.hits = self.initial_gap, 0, 0
        self.stop_pose = None
        self.wall_start = physics.data.time
        self.last_min = self.initial_gap
        if self.native.stop:
            raise ValueError("native reset is inside the fail-stop margin")

    def record(self, count, poses, _masks, hits, now):
        self.steps += count
        self.hits += int(hits[0]) + int(hits[1])
        if not 1 <= count <= 20 or abs(now - self.wall_start - self.steps * .001) > 1.e-7:
            self.native.stop = 2
        self.last_min = library().v3_wall_min(self.boundary.ctypes.data, len(self.boundary),
                                            poses.ctypes.data, count)
        self.minimum = min(self.minimum, self.last_min)
        if self.native.stop or self.hits or not math.isfinite(self.last_min):
            self.stop_pose = poses[max(0, count - 1)].copy()
            raise _ExamStop("native safety examiner ended the episode")


class FlatSensors:
    @staticmethod
    def capture(_frame, _time, _generation):
        # Wheel publications are parsed from the released wire. Gyro is
        # sampled by the public odometer alongside each confirmed wire row.
        return None

    @staticmethod
    def ready(_generation, _time):
        return True

    @staticmethod
    def height(_x, _y):
        return 0.


@dataclass(frozen=True)
class Feedback:
    reward: float
    tau: float
    outcome: int
    min_clearance: float
    mode_changes: int
    dense: np.ndarray
    last_mode: int
    slip: float

    def row(self):
        return (self.reward, self.tau, self.outcome, self.min_clearance,
                round(self.tau / TICK), self.mode_changes, 0.)


class NativeRoute:
    def __init__(self, ref, domain, seed, *, trace=False):
        self.ref = ref
        self.metadata = meta(ref)
        self.sensor_seed = seed
        self.domain = domain
        self.delay = domain[2] // 20
        if domain[2] not in range(0, 81, 20):
            raise ValueError("unsupported observation and command transport delay")
        self.history = deque(maxlen=6)
        self.queued = []
        self.log = [] if trace else None
        self.cursor, self.truth_cursor = 0., 0.
        self.dwell = self.truth_dwell = 0
        self.outcome = 0
        self.mode = 5
        self.exiting = False
        self.switches = 0
        self.physics = ChassisPhysics(flat=True, mu=domain[0], steer_rpm=domain[1])
        sensors = FlatSensors()
        self.sim = LocalSession(self.physics, sensors, sensors)
        self.units = ModeArbiterUnits.from_session(self.sim)
        rng = np.random.default_rng(seed)
        x, y, yaw = map(float, ref.samples[0, :3])
        jitter = rng.uniform(-.009, .009, size=2)
        self.pose = np.array([x, y, yaw])
        try:
            self.sim.socket.frame = self.physics.reset(x + jitter[0], y + jitter[1],
                                                      yaw + rng.uniform(-.014, .014))
            self.sim.socket.invalidate()
            row = claim_after_reset(self.sim, self.sim.read(), sensors, self.mode, None)
            self.start = self.physics.data.time
            self.exam = CorridorExam(ref, self.physics)
            self.physics.exam = self.exam
            self.snapshots = deque([self._public(row, integrate=False)] * (self.delay + 1),
                                   maxlen=self.delay + 1)
            self.elapsed = 0.
        except BaseException:
            self.close()
            raise

    def close(self):
        self.sim.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def current(self):
        return self.snapshots[0]

    def _public(self, row, *, integrate):
        angle, rpm = np.asarray(row.angles), np.asarray(row.rpm)
        rolling = rpm * (.0535 * RPM)
        u, v = np.mean(rolling * np.cos(angle)), np.mean(rolling * np.sin(angle))
        gyro = float(self.sim.socket.frame.sensors[-1, 2])
        if integrate:
            self.pose[2] = wrap(self.pose[2] + TICK * gyro)
            self.pose[:2] += TICK * body(np.array([u, v]), -self.pose[2])
            tick = self.exam.steps // 20
            if tick % 5 == 0:
                x, y, _, _, _, yaw = self.sim.socket.frame.pose
                truth = np.array([x, y, yaw], dtype=np.float32)
                station = self.ref.project(truth, self.truth_cursor)
                odom = self.pose.astype(np.float32)
                library().v3_tag(self.ref.samples.ctypes.data, self.metadata.ctypes.data,
                                 truth.ctypes.data, station, math.sin(tick + self.sensor_seed),
                                 odom.ctypes.data)
                self.pose[:] = odom
        if self.sim.control.phase == "drive" and self.sim.control.selection:
            self.mode = int(self.sim.control.selection[0])
        return Public(self.pose.copy(), np.array((u, v, gyro)), angle, rpm, self.mode)

    def observe(self):
        actor, self.cursor = observation(self.ref, self.current, self.cursor, self.history)
        old, mask = legacy(self.ref, self.current, self.cursor, self.history, self.elapsed)
        return actor, mask, old

    def critic(self):
        mu, rpm, delay = self.domain
        return np.array([mu / 2, rpm / 75, delay / 500, self.exam.last_min], dtype=np.float32)

    def _truth(self):
        pose = self.physics.frame().pose
        frame = self.sim.socket.frame
        actual = body(self.physics.data.qvel[:2], pose[5])
        slip = float(np.max(self.physics.tire_trace[:, 0]))
        rate = float(np.max(np.abs(frame.steer_rates)))
        return pose, np.array([*actual / .62, slip / .62, rate / (50 * RPM)], dtype=np.float32)

    def step(self, action, *, auxiliary=False):
        if self.outcome or action not in range(7):
            raise ValueError("terminal world or illegal macro")
        started, old = self.elapsed, self.current
        progress = self.truth_cursor
        switches, accumulated_margin, active = 0, 0., 0.
        minimum, samples, slip = self.exam.last_min, [], 0.
        limit = round((ROTATION_LIMIT_S if action in ROTATION else MOVE_LIMIT_S) / TICK)
        if action == 6:
            limit = 10
        former_mode = self.mode
        while self.elapsed - started < 4.5 - 1.e-8:
            p = self.current
            self.cursor = self.ref.project(p.pose, self.cursor)
            vx, vy, yaw, px, py = map(float, command(self.ref, p, self.cursor, action))
            neutral = encode_body_velocity(self.units, self.mode, (0, 0), 0., 0., 0., HIGH_GEAR)
            cmd = encode_body_velocity(self.units, MODE[action] or self.mode, (int(px), int(py)),
                                       vx, vy, yaw, HIGH_GEAR)
            self.queued.append(cmd)
            applied = self.queued.pop(0) if len(self.queued) > self.delay else neutral
            selection = (applied["mode"], tuple(applied["pivot"]) if applied["mode"] == 4 else None)
            ready = self.sim.control.phase == "drive" and self.sim.control.selection == selection
            try:
                if self.exiting:
                    self.sim.tick(mode=self.mode, exiting=True)
                else:
                    tick_option(self.sim, applied)
                row = self.sim.read()
            except _ExamStop:
                self.elapsed = self.exam.steps * .001
                minimum = min(minimum, self.exam.last_min)
                self.outcome = 4 if self.exam.hits or minimum < FLOOR else 3
                break
            self.elapsed = self.exam.steps * .001
            self.snapshots.append(self._public(row, integrate=True))
            duration = self.elapsed - started
            truth, labels = self._truth()
            self.truth_cursor = self.ref.project((truth[0], truth[1], truth[5]), self.truth_cursor)
            minimum = min(minimum, self.exam.last_min)
            margin = float(np.clip((.080 - self.exam.last_min) / .030, 0., 1.))
            accumulated_margin += TICK * margin * margin
            slip = float(labels[2] * .62)
            if self.mode != former_mode:
                switches += 1
                former_mode = self.mode
            if auxiliary:
                samples.append(np.r_[telemetry_row(old, self.current, duration), labels])
            terminal = self.ref.samples[-1]
            observed_near = math.dist(self.current.pose[:2], terminal[:2]) <= .016
            observed_aligned = abs(wrap(self.current.pose[2] - terminal[2])) <= math.radians(3)
            near = math.dist(truth[:2], terminal[:2]) <= .050
            aligned = abs(wrap(truth[5] - terminal[2])) <= math.radians(3)
            stopped = max(map(abs, row.rpm)) <= .5
            self.dwell = self.dwell + 1 if observed_near and observed_aligned and stopped else 0
            self.truth_dwell = self.truth_dwell + 1 if near and aligned and stopped else 0
            self.exiting |= self.dwell >= 26
            if row.fault:
                self.outcome = 6
            elif self.exiting and self.sim.control.phase == "idle" and self.sim.control.centered and not row.owner:
                self.outcome = 1 if self.truth_dwell >= 26 else 5
            elif self.elapsed >= DURATION - 1.e-8:
                self.outcome = 2
            active += int(ready and self.sim.control.phase == "drive")
            tangent = self.ref.sample(min(self.ref.length, self.cursor + .20))[2]
            aligned_rotation = (action in ROTATION and active
                                and abs(wrap(tangent - self.current.pose[2])) < math.radians(3))
            if self.outcome or (not self.exiting and (active >= limit or aligned_rotation)):
                break
        tau = self.elapsed - started
        self.history.append(telemetry_row(old, self.current, tau))
        self.switches += switches
        penalty = {1: 40., 2: -20., 3: -50., 4: -50., 5: -20., 6: -50.}
        reward = 5 * (self.truth_cursor - progress) - tau - accumulated_margin - .04 * switches
        result = Feedback(reward + penalty.get(self.outcome, 0.), tau, self.outcome, minimum, switches,
                          np.asarray(samples, dtype=np.float32).reshape(-1, 20), self.mode, slip)
        if self.log is not None:
            at = self.ref.sample(self.cursor)
            self.log.append(dict(sim_s=self.elapsed, x=float(self.current.pose[0]), y=float(self.current.pose[1]),
                                 requested=action, actual_mode=self.mode, actual_switches=switches,
                                 max_slip_mps=slip, curvature_inv_m=float(at[3]),
                                 heading_error_rad=float(wrap(at[2]-self.current.pose[2])),
                                 minimum_clearance_m=minimum, handover=self.sim.control.phase,
                                 reason=REASONS[self.outcome], tau_s=tau))
        return result
