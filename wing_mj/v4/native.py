"""Native 3D chassis, delayed public wheel receipts and an independent 1 ms monitor."""

from collections import deque
import ctypes as ct
import math

import numpy as np

from wing_mj.h16_bridge import LocalSession

from gate_a.mission import claim_after_reset, tick_option
from gate_b.exam_stop import NativeExam
from gate_b.plant import encode_body_velocity
from gate_h16.units import HIGH_GEAR, ModeArbiterUnits
from wing_mj.physics import ChassisPhysics, RPM
from wing_mj.v3.native import FlatSensors
from wing_mj.v3.route import Public, body, telemetry_row, wrap
from .control import (
    CAPTURE_POS, CAPTURE_YAW, CONTROL_PERIOD, MODES, action_mask, legal_action, safe_twist,
    terminal_corridor, twist,
)
from .observation import advance_leg, decoupling, observation, reference_error, reward
from .route import FLOOR, POSITION_TOLERANCE, YAW_TOLERANCE

TIME_CAP = 135.
MACRO_TICKS = 23
SETTLE_TICKS = 26
HANDOVER_TICKS = 180
POSITION_TAG_PERIOD = 5


class ExaminationStop(RuntimeError):
    pass


class WingExam:
    def __init__(self, fixture, physics):
        self.boundary = fixture.boundary
        self.steps = self.hits = 0
        self.start = physics.data.time
        self.native = NativeExam((ct.c_double * 3)(1.e8, 1.e8, 0.),
                                 self.boundary.ctypes.data, len(self.boundary), boundary_pad=.005)
        pose = np.ascontiguousarray(physics.frame().pose, dtype=np.float64)
        physics._arm_exam(ct.byref(self.native), pose.ctypes.data)
        self.minimum = self.native.clearance
        self.tail = pose
        if self.native.stop:
            raise ValueError("V4 reset falls inside the independent protection corridor")

    def record(self, count, poses, masks, hits, now):
        self.steps += count
        self.hits += int(hits[0]) + int(hits[1])
        self.tail = poses[count - 1].copy()
        self.minimum = min(self.minimum, self.native.window_minimum)
        if not 1 <= count <= 20 or abs(now - self.start - self.steps * .001) > 1e-7:
            self.native.stop = 2
        if self.native.stop or self.hits or not math.isfinite(self.native.window_minimum):
            raise ExaminationStop("independent 1 ms V4 protection stopped the chassis")


class NativeWing:
    def __init__(self, fixture, domain, seed, *, trace=False, shuffle=False, adaptive=False,
                 telemetry=None, initial_mode=1, align_terminal=False):
        self.fixture, self.domain, self.seed = fixture, domain, seed
        self.rng = np.random.default_rng(seed)
        self.history = deque(maxlen=6)
        self.trace = [] if trace else None
        self.shuffle = shuffle
        self.adaptive = adaptive
        self.corridor_margin = terminal_corridor(fixture) if adaptive and align_terminal else None
        self.telemetry = telemetry
        self.interlock_blocks = 0
        self.events = []
        self.leg = self.truth_leg = 0
        self.mode = initial_mode
        self.outcome = "live"
        self.distance_sq = self.yaw_sq = self.travel = 0.
        self.reversals = self.direction = self.dwell = self.truth_dwell = 0
        self.mode_steps = dict.fromkeys((1, 2, 5, 3), 0)
        self.exiting = False
        self.last_progress_s = self.high_water = self.elapsed = 0.
        self.physics = ChassisPhysics(flat=True, mu=domain[0], steer_rpm=domain[1])
        sensors = FlatSensors()
        self.sim = LocalSession(self.physics, sensors, sensors)
        self.units = ModeArbiterUnits.from_session(self.sim)
        self.odom = fixture.knots[0].copy()
        start = self.odom + self.rng.uniform(-1, 1, size=3) * [.006, .006, .010]
        self.delay = domain[2] // 20
        try:
            self.sim.socket.frame = self.physics.reset(*start)
            self.sim.socket.invalidate()
            row = claim_after_reset(self.sim, self.sim.read(), sensors, self.mode, None)
            self.exam = WingExam(fixture, self.physics)
            self.physics.exam = self.exam
            self.last_pose = self.truth()
            if self.telemetry is not None:
                self.telemetry.steering.update(0., self.sim.socket.angle_ref, row.angles)
            self.public = deque([self._public(row)] * (self.delay + 1), maxlen=self.delay + 1)
            initial = encode_body_velocity(self.units, self.mode, (0, 0), 0., 0., 0., HIGH_GEAR)
            self.commands = deque([initial] * self.delay)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.sim.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def truth(self):
        pose = self.physics.frame().pose
        return np.array((pose[0], pose[1], pose[5]))

    @property
    def current(self):
        return self.public[0]

    def _public(self, row):
        angles, rpm = np.asarray(row.angles), np.asarray(row.rpm)
        rolling = rpm * (.0535 * RPM)
        velocity = np.array([np.mean(rolling * np.cos(angles)), np.mean(rolling * np.sin(angles))])
        gyro = float(self.sim.socket.frame.sensors[-1, 2])
        tick = self.exam.steps // 20
        if tick:
            self.odom[2] = wrap(self.odom[2] + CONTROL_PERIOD * gyro)
            self.odom[:2] += CONTROL_PERIOD * body(velocity, -self.odom[2])
        if tick % POSITION_TAG_PERIOD == 0:
            # A surveyed 10 Hz tag emulates a quantized, noisy public camera pose.
            truth = self.truth()
            local = np.r_[body(truth[:2] - self.fixture.knots[0, :2], self.fixture.knots[0, 2]),
                          wrap(truth[2] - self.fixture.knots[0, 2])]
            local += self.rng.uniform(-1, 1, size=3) * [.002, .002, .004]
            local = np.rint(local / [.002, .002, .004]) * [.002, .002, .004]
            self.odom[:2] = self.fixture.knots[0, :2] + body(local[:2], -self.fixture.knots[0, 2])
            self.odom[2] = wrap(self.fixture.knots[0, 2] + local[2])
        return Public(self.odom.copy(), np.r_[velocity, gyro], angles, rpm, self.mode)

    def observe(self):
        self.leg = advance_leg(self.fixture, self.current.pose, self.leg)
        return observation(self.fixture, self.current, self.leg, self.history)

    def action_mask(self):
        return action_mask(self.fixture, self.current, self.leg, corridor_margin=self.corridor_margin)

    def critic(self):
        return np.array([self.domain[0] / 2, self.domain[1] / 75, self.domain[2] / 500,
                         self.exam.native.clearance], dtype=np.float32)

    def _event(self, before, decision):
        p = self.current
        _, _, _, station, section = reference_error(self.fixture, p.pose, self.leg)
        ordinary = bool(self.leg < len(self.fixture.deltas) - 1 and station >= .30)
        self.events.append(dict(sim_s=self.elapsed, x=self.last_pose[0], y=self.last_pose[1],
                                wing_clearance_m=self.fixture.clearance(self.last_pose, wing_only=True),
                                corridor_width_m=self.fixture.width(section)[0],
                                decoupling_deg=math.degrees(decoupling(section)), before=before,
                                after=self.mode, leg=self.leg, ordinary=ordinary, **decision))

    def _track(self, row, duration, stage, chosen):
        f = self.fixture
        actual = self.truth()
        delta = actual[:2] - self.last_pose[:2]
        self.travel += math.hypot(*delta)
        forward = body(delta, actual[2])[0] / max(duration, 1e-9)
        if self.mode == 1 and abs(forward) >= .030:
            direction = int(math.copysign(1, forward))
            self.reversals += int(bool(self.direction) and direction != self.direction)
            self.direction = direction
        self.last_pose = actual
        self.mode_steps[self.mode] += round(duration / .001)
        self.truth_leg = advance_leg(f, actual, self.truth_leg, tolerance=POSITION_TOLERANCE)
        _, lateral, yaw, station, _ = reference_error(f, actual, self.truth_leg)
        self.distance_sq += duration * lateral ** 2
        self.yaw_sq += duration * yaw ** 2
        if station > self.high_water + .012:
            self.high_water, self.last_progress_s = station, self.elapsed
        if self.telemetry is not None:
            self.telemetry.sample(self.elapsed, duration, actual, self.mode, self.truth_leg, station, lateral, yaw,
                                  self.exam.native.window_minimum, float(decoupling(f.sample(station))), stage)
        if self.trace is not None:
            self.trace.append((self.elapsed, *actual, self.mode, chosen, self.truth_leg, station,
                               lateral, yaw, self.exam.native.window_minimum, stage))
        if row is not None:
            goal = f.knots[-1]
            observed = self.current.pose
            stopped = max(map(abs, row.rpm)) <= .5
            cap_pos = .035 if self.shuffle else CAPTURE_POS
            cap_yaw = math.radians(2.5) if self.shuffle else CAPTURE_YAW
            self.dwell = self.dwell + 1 if (self.leg == len(f.deltas) - 1 and stopped
                                           and math.dist(observed[:2], goal[:2]) <= cap_pos
                                           and abs(wrap(observed[2] - goal[2])) <= cap_yaw) else 0
            self.truth_dwell = self.truth_dwell + 1 if (stopped and math.dist(actual[:2], goal[:2]) <= POSITION_TOLERANCE
                                                       and abs(wrap(actual[2] - goal[2])) <= YAW_TOLERANCE) else 0
            self.exiting |= self.dwell >= SETTLE_TICKS
            if row.fault:
                self.outcome = "handover_fault"
            elif self.exiting and self.sim.control.phase == "idle" and self.sim.control.centered and not row.owner:
                self.outcome = "success" if self.truth_dwell >= SETTLE_TICKS else "dock_miss"
            elif self.elapsed >= TIME_CAP or (not self.exiting and self.elapsed - self.last_progress_s > (52 if self.shuffle else 20)):
                self.outcome = "timeout"
        return station, lateral, yaw

    def step(self, action, *, planner=None):
        if self.outcome != "live" or action not in range(len(MODES)):
            raise ValueError("illegal action or ended V4 episode")
        old, started, events = self.current, self.elapsed, len(self.events)
        station = self.fixture.project(self.last_pose, self.truth_leg)
        if self.adaptive:
            action = legal_action(self.action_mask(), action)
        selected = MODES[action] or self.mode
        active = 0
        total_reward = 0.
        _, _, _, public_station, section = reference_error(self.fixture, old.pose, self.leg)
        decision = dict(decision_s=started, decision_leg=self.leg, action=action, requested=selected,
                        decision_station_m=public_station, decision_decoupling_deg=math.degrees(decoupling(section)),
                        decision_wing_clearance_m=self.fixture.clearance(old.pose, wing_only=True))
        for _ in range(HANDOVER_TICKS):
            public = self.current
            leg = self.leg
            requested = (twist(self.fixture, public, leg, action, corridor_margin=self.corridor_margin)
                         if planner is None else planner(self.fixture, public, leg))
            guarded = safe_twist(self.fixture, public, requested, self.domain[2] / 1000)
            command = encode_body_velocity(self.units, selected, (0, 0), *map(float, guarded), HIGH_GEAR)
            self.commands.append(command)
            applied = self.commands.popleft()
            if self.adaptive:
                legal = self.action_mask()
                active_axes = any(applied[axis] for axis in ("forward", "left", "turn"))
                stale_motion = not legal[MODES.index(applied["mode"])] and (active_axes or applied["mode"] != self.mode)
                if not legal[action] or stale_motion:
                    self.interlock_blocks += 1
                    applied = encode_body_velocity(self.units, self.mode, (0, 0), 0., 0., 0., HIGH_GEAR)
            ready = self.sim.control.phase == "drive" and self.sim.control.selection == (applied["mode"], None)
            previous = self.elapsed
            before = self.mode
            measured = self.sim.socket.frame.angles if self.telemetry is not None else None
            try:
                if self.exiting:
                    self.sim.tick(mode=self.mode, exiting=True)
                else:
                    tick_option(self.sim, applied)
                row = self.sim.read()
            except ExaminationStop:
                row = None
                if self.fixture.clearance(self.truth(), wing_only=True) <= 0:
                    self.outcome = "off_wing"
                else:
                    self.outcome = "collision" if self.exam.hits else "protection"

            self.elapsed = self.exam.steps * .001
            if self.sim.control.phase == "drive" and self.sim.control.selection is not None:
                self.mode = self.sim.control.selection[0]
            if row is not None:
                if self.telemetry is not None:
                    self.telemetry.wheels(self.elapsed, self.sim.socket.angle_ref, row.angles,
                                          self.sim.forwarded_velocity, measured)
                self.public.append(self._public(row))
                self.leg = advance_leg(self.fixture, self.current.pose, self.leg)
            next_station, distance, yaw = self._track(row, self.elapsed - previous, self.sim.control.phase, action)
            if self.mode != before:
                self._event(before, decision)
            motion = self.current.twist
            stalled = (self.adaptive and not self.exiting and not self.dwell
                       and self.sim.control.phase == "drive" and self.elapsed - self.last_progress_s > .75
                       and math.hypot(*motion[:2]) < .018 and abs(motion[2]) < .035)
            total_reward += reward(gap=self.exam.native.window_minimum, distance=distance, yaw=yaw,
                                   progress=next_station - station, duration=self.elapsed - previous,
                                   switches=int(self.mode != before), outcome=self.outcome, stalled=stalled)
            station = next_station
            active += int(ready and self.mode == selected)
            if self.outcome != "live" or (not self.exiting and (self.leg != leg or active >= MACRO_TICKS or (self.adaptive and not self.action_mask()[action]))):
                break
        duration = self.elapsed - started
        self.history.append(telemetry_row(old, self.current, duration))
        return total_reward, duration, len(self.events) - events

    def result(self):
        goal = self.fixture.knots[-1]
        ticks = max(1, sum(self.mode_steps.values()))
        return dict(outcome=self.outcome, elapsed_s=self.elapsed, min_clearance_m=self.exam.minimum,
                    collisions=self.exam.hits + int(self.outcome == "collision" and not self.exam.hits),
                    off_wing=int(self.outcome == "off_wing"), protection=int(self.outcome == "protection"),
                    examiner_steps=self.exam.steps, max_corner_step_m=self.exam.native.peak,
                    cte_rms_m=math.sqrt(self.distance_sq / max(.001, self.elapsed)),
                    yaw_rms_deg=math.degrees(math.sqrt(self.yaw_sq / max(.001, self.elapsed))),
                    interlock_blocks=self.interlock_blocks,
                    travelled_m=self.travel, reversals=self.reversals, switches=len(self.events),
                    ordinary_switches=sum(e["ordinary"] for e in self.events),
                    terminal_position_m=math.dist(self.last_pose[:2], goal[:2]),
                    terminal_heading_deg=math.degrees(abs(wrap(self.last_pose[2] - goal[2]))),
                    **{f"mode_{mode}_fraction": n / ticks for mode, n in self.mode_steps.items()})
