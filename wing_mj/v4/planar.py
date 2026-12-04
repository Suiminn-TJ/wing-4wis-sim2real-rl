"""Source-only planar rollouts with shared tracking, survey, reward and action semantics."""

from collections import deque
import math

import numpy as np

from wing_mj.v3.route import Public, body, telemetry_row, wrap
from .control import CAPTURE_POS, CAPTURE_YAW, MODES, action_mask, integrate, legal_action, safe_twist, twist
from .observation import advance_leg, observation, reference_error, reward
from .route import POSITION_TOLERANCE

DT = .046
WHEEL_X = np.array([.185, .185, -.185, -.185])
WHEEL_Y = np.array([.130, -.130, .130, -.130])


class PlanarWing:
    def __init__(self, fixture, domain, seed):
        self.fixture, self.domain = fixture, domain
        self.rng = np.random.default_rng(seed)
        self.pose = fixture.knots[0] + self.rng.uniform(-1, 1, size=3) * [.006, .006, .010]
        self.mode = 1
        self.leg = self.truth_leg = 0
        self.velocity = np.zeros(3)
        self.angles = np.zeros(4)
        self.delay = round(domain[2] / 1000 / DT)
        public = self._public()
        self.snapshots = deque([public] * (self.delay + 1), maxlen=self.delay + 1)
        self.commands = deque([np.zeros(3) for _ in range(self.delay)])
        self.history = deque(maxlen=6)
        self.gap = self.minimum = fixture.clearance(self.pose)
        self.outcome = "live"
        self.elapsed = self.dwell = self.high_water = self.last_progress_s = 0.

    @property
    def current(self):
        return self.snapshots[0]

    def _public(self):
        u, v, yaw = self.velocity
        wheel_u, wheel_v = u - yaw * WHEEL_Y, v + yaw * WHEEL_X
        nominal = np.arctan2(wheel_v, wheel_u)
        angular = (nominal - self.angles + math.pi / 2) % math.pi - math.pi / 2
        rate = self.domain[1] * 2 * math.pi / 60
        self.angles += np.clip(angular, -rate * DT, rate * DT)
        rpm = (wheel_u * np.cos(self.angles) + wheel_v * np.sin(self.angles)) / (.0535 * 2 * math.pi / 60)
        pose = self.pose + self.rng.uniform(-1, 1, size=3) * [.003, .003, .006]
        return Public(pose, self.velocity.copy(), self.angles.copy(), rpm, self.mode)

    def observe(self):
        self.leg = advance_leg(self.fixture, self.current.pose, self.leg)
        return observation(self.fixture, self.current, self.leg, self.history)

    def action_mask(self):
        return action_mask(self.fixture, self.current, self.leg)

    def critic(self):
        return np.array([self.domain[0] / 2, self.domain[1] / 75, self.domain[2] / 500, self.gap], dtype=np.float32)

    def step(self, action):
        fixture, old = self.fixture, self.current
        start = self.elapsed
        station = fixture.project(self.pose, self.truth_leg)
        action = legal_action(self.action_mask(), action)
        selected = MODES[action] or self.mode
        switches = int(selected != self.mode)
        steering_time = 0 if not switches else .21 + (12.5 / self.domain[1]) + self.delay * DT
        handover_ticks = math.ceil(steering_time / DT)
        value = 0.
        for tick in range(handover_ticks + 10):
            leg = self.leg
            requested = np.zeros(3)
            if tick >= handover_ticks and self.action_mask()[action]:
                self.mode = selected
                requested = safe_twist(fixture, self.current, twist(fixture, self.current, leg, action),
                                       self.domain[2] / 1000)
            self.commands.append(requested)
            command = self.commands.popleft()
            limit = np.array([1.75, 1.45, 3.5]) * min(1., self.domain[0] / .6) * DT
            self.velocity += np.clip(command - self.velocity, -limit, limit)
            self.pose = integrate(self.pose, self.velocity, DT)
            self.elapsed += DT
            self.snapshots.append(self._public())
            self.leg = advance_leg(fixture, self.current.pose, self.leg)
            self.truth_leg = advance_leg(fixture, self.pose, self.truth_leg, tolerance=POSITION_TOLERANCE)
            self.gap = fixture.clearance(self.pose)
            self.minimum = min(self.minimum, self.gap)
            _, distance, yaw, next_station, _ = reference_error(fixture, self.pose, self.truth_leg)
            if next_station > self.high_water + .012:
                self.high_water, self.last_progress_s = next_station, self.elapsed
            end = fixture.knots[-1]
            terminal = self.leg == len(fixture.deltas) - 1
            stopped = math.hypot(*self.velocity[:2]) < .014 and abs(self.velocity[2]) < .03
            captured = (terminal and stopped and math.dist(self.pose[:2], end[:2]) <= CAPTURE_POS + .004
                        and abs(wrap(self.pose[2] - end[2])) <= CAPTURE_YAW + .006)
            self.dwell = self.dwell + DT if captured else 0.
            if self.gap < .053:
                self.outcome = "protection"
            elif self.dwell >= .52:
                self.outcome = "success"
            elif self.elapsed > 90 or self.elapsed - self.last_progress_s > 12:
                self.outcome = "timeout"
            stalled = (not captured and stopped and tick >= handover_ticks
                       and self.elapsed - self.last_progress_s > .75)
            value += reward(gap=self.gap, distance=distance, yaw=yaw, progress=next_station - station,
                            duration=DT, outcome=self.outcome, switches=int(switches and tick == handover_ticks),
                            stalled=stalled)
            station = next_station
            if self.outcome != "live" or self.leg != leg:
                break
        duration = self.elapsed - start
        self.history.append(telemetry_row(old, self.current, duration))
        return value, duration, int(self.mode != old.mode)
