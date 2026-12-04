"""Guard the 4–5 cm early handoff and the rotary hysteresis."""
import math

import numpy as np
import pytest

from wing_mj.v3.route import CONDITIONS, Public
from wing_mj.v4.control import CRAB, CRUISE, HOLD, OMNI, SPIN, action_mask, expert, terminal_corridor, twist
from wing_mj.v4.native import NativeWing
from wing_mj.v4.observation import reward
from wing_mj.v4.route import HOLDOUT_SEEDS, heldout_fixture


def public(pose, mode):
    return Public(pose, np.zeros(3), np.zeros(4), np.zeros(4), mode)


@pytest.mark.parametrize("family,leg", [("W1", 1), ("W3", 1), ("W4", 1), ("W5", 1)])
def test_mode1_remains_masked_with_five_centimeters_of_lateral_travel(family, leg):
    scene = heldout_fixture(family, HOLDOUT_SEEDS[0])
    direction = scene.deltas[leg, :2] / scene.travel[leg]
    pose = scene.knots[leg + 1].copy()
    pose[:2] -= .050 * direction
    mask = action_mask(scene, public(pose, 2), leg)
    assert not mask[CRUISE]
    assert mask[CRAB] and mask[OMNI]


def test_rotary_entry_and_exit_bands_differ_and_require_heading():
    scene = heldout_fixture("W4", HOLDOUT_SEEDS[0])
    leg = 5
    pose = scene.knots[leg].copy()
    pose[0] -= .032
    before = action_mask(scene, public(pose, 5), leg)
    after = action_mask(scene, public(pose, 3), leg)
    assert not before[CRUISE] and not before[SPIN] and before[OMNI]
    assert not after[CRUISE] and after[SPIN] and not after[OMNI]
    pose[2] = scene.knots[leg + 1, 2]
    assert not action_mask(scene, public(pose, 3), leg)[SPIN]
    pose = scene.knots[-1]
    assert np.flatnonzero(action_mask(scene, public(pose, 2), len(scene.deltas) - 1)).tolist() == [HOLD]


def test_native_delayed_interlock_does_not_dispatch_stale_mode1():
    scene = heldout_fixture("W4", HOLDOUT_SEEDS[0])
    with NativeWing(scene, CONDITIONS["extreme"], scene.seed, adaptive=True) as plant:
        while plant.leg == 0 and plant.outcome == "live":
            plant.observe()
            plant.step(expert(scene, plant.current, plant.leg))
        assert plant.leg == 1
        assert any(command["mode"] == 1 for command in plant.commands)
        assert not plant.action_mask()[CRUISE]
        plant.step(CRUISE)
        assert plant.leg in (1, 2)
        assert plant.interlock_blocks > 0
        assert plant.mode in (2, 5)
        assert plant.exam.minimum >= .050


def test_stall_cost_does_not_change_the_safety_or_pose_terms():
    args = dict(gap=.09, distance=.02, yaw=.03, progress=0, duration=.46, switches=0, outcome="live")
    assert math.isclose(reward(**args) - reward(**args, stalled=True), 2.4 * args["duration"])


def test_tight_longitudinal_approach_centers_before_allowing_forward_motion():
    scene = heldout_fixture("W3", HOLDOUT_SEEDS[-1])
    leg = len(scene.deltas) - 1
    margin = terminal_corridor(scene)
    assert margin is not None
    pose = scene.knots[leg].copy()
    pose[1] -= .020
    off_center = public(pose, 1)
    assert np.flatnonzero(action_mask(scene, off_center, leg, corridor_margin=margin)).tolist() == [OMNI]
    command = twist(scene, off_center, leg, OMNI, corridor_margin=margin)
    assert command[0] == 0. and command[1] > 0.
    centered = public(scene.knots[leg], 5)
    assert twist(scene, centered, leg, OMNI, corridor_margin=margin)[0] > 0.
    assert terminal_corridor(heldout_fixture("W5", HOLDOUT_SEEDS[-1])) is None
