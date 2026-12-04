from collections import deque
import math

import numpy as np
import pytest

from wing_mj.v3.route import Public, body, telemetry_row
from wing_mj.v4.observation import WIDTH, advance_leg, decoupling, observation, reward
from wing_mj.v4.route import FAMILIES, FLOOR, HOLDOUT_SEEDS, POSITION_TOLERANCE, heldout_fixture, source_fixture


def test_v4_holdout_geometry_and_seed_isolation():
    fingerprints = set()
    for family in FAMILIES:
        for seed in HOLDOUT_SEEDS:
            with pytest.raises(ValueError):
                source_fixture(family, seed, 2)
            fixture = heldout_fixture(family, seed)
            fingerprints.add(fixture.fingerprint)
            samples = fixture.sample(np.linspace(0, fixture.station[-1], 481))
            assert np.all(np.isfinite(fixture.width(samples)))
            if family == "W1":
                assert 2 <= np.count_nonzero(np.abs(fixture.deltas[:, 1]) > 0) <= 3
                assert fixture.knots[-1, 0] < fixture.knots[1, 0]
                assert fixture.deltas[-1, 1] == 0
            assert min(fixture.clearance(p[:3]) for p in samples) >= FLOOR + .020, (family, seed)
            assert np.any(decoupling(samples) >= math.pi / 3) == (family != "W2")
    assert len(fingerprints) == 30
    sources = {source_fixture(family, seed, level).fingerprint
               for family in FAMILIES for seed in range(200, 220) for level in range(3)}
    assert fingerprints.isdisjoint(sources)


@pytest.mark.parametrize("family", ["W2", "W4"])
def test_v4_zero_distance_spin_and_narrow_transit(family):
    fixture = heldout_fixture(family, HOLDOUT_SEEDS[0])
    leg, = np.flatnonzero(fixture.travel == 0)
    a, b = fixture.station[leg:leg + 2]
    points = fixture.sample(np.linspace(a, b, 11))
    np.testing.assert_allclose(points[:, :2], np.broadcast_to(points[0, :2], (11, 2)))
    assert abs(points[-1, 2] - points[0, 2]) == pytest.approx(math.pi / 2)
    assert advance_leg(fixture, points[4, :3], leg) == leg
    assert advance_leg(fixture, points[-1, :3], leg) == leg + 1
    out_start, out_end = fixture.station[leg + 1:leg + 3]
    width, = fixture.width(fixture.sample(.40 * out_start + .60 * out_end))
    assert .56 <= width <= .60


def test_v4_public_observation_rigid_transform_and_feedback():
    fixture = heldout_fixture("W4", HOLDOUT_SEEDS[1])
    pose = fixture.knots[1].copy()
    pose[:2] += [.01, -.015]
    pose[2] += .03
    old = Public(pose, np.array([.09, .03, .04]), np.zeros(4), np.zeros(4), 1)
    public = Public(pose, old.twist, np.array([.1, .2, .1, .2]), np.full(4, .7), 2)
    history = deque([telemetry_row(old, public, .25)], maxlen=6)
    actual = observation(fixture, public, 1, history)
    assert actual.shape == (WIDTH,)
    assert actual[197:213].tolist() == pytest.approx(history[-1].tolist())
    shift, yaw = np.array([3.2, -12.9]), 2.18
    transformed = fixture.transformed(yaw, shift)
    assert transformed.fingerprint == fixture.fingerprint
    new_pose = np.r_[body(pose[:2], -yaw) + shift, pose[2] + yaw]
    shifted = Public(new_pose, public.twist, public.angles, public.rpm, 2)
    np.testing.assert_allclose(actual, observation(transformed, shifted, 1, history), atol=1e-6)


def test_v4_truth_gate_uses_task_tolerance_independently_of_public_precision():
    fixture = heldout_fixture("W4", HOLDOUT_SEEDS[0])
    checkpoint = fixture.knots[1].copy()
    checkpoint[0] -= .041
    assert advance_leg(fixture, checkpoint, 0) == 0
    assert advance_leg(fixture, checkpoint, 0, tolerance=POSITION_TOLERANCE) == 1
    checkpoint[0] -= .015
    assert advance_leg(fixture, checkpoint, 0, tolerance=POSITION_TOLERANCE) == 0


def test_v4_reward_prioritizes_clearance_then_fidelity():
    def score(**changes):
        params = dict(gap=.1, distance=0., yaw=0., progress=0., duration=1., switches=0, outcome="live")
        return reward(**(params | changes))

    assert score(outcome="off_wing") < score(gap=.051) < score(gap=.070) < score(gap=.079) < score()
    assert score(distance=.050, duration=.2) < score(duration=1.)
    assert score(yaw=math.radians(3), duration=.2) < score(duration=1.)
    assert score(switches=1, progress=.10) > score()
