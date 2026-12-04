import math

import numpy as np
import pytest

from wing_mj.v3.route import (
    CONDITIONS, FIT_SEEDS, TARGET_SEEDS, WIDTH, Public, domain, make_reference,
    observation, target_route, telemetry_row, training_route,
)


def public(pose, mode=5, steer=0., rpm=0.):
    return Public(np.array(pose), np.zeros(3), np.repeat(steer, 4), np.repeat(rpm, 4), mode)


def test_geometry_and_body_observation_are_rigid_motion_invariant():
    arc = target_route("A", TARGET_SEEDS[0])
    pose = [.45, .03, .10]
    x, s = observation(arc, public(pose), .4, [])
    yaw = 1.28
    c, sine = math.cos(yaw), math.sin(yaw)
    r = np.array([[c, sine], [-sine, c]])
    shift = [13., 51.]
    source = arc.samples
    moved = make_reference(source[:, :2] @ r + shift, source[:, 4], source[:, 5])
    p = [*(np.array(pose[:2]) @ r + shift), pose[2] + yaw]
    new, _ = observation(moved, public(p), s, [])
    assert new.shape == (WIDTH,)
    # The re-sampled curve has negligible floating-point/curvature error.
    np.testing.assert_allclose(x, new, atol=.012, rtol=0.)


def test_heldout_family_fingerprints_and_seeds_are_distinct():
    target = {target_route(topology, seed).fingerprint for topology in "ABC" for seed in TARGET_SEEDS}
    fit = {training_route(seed * 100 + i, level).fingerprint
           for seed in FIT_SEEDS for i in range(10) for level in range(3)}
    assert len(target) == 18 and fit.isdisjoint(target)
    with pytest.raises(ValueError):
        training_route(TARGET_SEEDS[0], 0)
    with pytest.raises(ValueError):
        domain(TARGET_SEEDS[0], 0)
    assert CONDITIONS["extreme"] == (.30, 25, 80)


def test_end_padding_survey_validity_and_confirmed_mode():
    ref = target_route("C", TARGET_SEEDS[0])
    end = ref.samples[-1]
    row = telemetry_row(public([0., 0., 0.], 3), public([0., 0., 0.], 2, .02, 5.), 1.)
    x, s = observation(ref, public(end[:3]), ref.length - .1, [row])
    assert s == pytest.approx(ref.length)
    assert not x[9:117].reshape(12, 9)[:, -1].any()
    assert x[-16 + 9] == 1 and np.sum(x[-8:-1]) == 1
    assert np.isfinite(x).all()
    bad = Public(end[:3], np.zeros(3), np.zeros(4), np.zeros(4), 5, valid=False)
    assert not observation(ref, bad, s, [row])[0].any()


def test_project_stays_on_the_active_side_of_a_hairpin():
    x = np.linspace(0., 3., 60)
    xy = np.vstack((np.column_stack((x, x*0)), [[3.2, .15], [3., .30]],
                    np.column_stack((x[-2::-1], .30 + x[-2::-1]*0))))
    ref = make_reference(xy, .40, .40)
    pose = np.array([1.05, .26, 0.])
    outbound = ref.project(pose, 1.0)
    inbound = ref.project(pose, ref.length - 1.0)
    assert outbound < 2. and inbound > 4.


def test_iqm_includes_fractional_quartiles_and_roster_pairs():
    from wing_mj.v3.evaluate import assignments, identity
    from wing_mj.v3.report import iqm

    assert iqm([1, 2, 99]) == pytest.approx((.25 + 2 + .25*99) / 1.5)
    jobs = list(assignments())
    ids = {identity(c) for c in jobs}
    assert len(ids) == len(jobs) == 1152
    for topology in "ABCD":
        for condition in CONDITIONS:
            assert sum(c["topology"] == topology and c["condition"] == condition for c in jobs) == 72
