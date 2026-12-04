import math

import numpy as np
import pytest

from wing_mj.v3.route import wrap
from wing_mj.v4.baselines import PLAN_MARGIN, _rotation_shuffles
from wing_mj.v4.control import TURN_RADIUS, integrate
from wing_mj.v4.route import source_fixture


def test_shuffle_rotates_with_reversible_bounded_arcs():
    scene = source_fixture("W4", 433012, 2)
    spin, = np.flatnonzero(scene.travel == 0)
    start, goal = scene.knots[spin:spin + 2]
    path = _rotation_shuffles(scene, start, goal)
    assert path and sum(a[1] != b[1] for a, b in zip(path, path[1:])) >= 2
    previous = start
    for target, direction, curve, distance in path:
        assert abs(curve) <= 1 / TURN_RADIUS and distance > 0
        command = (direction, 0., direction * curve)
        for t in np.linspace(0, distance, 11):
            assert scene.clearance(integrate(previous, command, t)) > PLAN_MARGIN - .002
        np.testing.assert_allclose(integrate(previous, command, distance), target, atol=1e-9)
        previous = target
    assert math.dist(previous[:2], goal[:2]) < 1e-9
    assert wrap(previous[2] - goal[2]) == pytest.approx(0., abs=1e-9)
