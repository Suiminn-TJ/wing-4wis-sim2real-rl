import numpy as np
import pytest

from wing_mj.v3.route import CONDITIONS
from wing_mj.v4.control import expert
from wing_mj.v4.native import ExaminationStop, NativeWing
from wing_mj.v4.route import HOLDOUT_SEEDS, heldout_fixture


def test_v4_independent_exam_checks_every_physics_millisecond():
    seed = HOLDOUT_SEEDS[0]
    with NativeWing(heldout_fixture("W2", seed), CONDITIONS["nominal"], seed) as plant:
        plant.observe()
        plant.step(expert(plant.fixture, plant.current, plant.leg))
        assert plant.exam.steps > 20
        assert plant.exam.steps == round(plant.elapsed * 1000)
        assert plant.exam.minimum >= .050
        assert plant.exam.native.boundary_pad == .005
        plant.physics.data.qpos[1] = .077
        before = plant.exam.steps
        with pytest.raises(ExaminationStop):
            plant.physics.step(np.zeros(4), np.zeros(4))
        assert plant.exam.steps == before + 1
        assert plant.exam.native.stop
        assert plant.mode == 1
