import numpy as np
import pytest

from wing_mj.v4.report import METRICS, METHODS, iqm, paired_bootstrap


def test_v4_bootstrap_uses_paired_cases_and_fractional_iqm():
    assert iqm(np.array([0., 3., 9.])) == pytest.approx(3.5)
    sample = np.arange(24., dtype=float).reshape(4, 2, 3)
    values = {method: {metric: sample for metric in METRICS} for method in METHODS}
    _, paired = paired_bootstrap(values, resamples=37)
    assert all((value, lo, hi, n) == (0., 0., 0., 37) for _, _, value, lo, hi, n in paired)
