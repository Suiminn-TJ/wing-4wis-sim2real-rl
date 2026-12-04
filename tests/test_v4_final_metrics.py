from itertools import product

import numpy as np
import pytest

from wing_mj.v4 import final_report
from wing_mj.v4.final_eval import METHODS, RL, RunTelemetry
from wing_mj.v4.route import CONDITIONS, FIT_SEEDS, HOLDOUT_SEEDS


def test_final_iqm_disregards_unfinished_rows_only_for_conditional_input():
    assert final_report.estimate(np.array([10., 20., 30., 135.]), "iqm") == 25.
    assert final_report.estimate(np.array([10., 20., 30., np.nan]), "iqm") == 20.
    assert np.isnan(final_report.estimate(np.array([np.nan]), "iqm"))


def test_final_bootstrap_pairs_scene_and_training_seed(monkeypatch):
    monkeypatch.setattr(final_report, "N_BOOT", 32)
    rows = []
    for condition, scenario, method in product(CONDITIONS, HOLDOUT_SEEDS, METHODS):
        for fit in FIT_SEEDS if method == RL else (0,):
            value = float(10 + 3 * (scenario % 4) + tuple(CONDITIONS).index(condition))
            row = dict(family="W4", condition=condition, seed=scenario, method=method, fit_seed=fit)
            row.update({metric: value for metric in final_report.METRICS})
            if method == RL:
                row["cte_rms_m"] += .004
            rows.append(row)
    _, effects = final_report.bootstrap(rows, ("W4",), "W4")
    for result in effects:
        if result["metric"] == "cte_rms_m":
            assert result["point"] == pytest.approx(4.)
            assert result["lo"] == pytest.approx(4.)
            assert result["hi"] == pytest.approx(4.)
            assert result["finite_replicates"] == 32


def test_corner_mode_round_trip_without_motion_is_ineffective():
    telemetry = RunTelemetry()
    for t in (.02, .04, .06):
        telemetry.sample(t, .02, np.zeros(3), 5, 5, 1., .001, .002, .071, 0., "drive")
    events = [dict(sim_s=.02, before=5, after=3, leg=5, ordinary=True),
              dict(sim_s=.04, before=3, after=5, leg=5, ordinary=True)]
    result = telemetry.summary(events)
    assert result["ineffective_switches"] == 2
    assert result["effective_switches"] == 0
    assert result["cte_p95_m"] == pytest.approx(.001)
    assert result["onnx_p95_ms"] is None
