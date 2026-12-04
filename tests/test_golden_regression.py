"""Fresh, two-engine regression against the frozen seven-action and H16 fixtures."""
import math
import tempfile
from pathlib import Path

import pytest

from .golden_measurements import (
    ENDPOINT_LIMIT_MM, GOLDEN_ROOT, RMS_LIMIT_MM, archived_positions, check_limits, collect_gazebo, h16_intervals,
    live_positions, read, record_mujoco_h16, record_mujoco_sequence, save,
)
from .test_four_conditions import test_four_condition_full_route


@pytest.fixture(scope="module")
def replay_dir():
    GOLDEN_ROOT.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="run.", dir=GOLDEN_ROOT))
    print(f"Golden replay evidence: {path}", flush=True)
    return path


@pytest.mark.parametrize("restart", (1, 2))
def test_identical_actions_483_ticks(restart):
    GOLDEN_ROOT.mkdir(parents=True, exist_ok=True)
    replay_dir = Path(tempfile.mkdtemp(prefix=f"restart-{restart}.", dir=GOLDEN_ROOT))
    collect_gazebo(replay_dir, "sequence")
    record_mujoco_sequence(replay_dir)
    result = {"restart": restart, "archive_common_window": archived_positions(), "replay": live_positions(replay_dir),
              "limits_mm": {"rms": RMS_LIMIT_MM, "endpoint": ENDPOINT_LIMIT_MM},
              "comparison": "full-precision millimetres, inclusive upper bounds"}
    save(replay_dir / "trajectory-regression.json", result)
    for measurement in (result["archive_common_window"], result["replay"]):
        check_limits(measurement)


def test_h16_feedback_switch_and_release(replay_dir):
    collect_gazebo(replay_dir, "h16")
    record_mujoco_h16(replay_dir)
    assert read(replay_dir / "gazebo-h16/physics-attestation.json")["validated"]
    observed = {engine: h16_intervals(replay_dir / f"{engine}-h16") for engine in ("gazebo", "mujoco")}
    save(replay_dir / "h16-intervals-ns.json", observed)
    expected = {"fast": 20_000_000, "switch_while_moving": 300_000_000, "exit_center": 1_020_000_000}
    assert observed["gazebo"] == observed["mujoco"] == expected


def test_original_delayed_terminal_windows(replay_dir):
    from .v2_historical_rpm import recover
    rows = recover()
    save(replay_dir/"original-delayed-rpm.json",rows)
    # recover() validates each sealed native identity, the FIFO clock, and any
    # supplied wheel tape. Unknown and measured outcomes both describe the archive.
    assert len(rows) == 6 and len({r["expected_original"] for r in rows}) == 6
    for row in rows:
        evidence = row["wheel_evidence"]
        if evidence["rpm_qualified"] is None:
            assert evidence["missing_original_ns"] and not evidence["violations_ns"]
            assert row["archive_status"] == "历史归档不可判定（非 V2 缺陷）"
        elif evidence["rpm_qualified"]:
            assert not evidence["missing_original_ns"] and not evidence["violations_ns"]
            assert row["archive_status"] == "历史原件及延迟前缀证实轮速合格"
        else:
            assert evidence["violations_ns"]
            assert row["archive_status"] == "历史原件证实轮速超限"


def test_trajectory_limits_compare_unrounded_measurements():
    measurement = dict(common_ticks=483, macro_inputs_equal=True, rms_mm=RMS_LIMIT_MM, endpoint_mm=ENDPOINT_LIMIT_MM)
    check_limits(measurement)
    for change in (dict(rms_mm=math.nextafter(RMS_LIMIT_MM, math.inf)),
                   dict(endpoint_mm=math.nextafter(ENDPOINT_LIMIT_MM, math.inf)),
                   dict(rms_mm=math.nan), dict(endpoint_mm=-1.),
                   dict(common_ticks=482), dict(macro_inputs_equal=False)):
        with pytest.raises(AssertionError):
            check_limits({**measurement, **change})


def test_route_quorum_counts_verified_handoffs_and_every_safety_result():
    from bench.v2_regression import route_gate
    from .test_four_conditions import CASES

    cases = [dict(engine=e, condition=c, method="M1", reason="success", observed_hits=0,
                  min_clearance_m=.075, true_p5_mm=12., wheel_feedback={"wheels": 4},
                  native_dwells={"P1": {"qualified": True}, "P5": {"qualified": True}})
             for e in ("gazebo", "mujoco") for c in CASES]
    cases[0].update(reason="timeout", remaining_handoff_windows=1)
    cases[5].update(reason="early_finish", true_p5_mm=103.14)
    assert route_gate(cases)["passed"] and route_gate(cases)["completed"] == 6
    assert not route_gate(cases[:-1])["passed"]
    for fault in (dict(min_clearance_m=.049), dict(observed_hits=1), dict(reason="off_wing")):
        assert not route_gate([{**cases[0], **fault}, *cases[1:]])["passed"]
    for fault in (dict(reason="timeout"), dict(true_p5_mm=50.01), dict(native_dwells={}),
                  dict(native_dwells={"P1": {"qualified": True}, "P5": {"qualified": False}})):
        fewer = [*cases[:2], {**cases[2], **fault}, *cases[3:]]
        assert route_gate(fewer)["completed"] == 5 and not route_gate(fewer)["passed"]
