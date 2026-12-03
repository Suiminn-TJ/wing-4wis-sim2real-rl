"""Fresh, two-engine regression against the frozen seven-action and H16 fixtures."""
import tempfile
from pathlib import Path

import pytest

from .golden_measurements import (
    GOLDEN_ROOT, archived_positions, check_limits, collect_gazebo, h16_intervals,
    live_positions, read, record_mujoco_h16, record_mujoco_sequence, save,
)
from .test_four_conditions import test_four_condition_full_route


@pytest.fixture(scope="module")
def replay_dir():
    GOLDEN_ROOT.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="run.", dir=GOLDEN_ROOT))
    print(f"Golden replay evidence: {path}", flush=True)
    return path


def test_identical_actions_483_ticks(replay_dir):
    collect_gazebo(replay_dir, "sequence")
    record_mujoco_sequence(replay_dir)
    result = {"archive_common_window": archived_positions(), "replay": live_positions(replay_dir),
              "comparison": "millimetres at 0.01 mm, ROUND_HALF_UP"}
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
    missing = {r["expected_original"]: r["wheel_evidence"]["missing_original_ns"]
               for r in rows if r["native_window"] is None}
    assert not missing, (f"{len(missing)}/6 original RPM windows incomplete, "
                         f"{sum(map(len, missing.values()))} original wheel frames missing. "
                         f"See {replay_dir}/original-delayed-rpm.json")
