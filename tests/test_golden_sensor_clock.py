"""Protect the seven-action source clock from duplicate, missing and contradictory packets."""
import gzip
import json

import pytest

from gate_a.ros_sensors import SensorWindow
from gate_a.imu_source_stamp import ImuSourceStamp
from .golden_clock.audit import audit_clock


def test_late_dds_receipt_cannot_replace_fresher_acquisition():
    view = SensorWindow()
    view.put("imu", .060, 1, (2, 0, 0))
    view.put("imu", .055, 2, (1, 0, 0))
    assert view.inertial(.060) == (.060, (2, 0, 0))
    assert view.inertial(.055) == (.055, (1, 0, 0))


def test_disagreeing_native_message_and_source_stamp_are_rejected(tmp_path):
    (tmp_path / "native-imu.bin").write_bytes(ImuSourceStamp.record.pack(6, 5, 4, *range(10)))
    with pytest.raises(ValueError, match="contradicts"):
        ImuSourceStamp(tmp_path).read()


def test_every_native_source_must_reach_the_wire_interval(tmp_path):
    with gzip.open(tmp_path / "controls.jsonl.gz", "wt") as writer:
        writer.write('{"start_s": 1.0}\n{"end_s": 1.01}\n')
    (tmp_path / "native-sensor-clock.csv").write_text(
        "imu,1000000000,999000000,999000000,1000000000\n"
        "imu,1005000000,1004000000,1004000000,1005000000\n"
        "ray,1007000000,1007000000,1007000000\n"
        "imu,1010000000,1009000000,1009000000,1010000000\n")
    messages = tmp_path / "ros-imu-link.jsonl"
    messages.write_text("".join(json.dumps({"ros_ns": t, "native_ns": t - 1_000_000}) + "\n"
                                for t in (1_000_000_000, 1_005_000_000, 1_010_000_000)))
    assert audit_clock(tmp_path)["ros_matched"] == 3
    good = messages.read_text().splitlines(keepends=True)
    messages.write_text("".join(good[:2]))
    with pytest.raises(ValueError, match="did not deliver"):
        audit_clock(tmp_path)
    messages.write_text("".join([*good, good[0]]))
    with pytest.raises(ValueError, match="unique"):
        audit_clock(tmp_path)
