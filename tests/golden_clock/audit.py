"""Check the clocks actually produced and delivered during this specific trial."""
import csv
import gzip
import json


def audit_clock(engine):
    with gzip.open(engine / "controls.jsonl.gz", "rt") as stream:
        first, *rest = map(json.loads, stream)
    start = round(first["start_s"] * 1e9)
    end = round(rest[-1]["end_s"] * 1e9)
    # A source event at 7 ms after each control epoch is the real 10 Hz scan.
    # The IMU publishes on the 5 ms grid from the previous completed ODE step.
    expected_imu = set(range(start, end + 1, 5_000_000))
    expected_ray = set(range(start + 7_000_000, end + 1, 100_000_000))
    seen_imu, seen_ray = set(), set()
    with (engine / "native-sensor-clock.csv").open() as stream:
        for kind, clock, *fields in csv.reader(stream):
            t = int(clock)
            if not start <= t <= end:
                continue
            if kind == "imu":
                link, acquisition, emission = map(int, fields)
                if not (t not in seen_imu and t == emission == acquisition + 1_000_000 and link == acquisition):
                    raise ValueError(f"wrong IMU source or duplicated native callback at {t}")
                seen_imu.add(t)
            if kind == "ray":
                if t in seen_ray or tuple(map(int, fields)) != (t, t):
                    raise ValueError(f"wrong native laser acquisition at {t}")
                seen_ray.add(t)
    if seen_imu != expected_imu or seen_ray != expected_ray:
        raise ValueError("native sensor period, phase, or packet count is inconsistent with the real wire epoch")
    delivered = set()
    with (engine / "ros-imu-link.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            t = row["ros_ns"]
            if start <= t <= end:
                if t in delivered or row["native_ns"] != t - 1_000_000:
                    raise ValueError(f"DDS packet does not have a unique matching native IMU acquisition at {t}")
                delivered.add(t)
    if delivered != expected_imu:
        raise ValueError("ROS did not deliver all native IMU messages in the scored interval")
    return {"start_ns": start, "end_ns": end, "native_imu": len(seen_imu), "ros_matched": len(delivered),
            "native_scans": len(seen_ray), "imu_acquisition_to_header_ns": 1_000_000}


def audit_joints(engine, start, end):
    """At wire time t, the chassis has published the completed t−20ms joints."""
    period = 20_000_000
    expected = set(range(start-period, end, period))
    received = set()
    with (engine / "ros-joint-receipts.csv").open() as stream:
        for stamp, writer_ns, reader_ns, joints in csv.reader(stream):
            stamp = int(stamp)
            if stamp in expected:
                if stamp in received or int(joints) != 8 or min(int(writer_ns),int(reader_ns)) <= 0:
                    raise ValueError(f"invalid actual joint cohort at {stamp}")
                received.add(stamp)
    if received != expected:
        raise ValueError("missing completed joint-state acquisitions on the real Mode-Switch & Handover FSM grid")
    return {"joint_receipts": len(received), "required_joint_lag_ns": period,
            "ros_offers": (engine / "ros-offers.txt").read_text().splitlines()}
