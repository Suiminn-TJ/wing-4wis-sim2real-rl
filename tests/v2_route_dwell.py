"""Independently check the control receipts and every millisecond of each dwell."""
import csv
import gzip
import json
import math

import numpy as np

from gate_b.terminal_score import within_truth_tolerance
from gate_scene.geometry import TAG_YAW, route
from wing_mj.fast_early import DWELL, TICK, geometry

NATIVE_NS = 1_000_000
SUBSTEPS = TICK // NATIVE_NS
# contacts.cpp stores %.8f and the feedback socket stores 14 significant digits.
GAZEBO_POSE_ATOL = 5.01e-9


def wheel_feedback(area, engine, start_ns, native_steps, seed, generation):
    """Verify all completed Mode-Switch & Handover FSM feedback periods on the original sensor clock."""
    expected = native_steps // SUBSTEPS
    if native_steps <= 0 or not isinstance(start_ns, int):
        raise ValueError("invalid evaluation window")
    if engine == "mujoco":
        with np.load(area / "native.npz", allow_pickle=False) as raw:
            if (raw["seed"].item() != seed or raw["world_id"].item() != generation[0]
                    or raw["generation"].item() != generation[-1]):
                raise ValueError("wrong MuJoCo wheel-feedback episode")
            stamps, rpm = raw["stamps"], raw["rpm"]
            if stamps.dtype.kind not in "iu" or stamps.shape != (expected,):
                raise ValueError("incomplete native Mode-Switch & Handover FSM timestamp array")
            if not np.array_equal(stamps, start_ns + np.arange(1, expected + 1) * TICK):
                raise ValueError("MuJoCo measured wheel timestamp discontinuity")
            if rpm.shape != (expected, 4) or not np.isfinite(rpm).all():
                raise ValueError("invalid MuJoCo measured wheel channels")
    elif engine == "gazebo":
        # Match the tape to the same world/epoch used by the 1 ms examiner.
        window = json.loads((area / "native-window.json").read_bytes())
        if (window["epoch"] != list(generation) or window["start_exclusive_ns"] != start_ns
                or window["counted_steps"] != native_steps):
            raise ValueError("wrong native scoring window for wheel feedback")
        path = (area / window["source"]).with_name("controls.jsonl.gz")
        count = 0
        with gzip.open(path, "rt") as stream:
            for count, line in enumerate(stream, 1):
                row = json.loads(line)
                at = start_ns + count * TICK
                if (row["seed"] != seed or row["generation"] != generation[-1]
                        or round(row["start_s"] * 1e9) != at - TICK
                        or round(row["end_s"] * 1e9) != at):
                    raise ValueError(f"Gazebo feedback clock or epoch mismatch at {at}")
                values = row["measured_rpm"]
                if len(values) != 4 or not all(map(math.isfinite, values)):
                    raise ValueError(f"invalid four-wheel measurement at {at}")
        if count != expected:
            raise ValueError(f"expected {expected} native Mode-Switch & Handover FSM feedback frames, found {count}")
    else:
        raise ValueError(f"unknown wheel-feedback source {engine}")
    return dict(frames=expected, wheels=4, sample_period_ns=TICK, start_ns=start_ns,
                first_ns=start_ns+TICK if expected else None,
                last_ns=start_ns+expected*TICK if expected else None,
                native_tail_ms=native_steps % SUBSTEPS)


def _legacy_ingress_end(area, observation):
    # Early tapes have the native pose/RPM arrays but stored the leg only in
    # the public pose tap. Its stamp is source time; the leg is recorded at
    # receipt. Use it only when the measured delay was constant over the run.
    delay = observation["min_ns"]
    if delay is None or delay != observation["max_ns"]:
        raise ValueError("ambiguous legacy public receive clock")
    previous = None
    with (area/"public-pose.csv").open() as stream:
        for row in csv.DictReader(stream):
            stamp = round(float(row["sim_s"])*1e9)
            leg = int(row["leg"])
            if leg == 1 and previous is not None and previous == (stamp-TICK, 0):
                return stamp-TICK+int(delay)
            previous = stamp, leg
    raise ValueError("missing legacy P1 transition")


def _mujoco_windows(area, handoff, observation):
    with np.load(area / "native.npz", allow_pickle=False) as raw:
        stamps, poses, rpm = (raw[k] for k in ("stamps", "poses", "rpm"))
        if (stamps.ndim != 1 or np.any(np.diff(stamps) != TICK)
                or poses.shape != (len(stamps), SUBSTEPS, 6) or rpm.shape != (len(stamps), 4)):
            raise ValueError("incomplete MuJoCo controls or native tape")
        if "leg" in raw:
            legs = raw["leg"]
            if legs.shape != stamps.shape or not np.any(legs == 0):
                raise ValueError("missing native P1 transition")
            last_ingress = int(stamps[np.flatnonzero(legs == 0)[-1]])
        else:
            last_ingress = _legacy_ingress_end(area, observation)
        windows = []
        for at in (last_ingress, handoff):
            times = np.arange(at-DWELL, at+TICK, TICK, dtype=np.int64)
            indices = np.searchsorted(stamps, times)
            if np.any(indices >= len(stamps)) or not np.array_equal(stamps[indices], times):
                raise ValueError("missing MuJoCo dwell receipt")
            blocks = poses[indices]
            # The last of the twenty integration states is the control receipt.
            # Keep the initial endpoint once, then all 25 complete intervals.
            native = np.concatenate((blocks[0, -1:, :], blocks[1:].reshape(-1, 6)))
            windows.append((at, blocks[:, -1], rpm[indices], native))
        return windows


def _gazebo_windows(area, handoff):
    controls, = area.rglob("controls.jsonl.gz")
    receipts = {}
    last_ingress = None
    with gzip.open(controls, "rt") as stream:
        for row in map(json.loads, stream):
            stamp = round(row["end_s"] * 1e9)
            if stamp in receipts:
                raise ValueError("duplicate Gazebo control timestamp")
            receipts[stamp] = (row["true_pose"], row["measured_rpm"])
            if row["leg"] == 0:
                last_ingress = stamp
    if last_ingress is None:
        raise ValueError("no Gazebo P1 transition")
    ends = (last_ingress, handoff)
    # Gazebo 11 dispatches WorldUpdateEnd with the pre-increment simulation
    # stamp. The frozen scorer records the pose reached at Mode-Switch & Handover FSM end_ns under
    # contacts.sim_ns = end_ns - 1 ms.
    wanted = {t-NATIVE_NS for at in ends for t in range(at-DWELL, at+NATIVE_NS, NATIVE_NS)}
    poses = {}
    contacts, = area.rglob("contacts.csv.gz")
    with gzip.open(contacts, "rt") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        clock = header.index("sim_ns")
        columns = [header.index(k) for k in ("x", "y", "z", "roll", "pitch", "yaw")]
        for row in reader:
            stamp = int(row[clock])
            if stamp in wanted:
                if stamp in poses:
                    raise ValueError("duplicate Gazebo native dwell timestamp")
                poses[stamp] = [float(row[i]) for i in columns]
    if poses.keys() != wanted:
        raise ValueError("missing Gazebo native dwell timestamp")
    windows = []
    for at in ends:
        times = range(at-DWELL, at+TICK, TICK)
        if any(t not in receipts for t in times):
            raise ValueError("missing Gazebo dwell receipt")
        control, rpm = zip(*(receipts[t] for t in times), strict=True)
        native = [poses[t-NATIVE_NS] for t in range(at-DWELL, at+NATIVE_NS, NATIVE_NS)]
        windows.append((at, np.asarray(control), np.asarray(rpm), np.asarray(native)))
    return windows


def _measure(poses, goal, yaw, p1):
    distances, angles = zip(*(geometry((p[0], p[1], p[5]), goal, yaw) for p in poses), strict=True)
    distance, angle = max(distances), max(angles)
    return dict(ok=bool(within_truth_tolerance(distance, angle, p1=p1)), max_mm=1000*distance,
                max_deg=math.degrees(angle), min_mm=1000*min(distances))


def verify_dwells(area, engine, angle):
    transport, = area.rglob("dr-transport.jsonl")
    link = json.loads(transport.read_bytes())
    handoff = int(link["delivered_commands"]["exit"]["source_ns"])
    if engine == "mujoco":
        windows = _mujoco_windows(area, handoff, link["observation"])
        offset, atol = 0, 0.
    elif engine == "gazebo":
        windows = _gazebo_windows(area, handoff)
        offset, atol = -NATIVE_NS, GAZEBO_POSE_ATOL
    else:
        raise ValueError(f"unknown dwell engine {engine!r}")
    result = {}
    goals = route(angle)
    for (name, goal, yaw), (at, control, rpm, native) in zip(
            (("P1", goals[0], TAG_YAW), ("P5", goals[-1], math.radians(angle))), windows, strict=True):
        if (control.shape != (DWELL//TICK+1, 6) or rpm.shape != (DWELL//TICK+1, 4)
                or native.shape != (DWELL//NATIVE_NS+1, 6)
                or not all(np.isfinite(samples).all() for samples in (control, rpm, native))):
            raise ValueError(f"incomplete or nonfinite {name} dwell")
        delta = np.max(np.abs(control-native[::SUBSTEPS]), axis=1)
        if np.max(delta) > atol:
            raise ValueError(f"{name} native and control pose clocks disagree by {max(delta):.9g}")
        control_tick_score = _measure(control, goal, yaw, name == "P1")
        native_score = _measure(native, goal, yaw, name == "P1")
        peak = float(np.max(np.abs(rpm)))
        result[name] = dict(**control_tick_score, start_ns=at-DWELL, end_ns=at, frames=len(control),
                            max_rpm=peak, rpm_frames=len(rpm), native_frames=len(native),
                            native_start_ns=at-DWELL+offset, native_end_ns=at+offset,
                            native_clock_offset_ns=offset, native_geometry=native_score,
                            max_pose_component_delta=float(np.max(delta)),
                            first_pose_component_delta=float(delta[0]), last_pose_component_delta=float(delta[-1]),
                            qualified=bool(control_tick_score["ok"] and native_score["ok"] and peak <= .5))
    return result


def remaining_handoff_windows(area, case, start_ns):
    """Count eligible P5 dwells with time for the frozen 1.020 s exit, offline."""
    steps = case["native_steps"]
    if case["reason"] != "timeout" or steps != round(case["timeout_s"] * 1000):
        raise ValueError("requires a complete timed-out route")
    if case["engine"] == "mujoco":
        with np.load(area / "native.npz", allow_pickle=False) as raw:
            poses = np.vstack((raw["start_pose"], raw["poses"].reshape(-1, 6)))
            rpm = raw["rpm"]
        offset = 0
    else:
        window = json.loads((area / "native-window.json").read_bytes())
        file = area / window["source"]
        poses = np.full((steps + 1, 6), np.nan)
        with gzip.open(file, "rt") as stream:
            for row in csv.DictReader(stream):
                elapsed = int(row["sim_ns"]) - start_ns
                if 0 <= elapsed <= steps * NATIVE_NS:
                    ix, residual = divmod(elapsed, NATIVE_NS)
                    if residual or np.isfinite(poses[ix, 0]):
                        raise ValueError("invalid native Gazebo sample clock")
                    poses[ix] = [float(row[k]) for k in ("x", "y", "z", "roll", "pitch", "yaw")]
        with gzip.open(file.with_name("controls.jsonl.gz"), "rt") as stream:
            rpm = np.array([json.loads(line)["measured_rpm"] for line in stream])
        offset = -1  # same integration boundary as verify_dwells()
    if (poses.shape != (steps+1, 6) or rpm.shape != (steps//SUBSTEPS, 4)
            or not np.isfinite(poses).all() or not np.isfinite(rpm).all()):
        raise ValueError("incomplete physical dwell series")
    from gate_b.terminal_score import P5_TRUTH_M, TRUTH_YAW_RAD
    goal = route(case["angle"])[-1]
    yaw = poses[:, 5] - math.radians(case["angle"])
    inside = ((np.linalg.norm(poses[:, :2]-goal, axis=1) <= P5_TRUTH_M)
              & (np.abs(np.arctan2(np.sin(yaw), np.cos(yaw))) <= TRUTH_YAW_RAD))
    slow = np.max(np.abs(rpm), axis=1) <= .5
    # 501 native poses and 26 control receipts include both dwell endpoints.
    pose_misses = np.r_[0, np.cumsum(~inside)]
    rpm_misses = np.r_[0, np.cumsum(~slow)]
    ends = np.arange(DWELL//TICK+1, len(rpm)+1)
    ends = ends[ends*TICK+1_020_000_000 <= steps*NATIVE_NS]
    native = ends*SUBSTEPS+offset
    return int(np.count_nonzero((pose_misses[native+1] == pose_misses[native-DWELL//NATIVE_NS])
                                & (rpm_misses[ends] == rpm_misses[ends-DWELL//TICK-1])))
