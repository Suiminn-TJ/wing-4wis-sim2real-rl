"""Join original native wheel telemetry to the sealed Gazebo dwell, if available."""
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TICK_NS = 20_000_000
STEP_NS = 1_000_000


def original_window(case, archive, tape):
    native = archive/case["native_source"]
    if hashlib.sha256(native.read_bytes()).hexdigest() != case["native_sha256"]:
        raise ValueError(f"native archive checksum mismatch: {native}")
    end = case["p5_public_dwell_complete_ns"]
    wanted = set(range(end-500_000_000, end+TICK_NS, TICK_NS))
    poses = {}
    with gzip.open(native, "rt") as source:
        for row in csv.DictReader(source):
            # WorldUpdateEnd labels the start of the integration interval.
            stamp = int(row["sim_ns"]) + STEP_NS
            if stamp in wanted:
                if stamp in poses:
                    raise ValueError("duplicate native dwell timestamp")
                poses[stamp] = [float(row[k]) for k in ("x","y","z","roll","pitch","yaw")]
    readings = {}
    with gzip.open(tape, "rt") as source:
        for row in map(json.loads, source):
            stamp = round(row["end_s"]*1e9)
            if stamp not in wanted:
                continue
            if (stamp in readings or row["seed"] != case["scenario_seed"] or
                    row["generation"] != case["generation"][-1] or row["leg"] != 4):
                raise ValueError("wrong or duplicate original terminal sample")
            pose = row["true_pose"]
            # The frozen native CSV records each pose component to eight decimals.
            if (len(pose) != 6 or not all(math.isfinite(v) for v in pose) or
                    max(abs(a-b) for a,b in zip(poses[stamp],pose,strict=True)) > 6e-9):
                raise ValueError(f"original physical pose does not match at {stamp}")
            rpm = row["measured_rpm"]
            if len(rpm) != 4 or not all(math.isfinite(v) for v in rpm):
                raise ValueError("missing original wheel channel")
            readings[stamp] = max(map(abs,rpm))
    if set(poses) != wanted or set(readings) != wanted:
        raise ValueError("incomplete original 500 ms dwell")
    peak = max(readings.values())
    return dict(start_ns=min(wanted),end_ns=end,frames=len(wanted),max_rpm=peak,
                rpm_qualified=peak<=.5,source=str(tape),sha256=hashlib.sha256(tape.read_bytes()).hexdigest())


def recover():
    audit = json.loads((ROOT/"evidence/sim2sim/fast/early-finish-audit.json").read_bytes())
    archive = Path(os.environ.get("WING_ARCHIVED_GAZEBO",Path.home()/"wing_mujoco_runs/sim2sim-01/fast-target"))
    extra = os.environ.get("WING_V2_ORIGINAL_TELEMETRY")
    cases = []
    for case in audit["rows"]:
        if case["p5_qualified"] is not None:
            continue
        relative = Path(case["native_source"]).with_name("controls.jsonl.gz")
        inputs = [archive/relative]
        if extra:
            inputs.append(Path(extra)/relative)
        tape = next((p for p in inputs if p.is_file()),None)
        row = {k:case[k] for k in ("method","train_seed","scenario_seed","generation","native_sha256")}
        row["expected_original"] = str(relative)
        row["native_window"] = original_window(case,archive,tape) if tape else None
        cases.append(row)
    if len(cases) != 6:
        raise ValueError("frozen historical cohort identity mismatch")
    return cases
