"""Live golden fixtures. Private pose and contact data are read by the scorer only."""
import csv
import gzip
import json
import math
import os
import subprocess
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from contextlib import ExitStack

from wing_mj.env import make_env
from wing_mj.gazebo_trace import ScorerTape
from wing_mj.env_manifest import runtime_manifest
from wing_mj.v2_plugin import build_manifest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evidence/sim2sim"
SEED = 483021
TAPE = (5, 5, 5, 5, 0, 5, 5)
TICK_NS = 20_000_000
RMS_LIMIT_MM = 15.50
ENDPOINT_LIMIT_MM = 3.50
GOLDEN_ROOT = Path(os.environ.get("WING_GOLDEN_ROOT",
                   Path.home() / "wing_mujoco_runs/v2-fast-minimal-verified/golden"))


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def collect_gazebo(run, scenario):
    if scenario == "sequence":
        command = [sys.executable, "-B", "-m", "tests.golden_stimulus", "--sequence", run / "gazebo-sequence"]
    else:
        command = [Path.home() / ".local/bin/micromamba", "run", "-p", Path.home() / ".local/wing-sim",
                   "bash", "gate_a/run.sh", "--domain", "109", "--angle", "-30",
                   "--wheel-angle-deg", "0.5", "--out", run / "gazebo-handover-fsm"]
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "WING_M3_MU": "1",
           "WING_M3_STEER_RPM": "50", "WING_GATE_DELAY_MS": "0", "WING_SIM2SIM_TRACE": "1",
           "WING_SIM_ENTRY": "wing_mj.gazebo_handover_fsm", "PYTHONPATH": str(ROOT)}
    if scenario == "sequence":
        from .golden_clock import build_clock
        env["WING_GOLDEN_NATIVE_CLOCK"] = str(build_clock())
        env["WING_V2_GAZEBO_SEED"] = str(SEED)
        env["WING_V2_GAZEBO_LOCKSTEP"] = "1"
        env["WING_V2_PLACEMENT_SEED"] = str(SEED)
    env["WING_V2_GAZEBO_MANIFEST"] = str(build_manifest())
    log = run / f"{scenario}.log"
    with log.open("x") as out:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)
    assert result.returncode == 0, f"Gazebo {scenario} failed. See {log}"
    (receipt,) = (run / f"gazebo-{scenario}").rglob("physics-attestation.json")
    actual = read(receipt)
    manifest = Path(env["WING_V2_GAZEBO_MANIFEST"])
    binary = str(manifest.parent / "libwing_nav_chassis_sim.so")
    assert actual["validated"] and actual["candidate_plugin"] == binary
    assert actual["runtime_sha256"][binary] == read(manifest)["binary_sha256"]
    if scenario == "sequence":
        from .golden_clock.audit import audit_clock, audit_joints
        clock = Path(env["WING_GOLDEN_NATIVE_CLOCK"])
        timeline = audit_clock(receipt.parent)
        joints = audit_joints(receipt.parent, timeline["start_ns"], timeline["end_ns"])
        save(run / "sensor-clock-attestation.json",
             {**timeline, **joints, "build": read(clock / "manifest.json"),
              "mapped": [n for n in read(receipt.parent / "runtime.json")["library_maps"] if Path(n).parent == clock]})


def record_mujoco_sequence(run):
    folder = run / "mujoco-sequence"
    folder.mkdir()
    with make_env(training=False) as env, ExitStack() as handles:
        env.reset(seed=SEED, options={"layout": "parallel"})
        plant = env.driver
        start = tuple(plant.row.pose[:2])
        plant.scorer_tape = ScorerTape(handles, folder)
        for action in TAPE:
            assert env.action_masks()[action]
            _, _, done, truncated, info = env.step(action)
            assert not done and not truncated, info["reason"]
    save(folder / "summary.json", dict(seed=SEED, actions=TAPE, start_xy=start,
                                       runtime_manifest=runtime_manifest()))


def hundredth_mm(value):
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def position_errors(mu, gz, mu_start, gz_start):
    # Pair ticks on their native grids. Only the starting translation is removed.
    for tape in (mu, gz):
        assert all(t == TICK_NS * k for k, (t, _, _) in enumerate(tape, 1)), "control tick missing"
    count = min(len(mu), len(gz))
    if count == 0:
        raise AssertionError("empty common control clock")
    errors = [math.hypot((mx - mu_start[0]) - (gx - gz_start[0]),
                         (my - mu_start[1]) - (gy - gz_start[1])) * 1000
              for (_, mx, my), (_, gx, gy) in zip(mu[:count], gz[:count], strict=True)]
    rms = math.sqrt(math.fsum(x*x for x in errors) / count)
    return dict(common_ticks=count, mujoco_ticks=len(mu), gazebo_ticks=len(gz),
                rms_mm=rms, endpoint_mm=errors[-1],
                rounded_mm={"rms": str(hundredth_mm(rms)), "endpoint": str(hundredth_mm(errors[-1]))})


def archived_positions():
    with gzip.open(ARCHIVE / "common-control-trajectory.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    origin = read(ARCHIVE / "mujoco-sequence.json")["common_time"]
    mu = [(int(r["elapsed_ns"]), float(r["mu_x"]), float(r["mu_y"])) for r in rows]
    gz = [(int(r["elapsed_ns"]), float(r["gz_x"]), float(r["gz_y"])) for r in rows]
    return position_errors(mu, gz, origin["start_xy_mujoco"], origin["start_xy_gazebo"])


def live_positions(run):
    folder = run / "gazebo-sequence"
    result = read(folder / "summary.json")
    assert (result["seed"], result["route"], result["layout"], tuple(result["actions"])) == (SEED, -30, "parallel", TAPE)
    (trace,) = folder.rglob("controls.jsonl.gz")
    assert read(trace.parent / "physics-attestation.json")["validated"]
    with gzip.open(trace, "rt") as f:
        ticks = list(map(json.loads, f))
    assert {r["serial"] for r in ticks} == set(range(1, len(TAPE)+1))
    assert all(r["request"] == TAPE[r["serial"]-1] and r["seed"] == SEED for r in ticks)
    gz_start = read(trace.parent / "reset-placement.jsonl")["actual"]
    t0 = round(ticks[0]["start_s"] * 1e9)
    gz = [(round(r["end_s"] * 1e9)-t0, *r["true_pose"][:2]) for r in ticks]
    mj = run / "mujoco-sequence"
    with gzip.open(mj / "controls.jsonl.gz", "rt") as stream:
        source = list(map(json.loads, stream))
    t0_mu = round(source[0]["start_s"] * 1e9)
    mu = [(round(r["end_s"] * 1e9)-t0_mu, *r["true_pose"][:2]) for r in source]
    common = min(len(mu), len(gz))
    first = lambda differences: next((i for i, differs in enumerate(differences, 1) if differs), None)
    macro_ids = [a["request"] == b["request"] and a["serial"] == b["serial"]
                 for a, b in zip(source, ticks)]
    wire = [a["delivered"] == b["delivered"] for a, b in zip(source, ticks)]
    save(run / "stimulus-comparison.json", dict(seed=SEED, macro_actions=TAPE, common_ticks=common,
         public_p1_controller="2909484", input_layer="seven identical macro actions; closed-loop Mode-Switch & Handover FSM axes",
         equal_macro_request_ticks=sum(macro_ids), equal_mode_arbiter_payload_ticks=sum(wire),
         first_unequal_macro_tick=first(not v for v in macro_ids), first_unequal_mode_arbiter_tick=first(not v for v in wire)))
    geometry = position_errors(mu, gz, read(mj / "summary.json")["start_xy"], gz_start)
    return {**geometry, "macro_inputs_equal": all(macro_ids)}


def check_limits(result):
    assert result["common_ticks"] == 483, result
    assert result.get("macro_inputs_equal", True), result
    assert 0 <= result["rms_mm"] <= RMS_LIMIT_MM, result
    assert 0 <= result["endpoint_mm"] <= ENDPOINT_LIMIT_MM, result


def record_mujoco_handover_fsm(run):
    from gate_h16.selftest import Run

    folder = run / "mujoco-handover-fsm"
    folder.mkdir()
    with make_env(training=False) as env:
        trial = Run(env.driver.sim, folder)
        try:
            trial.read()
            result = trial.measure(rate=0., angle_deg=.5)
        finally:
            trial.trace.close()
    save(folder / "summary.json", {**result, "runtime_manifest": runtime_manifest()})


def handover_fsm_intervals(folder):
    summary = read(folder / "summary.json")
    assert summary["completed"] and summary["validated"] and summary["initial_deg"] == 0.5
    with (folder / "samples.jsonl").open() as f:
        rows = list(map(json.loads, f))
    observed = {}
    for stage, expected_phase in (("fast", "drive"), ("switch_while_moving", "drive"), ("exit_center", "idle")):
        indices = [i for i, r in enumerate(rows) if r["stage"] == stage]
        assert indices and indices[0] > 0 and indices == list(range(indices[0], indices[-1]+1))
        assert rows[indices[-1]]["phase"] == expected_phase
        stamps = [round(r["t"] * 1e9) for r in rows[indices[0]-1:indices[-1]+1]]
        assert all(b-a == TICK_NS for a,b in zip(stamps, stamps[1:]))
        observed[stage] = stamps[-1] - stamps[0]
    last = rows[-1]
    assert last["stopped"] and not last["owner"] and not last["fault"]
    from gate_h16.receipt import intervals_ns
    return intervals_ns(observed)
