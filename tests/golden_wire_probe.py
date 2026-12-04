"""Reproduce wire-identical Mode-Switch & Handover FSM stimuli on two independent physical simulators."""
import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
import math
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evidence/sim2sim/gazebo-sequence-controls.jsonl.gz"
TAPE_SHA = "804df42f88b55b4ac6c55c505f16c3b786220c37f0717055bfbe19a456e958e2"
STEP_NS = 20_000_000


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def record(plant, out, independent, validation=False, meter=False):
    seed = 483101 if validation else (483099 if independent else 483021)
    plant.reset(seed, {"layout": "diagonal" if validation else "parallel"})
    if independent:
        # A pure longitudinal 0.10 m/s request from sideways wheels, at the
        # separate -40 degree development entry. No route or learned policy.
        heading = math.radians(30) if validation else 0.
        command = plant.units.encode(5, forward_mps=.10*math.cos(heading), left_mps=.10*math.sin(heading))
        axes = [command[k] for k in ("forward", "left", "turn")]
        commands = [dict(action=5, serial=1+i//60, mode=5, pivot=[0, 0],
                         axes=axes, exiting=False) for i in range(120)]
    else:
        assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == TAPE_SHA
        with gzip.open(ARCHIVE, "rt") as f:
            commands = [json.loads(next(f))["delivered"] for _ in range(483)]
    start = plant.row.t
    initial = dict(pose=plant.row.pose, rpm=plant.row.rpm, steer=plant.row.angles)
    rows = []
    plant.scorer_tape = True
    from tests.wheel_meter import source_meter
    with source_meter(plant, out) if meter else nullcontext():
        for k, cmd in enumerate(commands, 1):
            plant.option_serial = cmd["serial"]
            plant.exiting = cmd["exiting"]
            axes = dict(zip(("forward", "left", "turn"), cmd["axes"], strict=True))
            plant._dispatch(dict(mode=cmd["mode"], pivot=tuple(cmd["pivot"]), **axes), cmd["action"])
            plant.row = plant.sim.read()
            r = plant.row
            stamp = round((r.t-start) * 1e9)
            assert stamp == k * STEP_NS and not r.fault
            rows.append(dict(elapsed_ns=stamp, delivered=plant.delivery_trace,
                             phase=plant.sim.control.phase, mode=plant.sim.control.selection,
                             packet=plant.sim.bus.kind, sdk_velocity=plant.sim.forwarded_velocity,
                             target_rpm=r.drive_targets, rpm=r.rpm, target_steer=r.angle_targets,
                             steer=r.angles, stopped=r.stopped, masks=r.contact_masks, pose=r.pose))
    with gzip.open(out / "wire.json.gz", "xt") as f:
        json.dump(dict(seed=seed, start=initial, first_sim_s=start, rows=rows), f, allow_nan=False)


def run_backend(engine, out, independent, validation=False, meter=False):
    angle = -40 if independent else -30
    if engine == "mujoco":
        from wing_mj.env import make_env
        from wing_mj.env_manifest import runtime_manifest
        out.mkdir()
        with make_env(angle=angle, training=False) as env:
            record(env.driver, out, independent, validation, meter)
            dump(out / "runtime.json", runtime_manifest())
    else:
        from gate_b.native_score import NativeScore
        from gate_b.plant import ActuatorSession, Plant, Sensors, WingSurface, world
        out.mkdir()
        os.environ.update(GATE_LIVE_NATIVE="1", WING_GATE_SYNC_COHORT="1")
        args = argparse.Namespace(domain=int(os.environ.get("WING_V2_WIRE_DOMAIN", "109")), angle=angle)
        with ExitStack() as stack:
            from tests.wheel_meter import gazebo_scene
            scene = gazebo_scene(out, angle) if meter else None
            address, contact_file = stack.enter_context(world(args, out, calibration_world=scene))
            sensors = Sensors()
            stack.callback(sensors.close)
            session = stack.enter_context(ActuatorSession(address))
            plant = Plant(session, sensors, WingSurface(), angle)
            plant.archive = out
            plant.native = NativeScore(contact_file)
            stack.callback(plant.native.close)
            record(plant, out, independent, validation)


def score(out):
    runs = []
    for name in ("mujoco", "gazebo"):
        with gzip.open(out / name / "wire.json.gz", "rt") as f:
            runs.append(json.load(f))
    left, right = runs
    a0, b0 = left["start"]["pose"], right["start"]["pose"]
    distances, first_diff = [], {}
    for k, (a, b) in enumerate(zip(left["rows"], right["rows"], strict=True), 1):
        assert a["elapsed_ns"] == b["elapsed_ns"] and a["delivered"] == b["delivered"]
        p, q = a["pose"], b["pose"]
        distances.append(1000*math.hypot((p[0]-a0[0])-(q[0]-b0[0]), (p[1]-a0[1])-(q[1]-b0[1])))
        for field in ("packet", "phase", "mode", "stopped", "sdk_velocity", "target_rpm", "target_steer", "rpm"):
            x, y = a[field], b[field]
            if field in ("target_rpm", "target_steer", "rpm") or field == "sdk_velocity" and x is not None and y is not None:
                differs = any(abs(v-w) > 1.e-8 for v,w in zip(x,y,strict=True))
            else:
                differs = x != y
            if differs and field not in first_diff:
                first_diff[field] = dict(tick=k, mujoco=x, gazebo=y)
    starts = {name: next((k for k,r in enumerate(run["rows"],1)
                          if max(map(abs,r["target_rpm"])) > .5), None)
              for name,run in zip(("mujoco", "gazebo"), runs)}
    return dict(identical_input_ticks=len(distances), rms_mm=math.sqrt(math.fsum(v*v for v in distances)/len(distances)),
                endpoint_mm=distances[-1], first_disagreement=first_diff, first_traction_tick=starts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--validation", action="store_true", help="diagonal start, +30 degree requested motion")
    parser.add_argument("--wheel-meter", action="store_true", help="record per-wheel native 1 ms contact and motor measurements")
    parser.add_argument("--backend", choices=("mujoco", "gazebo"))
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.validation and not args.independent:
        parser.error("--validation requires --independent")
    if args.backend:
        run_backend(args.backend, args.out / args.backend, args.independent, args.validation, args.wheel_meter)
        return
    from wing_mj.v2_plugin import build_manifest
    args.out.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "PYTHONPATH":str(ROOT), "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1",
           "WING_M3_MU":"1", "WING_M3_STEER_RPM":"50", "WING_GATE_DELAY_MS":"0",
           "WING_SIM_ENTRY": "tests.golden_wire_probe", "WING_V2_GAZEBO_MANIFEST": str(build_manifest()),
           "WING_V2_GAZEBO_SEED":"483101" if args.validation else ("483099" if args.independent else "483021")}
    flags = ["--out", str(args.out)] + (["--independent"] if args.independent else [])
    if args.validation: flags.append("--validation")
    if args.wheel_meter: flags.append("--wheel-meter")
    subprocess.run([sys.executable, "-B", "-m", "tests.golden_wire_probe", "--backend", "mujoco", *flags],
                   cwd=ROOT, env=env, check=True)
    subprocess.run([Path.home()/".local/bin/micromamba", "run", "-p", Path.home()/".local/wing-sim",
                    "bash", "gate_a/run.sh", "--backend", "gazebo", *flags], cwd=ROOT, env=env, check=True)
    summary = score(args.out)
    if args.wheel_meter:
        from tests.wheel_meter import wheel_summary
        dump(args.out / "wheel-summary.json", wheel_summary(args.out))
    dump(args.out / "comparison.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
