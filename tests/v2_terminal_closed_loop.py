"""Real P5 fixture, initialized with public scans from an independently run marker approach."""
import argparse
import csv
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np


def load_public_anchor(folder, prefix="p1"):
    from gate_b.terminal_localization import public_cloud
    frames = []
    for path in sorted(folder.glob(f"{prefix}-*.npz")):
        with np.load(path, allow_pickle=False) as scan:
            frames.append(public_cloud(scan["xyz"], scan["public_xyyaw"], *scan["pitch_roll"]))
    if (prefix == "p1" and len(frames) < 4) or any(f is None for f in frames):
        raise ValueError("a marker-anchored public point-cloud map is required")
    return frames


def initialize():
    from gate_b.plant import Plant
    original = Plant.reset
    ingest = Plant._ingest
    def record(plant, frame, now):
        ingest(plant, frame, now)
        if plant.leg != 4 or now-getattr(plant,"terminal_probe_time",-math.inf) < .099:
            return
        plant.terminal_probe_time = now
        path = Path(os.environ["WING_ENDPOINT_TRACE"])
        new = not path.exists()
        location = plant.endpoint_location
        with path.open("a") as stream:
            writer = csv.writer(stream)
            if new:
                writer.writerow(("time_s","public_distance_m","rpm","recent_fit_s","fixes","abstentions",
                                 "ready","held_since_s","goal_x","goal_y","public_x","public_y"))
            writer.writerow((now,math.dist(plant.xy[:2],plant.points[-1]),max(map(abs,frame["rpm"])),
                             location.last_fit,location.accepted,location.rejected,
                             location.ready(now,plant.xy[:2],plant.points[-1]),getattr(plant,"dwell",None),
                             *plant.points[-1],*plant.xy[:2]))
    Plant._ingest = record
    def reset(plant, seed, options):
        result = original(plant, seed, options)
        if not options.get("diagnostic_p5"):
            raise ValueError("this fixture only starts at the terminal")
        # Exercise the normal route localization veto in this isolated fixture.
        plant.local_p5_fixture = os.environ.get("WING_TEST_WHEEL_ONLY") == "1"
        result["probe_scorer_start_mm"] = 1000*math.dist(plant.row.pose[:2], plant.points[-1])
        if not plant.local_p5_fixture:
            anchor = Path(os.environ["WING_PUBLIC_MARKER_CLOUDS"])
            plant.endpoint_location.marker = load_public_anchor(anchor)
            plant.endpoint_location.views = load_public_anchor(anchor, "view")
        dx, dy = json.loads(os.environ["WING_TEST_ODOMETRY_BIAS"])
        plant.nav.x += dx
        plant.nav.y += dy
        plant.nav.history = type(plant.nav.history)(
            ((s,x+dx,y+dy,yaw) for s,x,y,yaw in plant.nav.history), maxlen=plant.nav.history.maxlen)
        plant.xy = (plant.nav.x, plant.nav.y, plant.nav.yaw)
        result["public"] = plant.public()
        return result
    Plant.reset = reset


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", choices=("mujoco","gazebo"))
    p.add_argument("--anchor", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--bias", nargs=2, type=float, default=[0.,0.])
    p.add_argument("--seed", type=int, default=207)
    p.add_argument("--slot", type=int, default=4)
    p.add_argument("--limit-s", type=float, default=135.)
    p.add_argument("--legacy-monitor", action="store_true", help="reproduce historical local runs with the original public motion guard")
    p.add_argument("--wheel-only", action="store_true", help="retain the public safety supervisor and omit the P5 cloud estimator")
    p.add_argument("--out"); p.add_argument("--domain", type=int)
    p.add_argument("--angle", type=int, choices=(-30,-40), default=-30)
    p.add_argument("--steering-trace", action="store_true")
    args = p.parse_args()
    if not args.engine:
        from gate_b.plant import serve
        initialize()
        serve(args)
        return

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(WING_ENDPOINT_TRACE=str(out/"public-dwell.csv"), WING_PUBLIC_MARKER_CLOUDS=str(args.anchor.resolve()),
                      WING_TEST_ODOMETRY_BIAS=json.dumps(args.bias), WING_TEST_WHEEL_ONLY="1" if args.wheel_only else "0",
                      WING_M3_MU="1", WING_M3_STEER_RPM="50", WING_GATE_DELAY_MS="0",
                      WING_SIM2SIM_TRACE="1")
    if args.engine == "gazebo":
        from wing_mj.fast_gazebo import make_env
        if not args.legacy_monitor:
            from gate_b.exam_stop import write_geometry
            from gate_scene.geometry import WingSurface
            from wing_mj.v2_plugin import build_manifest
            os.environ.update(WING_EXAM_CONFIG=str(write_geometry(out, WingSurface(), args.angle)),
                              WING_V2_GAZEBO_MANIFEST=str(build_manifest()),
                              WING_V2_GAZEBO_SEED=str(args.seed))
        spawn = subprocess.Popen
        def traced(cmd, *a, **kw):
            if "gate_a/run.sh" in cmd:
                kw["env"] = dict(kw["env"], WING_SIM_ENTRY="tests.v2_terminal_closed_loop")
            return spawn(cmd, *a, **kw)
        context = patch("gate_b.worker.subprocess.Popen", traced)
        factory = lambda: make_env(args.slot, args.angle, out, training=False, fixed_action=5, limit_s=args.limit_s)
    else:
        from wing_mj.env import make_env
        initialize()
        context = nullcontext()
        factory = lambda: make_env(angle=args.angle, archive=out, training=False, fixed_action=5, limit_s=args.limit_s)

    with context, factory() as env:
        env.reset(seed=args.seed, options={"layout":"centered", "diagnostic_p5":True,
                                        "braking_monitor":not args.legacy_monitor,
                                        "independent_exam":not args.legacy_monitor})
        minimum = env.packet["score"]["min_clearance_m"]
        start_true = env.packet["probe_scorer_start_mm"]
        while not env.done:
            _, _, _, _, info = env.step(5 if env.action_masks()[5] else 6)
            minimum = min(minimum, env.packet["score"]["min_clearance_m"])
        result = dict(engine=args.engine, angle=args.angle, seed=args.seed, public_initial_bias_m=args.bias,
                      wheel_only_ablation=args.wheel_only, limit_s=args.limit_s, legacy_monitor=args.legacy_monitor,
                      start_true_mm=start_true, reason=info["reason"], elapsed_s=info["elapsed_s"],
                      final_true_mm=env.packet["score"]["true_p5_mm"], min_clearance_m=minimum,
                      metrics=info["physics"])
        (out/"closed-loop.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result["reason"],result["start_true_mm"],result["final_true_mm"],
              info["physics"]["p5_location_fixes"],info["physics"]["p5_location_abstentions"],
              minimum, flush=True)


if __name__ == "__main__":
    cli()
