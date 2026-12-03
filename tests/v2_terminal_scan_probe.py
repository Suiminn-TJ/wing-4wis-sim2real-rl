"""Check whether marker-anchored, public Gazebo point clouds constrain tagless P5."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np


def instrument():
    from gate_b.onboard_pose import captured_pose
    from gate_b.plant import Plant
    from wing_mj.p1 import tag_fresh

    ingest = Plant._ingest
    def observe(plant, frame, now):
        ingest(plant, frame, now)
        stamp, cloud = frame["scan"]
        if (cloud is None or cloud[1] is None or stamp is None or now-stamp > .25
                or getattr(plant, "terminal_cloud_stamp", None) == stamp):
            return
        plant.terminal_cloud_stamp = stamp
        if plant.leg not in (0, 1, 4):
            return
        nav = captured_pose(plant.nav.history, stamp)
        _, imu = frame["cloud_att"]
        if nav is None or imu is None:
            return
        output = Path(os.environ["WING_P5_CLOUD_PROBE"])
        if plant.leg in (0,1) and tag_fresh(now, plant.nav.last_tag):
            views = getattr(plant, "public_viewpoints", [])
            if len(views)<32 and all(math.dist(old[:2], nav[:2]) >= .060 for old in views):
                np.savez_compressed(output/f"view-{len(views):02d}.npz", xyz=cloud[1], stamp=stamp,
                                    public_xyyaw=nav, pitch_roll=imu[1:], leg=plant.leg)
                plant.public_viewpoints = [*views, nav]
        if plant.leg == 1 or math.dist(nav[:2], plant.points[plant.leg]) > .035:
            return
        label = "p1" if plant.leg == 0 else "p5"
        output = Path(os.environ["WING_P5_CLOUD_PROBE"])
        count = getattr(plant, "terminal_cloud_count", 0)
        if count >= 8:
            return
        plant.terminal_cloud_count = count+1
        np.savez_compressed(output / f"{label}-{count}.npz", xyz=cloud[1], stamp=stamp,
                            public_xyyaw=nav, pitch_roll=imu[1:], leg=plant.leg)
        # Acquisition-time truth stays in the separate native contacts.csv written by the scorer.
    Plant._ingest = observe


def drive_fixture(env, label, multiview):
    transferred = None
    while not env.done:
        state = env.packet["public"]
        if label == "p1" and state["phase"] != 0:
            if not multiview:
                break
            transferred = state["t"] if transferred is None else transferred
            if state["t"]-transferred >= 5.:
                break
        env.step(5 if env.action_masks()[5] else 6)


def capture_source(output, angle, seed, layout, multiview):
    import csv
    from wing_mj.env import make_env

    output.mkdir(parents=True, exist_ok=False)
    os.environ["WING_P5_CLOUD_PROBE"] = str(output)
    instrument()
    for label, options in [("p1", {}), ("p5", {"diagnostic_p5": True})]:
        with make_env(angle=angle, training=False, fixed_action=5, limit_s=25.) as env:
            plant = env.driver
            obs = plant._observe
            with (output / f"{label}-native.csv").open("x") as file:
                writer = csv.writer(file)
                writer.writerow(("sim_ns", "x", "y"))
                def scored():
                    obs()
                    writer.writerow((round(plant.row.t*1e9), *plant.row.pose[:2]))
                plant._observe = scored
                env.reset(seed=seed, options=dict(options, layout=layout, braking_monitor=True, independent_exam=True))
                drive_fixture(env, label, multiview)
        print(label, len(list(output.glob(f"{label}-*.npz"))), flush=True)


def capture(output, slot, angle, seed, layout, multiview):
    from wing_mj.fast_gazebo import make_env
    output.mkdir(parents=True, exist_ok=False)
    os.environ.update(WING_P5_CLOUD_PROBE=str(output), WING_GATE_DELAY_MS="0",
                      WING_M3_MU="1", WING_M3_STEER_RPM="50")
    spawn = subprocess.Popen
    def enable_tape(cmd, *args, **kwargs):
        if "gate_a/run.sh" in cmd:
            kwargs["env"] = dict(kwargs["env"], WING_SIM_ENTRY="tests.v2_terminal_scan_probe")
        return spawn(cmd, *args, **kwargs)
    from gate_b.exam_stop import write_geometry
    from gate_scene.geometry import WingSurface
    from wing_mj.v2_plugin import build_manifest
    os.environ.update(WING_V2_GAZEBO_MANIFEST=str(build_manifest()), WING_V2_GAZEBO_SEED=str(seed))
    for label, options in [("p1", {}), ("p5", {"diagnostic_p5": True})]:
        area = output/label
        area.mkdir()
        os.environ["WING_EXAM_CONFIG"] = str(write_geometry(area, WingSurface(), angle))
        with patch("gate_b.worker.subprocess.Popen", enable_tape):
            with make_env(slot, angle, output / label, training=False, fixed_action=5, limit_s=25.) as env:
                env.reset(seed=seed, options=dict(options, layout=layout, braking_monitor=True, independent_exam=True))
                drive_fixture(env, label, multiview)
        print(label, len(list(output.glob(f"{label}-*.npz"))), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path)
    p.add_argument("--multiview", action="store_true", help="record marker-fresh views during and after P1 approach")
    p.add_argument("--slot", type=int, default=4)
    p.add_argument("--engine", choices=("gazebo", "mujoco"), default="gazebo")
    p.add_argument("--out"); p.add_argument("--domain", type=int)
    p.add_argument("--angle", type=int, choices=(-30,-40), default=-30)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--layout", choices=("parallel","diagonal"), default="parallel")
    p.add_argument("--steering-trace", action="store_true")
    args = p.parse_args()
    if args.capture is not None:
        if args.engine == "mujoco":
            capture_source(args.capture.resolve(), args.angle, args.seed, args.layout, args.multiview)
        else:
            capture(args.capture.resolve(), args.slot, args.angle, args.seed, args.layout, args.multiview)
    else:
        from gate_b.plant import serve
        instrument()
        serve(args)


if __name__ == "__main__":
    main()
