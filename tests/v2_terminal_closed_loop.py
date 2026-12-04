"""Isolated P5 direct-route fixture with measured wheel feedback and an independent examiner."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import subprocess
from unittest.mock import patch



def initialize():
    from gate_b.plant import Plant
    original = Plant.reset

    def reset(plant, seed, options):
        result = original(plant, seed, options)
        if not options.get("diagnostic_p5"):
            raise ValueError("this fixture only starts at the terminal")
        # The fixture supplies P1. Exercise the ordinary route's P5 gate.
        plant.local_p5_fixture = False
        result["probe_scorer_start_mm"] = 1000*math.dist(plant.row.pose[:2], plant.points[-1])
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
    p.add_argument("--anchor", type=Path, help="historical argument, unnecessary for direct release")
    p.add_argument("--output", type=Path)
    p.add_argument("--bias", nargs=2, type=float, default=[0.,0.])
    p.add_argument("--seed", type=int, default=207)
    p.add_argument("--slot", type=int, default=4)
    p.add_argument("--limit-s", type=float, default=135.)
    p.add_argument("--legacy-monitor", action="store_true", help="use the default archived public motion guard")
    p.add_argument("--wheel-only", action="store_true", help="historical alias for the direct wheel-feedback fixture")
    p.add_argument("--delay-ms", type=int, choices=(0, 80), default=0)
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
    os.environ.update(WING_TEST_ODOMETRY_BIAS=json.dumps(args.bias), WING_M3_MU="1",
                      WING_M3_STEER_RPM="50", WING_GATE_DELAY_MS=str(args.delay_ms), WING_SIM2SIM_TRACE="1")
    if args.engine == "gazebo":
        from wing_mj.fast_gazebo import make_env
        from gate_b.exam_stop import write_geometry
        from gate_scene.geometry import WingSurface
        from wing_mj.v2_plugin import build_manifest
        os.environ.update(WING_EXAM_CONFIG=str(write_geometry(out, WingSurface(), args.angle)),
                          WING_V2_GAZEBO_MANIFEST=str(build_manifest()), WING_V2_GAZEBO_SEED=str(args.seed))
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
        factory = lambda: make_env(angle=args.angle, archive=out, training=False, fixed_action=5, limit_s=args.limit_s, delay_ms=args.delay_ms)

    with context, factory() as env:
        env.reset(seed=args.seed, options={"layout":"centered", "diagnostic_p5":True,
                                        "braking_monitor":False, "independent_exam":True})
        tape = None
        if args.engine == "mujoco":
            from tests.test_four_conditions import NativeTape
            tape = NativeTape(env.packet["public"]["t"], env.driver.row.pose, args.seed, env.packet["generation"])
            env.driver.scorer_tape = tape
        minimum = env.packet["score"]["min_clearance_m"]
        start_true = env.packet["probe_scorer_start_mm"]
        while not env.done:
            _, _, _, _, info = env.step(5 if env.action_masks()[5] else 6)
            minimum = min(minimum, env.packet["score"]["min_clearance_m"])
        result = dict(engine=args.engine, angle=args.angle, seed=args.seed, public_initial_bias_m=args.bias,
                      limit_s=args.limit_s, delay_ms=args.delay_ms,
                      start_true_mm=start_true, reason=info["reason"], elapsed_s=info["elapsed_s"],
                      final_true_mm=env.packet["score"]["true_p5_mm"], min_clearance_m=minimum,
                      metrics=info["physics"])
        if tape is not None:
            tape.save(out/"native.npz")
        (out/"closed-loop.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result["reason"], result["start_true_mm"], result["final_true_mm"], minimum, flush=True)


if __name__ == "__main__":
    cli()
