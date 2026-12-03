"""Frozen H16 release requires a centered, stationary physical chassis."""
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def test_actor_request_and_candidate_planner_agree_at_p5():
    from wing_mj.env import make_env
    from gate_b.actions import MODE
    from gate_b.observations import ANGLE_LIMIT
    from gate_b.plant import primitives
    from gate_b.planning.checks import example
    from gate_b.planning.model import one_option, reference

    with make_env(training=False, fixed_action=5) as env:
        units = env.driver.units
        x = example()
        x[27] = 1.
        x[12:17] = [0,0,0,0,1]
        x[17:19] = [0,0]
        x[38:40] = [0,1]
        x[43:51] = 1.
        for dx in (-.004, .004):
            x[34:38] = [dx/8,0,dx/8,0]
            for angle in (0., np.radians(30.)):
                x[:4] = angle/ANGLE_LIMIT
                public = dict(phase=1,p1=(0.,0.,0.,True,0.),mode=5,pivot=(0,0),
                              angles=x[:4].astype(float)*ANGLE_LIMIT,heading_rad=0.,
                              lookahead=(dx,0.,dx,0.))
                for action in range(7):
                    permitted = action in (0,1,5) and angle != 0.
                    pivot = (1,-1) if action in (3,4) else (0,0)
                    command = primitives(action, public, pivot, units)
                    expected_mode = MODE[action] if permitted else 5
                    assert command["mode"] == expected_mode
                    assert tuple(command["pivot"]) == (pivot if permitted else (0,0))
                    wire = units.reference(command)
                    if permitted:
                        np.testing.assert_allclose(wire[:3], [np.copysign(.009,dx),0.,0.], atol=1e-8)
                    else:
                        np.testing.assert_allclose(wire[:3], 0., atol=1e-8)
                    np.testing.assert_allclose(wire[:3], reference(x,action,pivot)[:3], atol=1e-8)
                    planner = one_option(x,action,pivot)
                    assert planner.mode == expected_mode
                    assert tuple(planner.pivot) == tuple(command["pivot"])
                    assert planner.terminal_exit == (angle == 0.)
                    # Legacy local diagnostic must keep the original velocity and mode.
                    old = primitives(action,public,pivot,units,align_exit=False)
                    assert old["mode"] == 5 and tuple(old["pivot"]) == (0,0)
                    assert not any(old[k] for k in ("forward","left","turn"))


def test_seed412_uses_public_run_in_before_frozen_exit(tmp_path):
    root = Path(__file__).resolve().parents[1]
    scans, trial = tmp_path/"public", tmp_path/"trial"
    subprocess.run([sys.executable,"-B","-m","tests.v2_terminal_scan_probe","--engine","mujoco",
                    "--angle","-30","--seed","412","--layout","diagonal","--multiview",
                    "--capture",str(scans)],cwd=root,check=True)
    subprocess.run([sys.executable,"-B","-m","tests.v2_terminal_closed_loop","--engine","mujoco",
                    "--angle","-30","--seed","412","--anchor",str(scans),"--output",str(trial),
                    "--bias",".060","-.030"],cwd=root,check=True)
    j = json.loads((trial/"closed-loop.json").read_text())
    assert j["reason"] == "success" and j["final_true_mm"] <= 50.
    p = j["metrics"]
    assert p["braking_monitor"] and not p["local_p5_fixture"] and p["p5_location_fixes"] >= 1
    assert p["h16_centered"] and p["h16_phase"] == "idle" and not p["owner_present"]
    assert j["min_clearance_m"] >= .05 and p["native_four_wheel_steps"] == p["native_scored_steps"]
    assert p["post_contact_control_ticks"] == 0 and p["body_contact_control_ticks"] == 0


@pytest.mark.parametrize("sign", (-1., 1.))
def test_dock_line_acquisition_and_release(sign):
    from gate_b.onboard_pose import primitive_velocity, terminal_run_in

    dx = sign * .060
    assert terminal_run_in(dx, .003, math.radians(.99))
    assert not terminal_run_in(dx, .003, math.radians(1.08))
    for lateral in (-.003, .003):
        for yaw in (-1.08, 1.08):
            err = math.radians(yaw)
            assert terminal_run_in(dx, lateral, err, following=True)
            vx, vy, wz = primitive_velocity(5, 1, dx, lateral, err, True, True, following_line=True)
            assert vx * sign > 0 and vy == wz == 0
    for lateral, err in ((.009, math.radians(1.08)), (.003, math.radians(3.01))):
        assert not terminal_run_in(dx, lateral, err, following=True)
        vx, vy, wz = primitive_velocity(5, 1, dx, lateral, err, True, True, following_line=True)
        assert vy * lateral > 0 and wz * err > 0
    assert not terminal_run_in(sign * .221, 0, 0, following=True)
