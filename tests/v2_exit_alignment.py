"""Frozen Mode-Switch & Handover FSM release requires a centered, stationary physical chassis."""
import csv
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
        for dx in (-.004, .004, .12):
            x[34:38] = [dx/8,0,dx/8,0]
            captured = abs(dx) <= .008
            for angle in (0., math.radians(30.)):
                x[:4] = angle/ANGLE_LIMIT
                public = dict(phase=1,p1=(0.,0.,0.,True,0.),mode=5,pivot=(0,0),
                              angles=x[:4].astype(float)*ANGLE_LIMIT,heading_rad=0.,
                              lookahead=(dx,0.,dx,0.))
                for action in range(7):
                    pivot = (1,-1) if action in (3,4) else (0,0)
                    command = primitives(action,public,pivot,units)
                    mode = 5 if captured or action == 6 else MODE[action]
                    center = (0,0) if captured or action == 6 else pivot
                    assert command["mode"] == mode and tuple(command["pivot"]) == center
                    wire = units.reference(command)
                    np.testing.assert_allclose(wire[:3], reference(x,action,pivot)[:3], atol=1e-8)
                    if captured:
                        np.testing.assert_array_equal(wire[:3], [0.,0.,0.])
                    elif action in (0,1,5):
                        assert wire[0] > 0
                    planner = one_option(x,action,pivot)
                    assert planner.mode == mode and tuple(planner.pivot) == center
                    assert planner.terminal_exit == captured


def _direct_handoff(area, delay_ms, qualified):
    from gate_scene.geometry import route
    from .v2_route_dwell import _measure

    result = json.loads((area/"closed-loop.json").read_text())
    metrics = result["metrics"]
    assert metrics["route_guard"] == "archive_public" and metrics["independent_exam"]
    assert metrics["p5_release_rule"] == "public_capture_and_wheels" and not metrics["p5_localization_active"]
    assert not metrics["local_p5_fixture"]
    assert metrics["handover_fsm_centered"] and metrics["handover_fsm_phase"] == "idle" and not metrics["owner_present"]
    assert result["min_clearance_m"] >= .05
    assert metrics["post_contact_control_ticks"] == metrics["body_contact_control_ticks"] == 0
    assert result["reason"] == ("success" if qualified else "early_finish")
    assert (result["final_true_mm"] <= 50.) == qualified

    link = json.loads((area/"dr-transport.jsonl").read_text())
    exit_command = link["delivered_commands"]["exit"]
    at = exit_command["source_ns"]
    assert exit_command["arrival_ns"] == at + delay_ms*1_000_000
    assert exit_command["axes"] == [0., 0., 0.]
    with (area/"gate-conditions.csv").open(newline="") as f:
        trace = list(csv.DictReader(f))
    clock = lambda row, name: round(float(row[name])*1_000_000_000)
    window = [r for r in trace if at-500_000_000 <= clock(r,"sim_s") <= at]
    controls = np.arange(at-500_000_000,at+1,20_000_000)
    sources = controls-delay_ms*1_000_000
    np.testing.assert_array_equal([clock(r,"sim_s") for r in window],controls)
    np.testing.assert_array_equal([clock(r,"board_s") for r in window],sources)
    assert all(r["feedback_fresh"] == r["held"] == r["captured"] == "True" for r in window)
    assert all(r["feedback_consecutive"] == "True" for r in window[1:])
    assert all(r["exiting_before"] == "False" for r in window)
    assert trace[-1]["phase"] == "idle" and trace[-1]["centered"] == "True" and trace[-1]["owner"] == "False"
    public_rpm = np.array([[float(r[f"rpm_{wheel}"]) for wheel in ("fl","fr","rl","rr")] for r in window])
    assert public_rpm.shape == (26,4) and np.max(np.abs(public_rpm)) <= .5

    with np.load(area/"native.npz",allow_pickle=False) as tape:
        stamps=tape["stamps"]
        def received(times):
            ix=np.searchsorted(stamps,times)
            np.testing.assert_array_equal(stamps[ix],times)
            return ix
        np.testing.assert_array_equal(public_rpm,tape["rpm"][received(sources)])
        ix=received(controls)
        assert np.max(np.abs(tape["rpm"][ix])) <= .5
        blocks=tape["poses"][ix]
        poses=np.concatenate((blocks[0,-1:],blocks[1:].reshape(-1,6)))
        assert poses.shape == (501,6)
        scored = _measure(poses,route(-30)[-1],math.radians(-30),False)
        assert bool(scored["ok"]) == qualified
        assert np.all(tape["masks"][ix[1:]] == 15) and tape["masks"][ix[0],-1] == 15
        masks = tape["masks"]
        assert metrics["native_scored_steps"] == masks.size
        assert metrics["native_four_wheel_steps"] == np.count_nonzero(masks == 15)
        assert not tape["hits"].any()
        return bool(np.all(masks == 15))


def test_seed412_uses_public_run_in_before_frozen_exit(tmp_path):
    """Retain the original seed and biased-odometry counterexample under direct handoff."""
    from gate_b.onboard_pose import endpoint_feedback
    root = Path(__file__).resolve().parents[1]
    for name,delay,bias,qualified in (("centered",0,("0","0"),True),
                                    ("delayed",80,(".025","-.008"),True),
                                    ("biased",0,(".060","-.030"),False)):
        trial=tmp_path/name
        subprocess.run([sys.executable,"-B","-m","tests.v2_terminal_closed_loop","--engine","mujoco",
                        "--angle","-30","--seed","412","--delay-ms",str(delay),"--output",str(trial),
                        "--bias",*bias],cwd=root,check=True)
        all_supported = _direct_handoff(trial,delay,qualified)
        if name == "centered":
            assert all_supported

    ns, fresh, contiguous, stopped = endpoint_feedback(.52,.60,80,500_000_000,[.5,-.5,0.,0.])
    assert (ns,fresh,contiguous,stopped) == (520_000_000,True,True,True)
    for previous in (480_000_000,520_000_000):
        assert not endpoint_feedback(.52,.60,80,previous,[0.]*4)[2]
    assert not endpoint_feedback(.50,.60,80,480_000_000,[0.]*4)[1]
    for invalid in ([0.]*3, [0.,0.,0.,.500001], [0.,0.,float("nan"),0.]):
        assert not endpoint_feedback(.52,.60,80,500_000_000,invalid)[3]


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
