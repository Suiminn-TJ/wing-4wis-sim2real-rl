"""Executable scope of the V2 invariants; full-engine gates run in the golden suite."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import example, given, settings, strategies as st

from gate_b.native import allocate
from gate_b.native_score import NativeScore as GazeboScore
from gate_b.transport_delay import DelayLink
from .v2_braking import (
    test_private_exam_missing_frame_and_latched_world, test_mujoco_exam_ends_inside_a_control_tick,
    test_measured_braking_is_checked_even_for_neutral_and_exit,
    test_entry_prior_checks_actual_momentum_before_issuing_a_capped_request,
    test_one_blind_cell_has_two_clearance_outcomes,
)
from .v2_exit_alignment import (
    test_actor_request_and_candidate_planner_agree_at_p5, test_seed412_uses_public_run_in_before_frozen_exit,
)
from .v2_terminal import (
    test_early_finish_audit_composition, test_fixed_no_mask_and_terminal_reset,
    test_mask_totality_and_terminal_exclusion,
    test_p1_public_hold_does_not_stop_in_outer_capture_band,
    test_p5_public_capture_is_not_a_truth_certificate, test_multiple_matching_cloud_regions_block_release,
)
from .v2_m1 import (
    test_candidate_planner_matches_outer_p1_capture_boundary, test_frozen_calibrated_b4_still_serves_as_expert,
    test_frozen_m1_actor_isolated, test_no_translation_inside_compulsory_halt, test_original_m1_still_replays_same_decision,
)
from .v2_proofs import verify, weight_certificates
from .v2_wheel_force import (
    test_independent_diagonal_ray_penalties_cannot_encode_normal_compliance,
    test_no_isotropic_disk_matches_two_independent_limits, test_square_is_rotated_pyramid,
)

ROOT = Path(__file__).resolve().parents[1]
LOCK = json.loads((ROOT / "tests/v2_archive_lock.json").read_text())
ANGLE = math.radians(100)
WHEELS = ((.185, .130), (.185, -.130), (-.185, .130), (-.185, -.130))
real = lambda lo, hi: st.floats(min_value=lo, max_value=hi, allow_subnormal=False)


def test_frozen_inputs():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    assert git("merge-base", LOCK["base"], LOCK["gazebo"]) == LOCK["gazebo"]
    for folder, oid in LOCK["trees"].items():
        assert git("rev-parse", LOCK["base"] + ":" + folder) == oid
        assert not git("diff", "--name-only", LOCK["base"], "--", folder)
    original_h16 = LOCK["frozen_workspace_h16"]
    assert original_h16["sha256"] in (ROOT / original_h16["source"]).read_text()
    assert hashlib.sha256((ROOT / original_h16["path"]).read_bytes()).hexdigest() == original_h16["sha256"]
    release = Path(os.environ.get("WING_RELEASE_SDK", LOCK["sdk_release_directory"]))
    assert {p.relative_to(release).as_posix() for p in release.rglob("*") if p.is_file()} == set(LOCK["released_sdk_sha256"])
    for path, expected in LOCK["released_sdk_sha256"].items():
        assert hashlib.sha256((release / path).read_bytes()).hexdigest() == expected, path


def test_symbolic_certificates():
    assert verify()


def test_signed_m1_output_enclosures():
    assert weight_certificates(ROOT) == {386761: {"value": 142, "residual": 286},
                                         591832: {"value": 151, "residual": 268}}


@pytest.mark.parametrize("fixture", ["tests/test_interlock_native.cpp",
                                     "src/wing_nav_chassis_sim/test/release_interlock.cpp"])
def test_native_stop_lock(fixture, tmp_path):
    import shutil
    compiler = os.environ.get("CXX") or shutil.which("c++") or str(
        Path.home() / ".local/wing-sim/bin/x86_64-conda-linux-gnu-c++")
    binary = tmp_path / "interlock"
    subprocess.run([compiler, "-std=c++17", "-O2", "-Ivendor/chassis_sdk/include",
                    "-Isrc/wing_nav_chassis_sim/src", fixture, "vendor/chassis_sdk/src/kinematics.cpp",
                    "vendor/chassis_sdk/src/stream.cpp", "-o", str(binary)], cwd=ROOT, check=True)
    subprocess.run([binary], check=True)


@settings(max_examples=160, deadline=None)
@given(real(-.22, .22), real(-.22, .22), real(-.3, .3), real(-.185, .185),
       real(-.13, .13), st.tuples(*[real(-ANGLE, ANGLE) for _ in WHEELS]))
@example(0., 0., 0., 0., 0., (ANGLE, -ANGLE, ANGLE, -ANGLE))
@example(0., 0., .3, .185, .13, (ANGLE, -ANGLE, ANGLE, -ANGLE))
def test_four_wheel_allocator(vx, vy, yaw, px, py, actual):
    angles, rpms = allocate((vx, vy, yaw, px, py), actual)
    for i, (wx, wy) in enumerate(WHEELS):
        ux, uy = vx-yaw*(wy-py), vy+yaw*(wx-px)
        assert -ANGLE <= angles[i] <= ANGLE
        if ux == uy == 0:
            assert angles[i] == actual[i] and rpms[i] == 0
        speed = rpms[i] * math.tau / 60. * .0535
        assert (speed*math.cos(angles[i]), speed*math.sin(angles[i])) == pytest.approx((ux, uy), abs=2e-15)


def test_raw_branch_cut_is_not_an_actuated_reference():
    # An infinitesimal heading change straddles the forward/reverse tie.
    angles = []
    for longitudinal in (1.e-8, -1.e-8):
        candidate, _ = allocate((longitudinal, .12, 0., 0., 0.), (0.,)*4)
        angles.append(candidate[0])
    assert abs(angles[0]-angles[1]) > math.radians(179.99)


@given(st.sampled_from([0,20,40,60,80]), st.lists(st.integers(0,99), min_size=2, max_size=35))
@example(80, [1, 1, 2, 2, 5, 0])
def test_transport_causality(delay, packets):
    # Both live plants import DelayLink. This independent integer-tick oracle
    # covers simultaneous sends/deliveries, a paused receive and epoch retirement.
    lines = [DelayLink(delay), DelayLink(delay)]
    for line in lines:
        line.reset("original")
    for tick in range(len(packets)+delay//20):
        for side, line in enumerate(lines):
            if tick < len(packets):
                line.send("original", tick/50., (side, packets[tick]))
            got = line.receive("original", tick/50.)
            index = tick - delay//20
            want = [(side, packets[index])] if 0 <= index < len(packets) else []
            assert [v.value for v in got] == want
            assert all(v.arrival_ns - v.source_ns == delay*1000000 for v in got)
            assert line.receive("original", tick/50.) == []
    for line in lines:
        line.reset("next")
        with pytest.raises(ValueError):
            line.receive("original", 100.)
        assert line.receive("next", 0.) == []


@settings(max_examples=64, deadline=None)
@given(real(-.35,.35), real(-.35,.35), real(-math.pi, math.pi), real(-2.,2.), real(-2.,2.))
def test_sensor_world_body_frames(roll, pitch, yaw, x, y):
    from scipy.spatial.transform import Rotation
    from wing_mj.sensors import rotation
    mat = rotation(roll, pitch, yaw)
    gazebo_quaternion = Rotation.from_euler("xyz", [roll, pitch, yaw])
    point = [x, y, .0535]
    np.testing.assert_allclose(mat @ point, gazebo_quaternion.apply(point), rtol=0, atol=4e-15)
    np.testing.assert_allclose(mat.T @ gazebo_quaternion.apply(point), point, rtol=0, atol=4e-15)


@settings(max_examples=28, deadline=None)
@given(st.lists(st.integers(0, 15), min_size=20, max_size=20),
       st.floats(-math.pi, math.pi, allow_subnormal=False))
def test_native_step_score_is_equivalent(masks, heading):
    from tempfile import TemporaryDirectory
    from wing_mj.env import NativeScore as MuJoCoScore
    class Tape:
        def __init__(self):
            self.rows = []
        def sample(self, row, step, stamp, native):
            self.rows.append((step, stamp, native, *(float(row[k]) for k in ("x","y","roll","pitch","yaw"))))

    with TemporaryDirectory() as folder:
        path = Path(folder) / "contacts.csv"
        path.write_text("step,sim_ns,x,y,roll,pitch,yaw,body_obstacle,obstacle_mask,mask\n")
        gz = GazeboScore(path)
        gz.begin(0.)
        poses = [(i/10000., 0., 4., .01, -.02, heading) for i in range(1,21)]
        with path.open("a") as file:
            for i, (mask, pose) in enumerate(zip(masks, poses), 1):
                x,y,_,r,p,h = pose
                file.write(f"{i},{i*1000000},{x},{y},{r},{p},{h},0,0,{mask}\n")
        frame = SimpleNamespace(poses=poses, contact_masks=masks, post_contact=False, body_contact=False)
        mj = MuJoCoScore(SimpleNamespace(socket=SimpleNamespace(frame=frame)))
        mj.begin(0.)
        a, b = Tape(), Tape()
        try:
            assert gz.read(.02, a) == mj.read(.02, b)
            assert gz.steps == mj.steps == 20 and gz.full == mj.full == masks.count(15)
            assert a.rows == b.rows and a.rows[-1][1] == 20000000
        finally:
            gz.close()


@given(st.sampled_from(((1.,50), (.3,50), (.55,50), (1.,35), (1.,25), (.3,25))),
       st.sampled_from((-1,0,1)))
@settings(deadline=None, max_examples=18)
def test_gazebo_mujoco_dose_units_and_full_steer(pair, side):
    import xml.etree.ElementTree as ET
    from gate_m3.physical import settings as dose, transform_model
    from wing_mj.physics import ChassisPhysics

    mu, rpm = pair
    urdf = ROOT / ("evidence/tournament/upstream-5d324254/business-three-final/"
                   "engine-2-8d68dfb2e684414eb39ab9a17447a3f3/spawn.urdf")
    assert dose({"WING_M3_MU": str(mu), "WING_M3_STEER_RPM": str(rpm)}) == pair
    model = ET.fromstring(transform_model(urdf.read_text(), pair))
    mj = ChassisPhysics(flat=True, mu=mu, steer_rpm=rpm)
    assert mj.model.opt.timestep == .001
    for wheel in ("fl","fr","rl","rr"):
        link = model.find(f"gazebo[@reference='{wheel}_wheel_link']")
        assert float(link.findtext("mu1")) == float(link.findtext("mu2")) == mu
    assert np.all(mj.model.geom_friction[:,0] == mu)
    gz_rpm = float(model.findtext("gazebo/plugin[@name='wing_nav_chassis']/physical_steering_rpm"))
    assert gz_rpm == mj.steer_rpm == rpm
    mj.reset(0., 0., 0.)
    sample = mj.step([side*ANGLE]*4, [0.]*4)
    assert sample.t == pytest.approx(.020)
    assert len(sample.poses) == len(sample.contact_masks) == 20
    # Physical feedback can overshoot its speed setpoint; compare the four
    # archived loaded actuators and their units independently of this step.
    gz = json.loads((ROOT/"evidence/milestone3-final/calibration-order.json").read_bytes())
    run = gz["runs"][f"mu{mu:g}-rpm{rpm:g}"]
    assert run["checks_passed"]
    for wheel in run["steering"].values():
        assert wheel["p95_rad_s"]*60/math.tau == pytest.approx(wheel["p95_rpm"])


def test_target_m1_switch_boundary_search():
    from .v2_m1_audit import inspect
    audit = inspect()
    assert audit["trials"] == 32 and audit["within_half_metre"] > 0
    assert audit["longest_alternation"]["length"] >= 2


def test_mujoco_fault_mask_blocks_unhealthy_release():
    from dataclasses import replace
    from wing_mj.env import make_env

    with make_env(training=False) as env:
        env.reset(seed=483021, options={"layout":"parallel"})
        wire = env.driver.sim.socket
        frame = wire.frame
        wire.braking = "S"
        wire.drive_ref = (0.,)*4
        # Two feedback frames differ in just one field from a healthy,
        # stationary vehicle. The bits follow the native Gazebo wheel order.
        for value, field, wheel, bit in [(math.radians(101), "angles", 1, 1),
                                         (float("nan"), "rpm", 2, 6)]:
            readings = [0.]*4
            readings[wheel] = value
            wire.frame = replace(frame, angles=(0.,)*4, rpm=(0.,)*4)
            wire.frame = replace(wire.frame, **{field: tuple(readings)})
            wire.stationary_since = wire.now - .200
            words = wire.recv(8192).split()
            assert int(words[35]) == 1 << bit
            assert int(words[4]) == 0


def test_stop_ticket_needs_contiguous_native_receipts():
    from wing_mj.env import make_env

    with make_env(training=False, mu=.30, steer_rpm=25, delay_ms=80) as env:
        env.reset(seed=483021, options={"layout": "parallel"})
        wire = env.driver.sim.socket
        stop = max(wire.generation << 32, wire.stop_ticket, wire.op, wire.owner) + 1
        wire.sendall(f"{wire.generation} {wire.seq} 0 {stop} S".encode())
        first = wire.recv(8192).split()
        assert wire.braking == "S" and first[4] == b"0"

        def advance_without_receipt():
            wire.frame = wire.physics.step(wire.angle_ref, wire.drive_ref)
            wire.now = round(wire.now + .020, 9)
            assert len(wire.frame.poses) == 20

        # The plant integrates 200 actual milliseconds. The observer receives
        # only the endpoints; it cannot infer wheel speeds between them.
        for _ in range(10):
            advance_without_receipt()
        after_gap = wire.recv(8192).split()
        assert max(map(abs, wire.frame.rpm)) <= .5
        assert after_gap[4] == b"0", "two isolated feedback frames authorized release"
        wire.sendall(f"{wire.generation} {wire.seq} {stop+1} 0 C".encode())
        assert wire.owner == 0
        for tick in range(1, 11):
            if tick > 1:
                advance_without_receipt()
            assert int(wire.recv(8192).split()[4]) == (tick == 10)
        wire.sendall(f"{wire.generation} {wire.seq} {stop+1} 0 C".encode())
        assert wire.owner == stop + 1


def test_control_loss_commands_zero_servo_velocity(monkeypatch):
    from wing_mj.env import make_env

    with make_env(training=False, mu=.30, steer_rpm=25, delay_ms=80) as env:
        env.reset(seed=483021, options={"layout": "parallel"})
        wire = env.driver.sim.socket
        for _ in range(2):
            wire.frame = wire.physics.step((.45,)*4, (0.,)*4)
            wire.now = round(wire.now + .020, 9)
        assert min(map(abs, wire.frame.steer_rates)) > 2.
        wire.recv(8192)
        stop = max(wire.generation << 32, wire.stop_ticket, wire.op, wire.owner) + 1

        # Read the actual steering velocity bound handed to the native solver
        # on the same tick that loses control and on the following faulted tick.
        native = wire.physics._advance
        rates = []
        def capture(model, data, ids, targets, wheels, rate, *remaining):
            rates.append(rate)
            return native(model, data, ids, targets, wheels, rate, *remaining)
        monkeypatch.setattr(wire.physics, "_advance", capture)
        wire.sendall(f"{wire.generation} {wire.seq} 0 {stop} L".encode())
        wire.recv(8192)
        wire.sendall(f"{wire.generation} {wire.seq} 0 {stop} I".encode())
        assert wire.fault and not any(wire.drive_ref)
        assert rates == [0., 0.]


def test_released_h16_feedback_and_stop_service(tmp_path):
    # Exercise the actual generated ROS service types and the frozen Python H16.
    # The simulation prefix and ROS overlay are the same ones used by Gazebo.
    output = tmp_path / "h16.json"
    subprocess.run([str(Path.home()/".local/bin/micromamba"), "run", "-p",
                    str(Path.home()/".local/wing-sim"), "bash", "-c",
                    'set -e; source "$HOME/wing_tournament/build/gate-h16/install/local_setup.bash"; '
                    'exec python -B -m gate_h16.service_checks --out "$1"', "h16-service", str(output)],
                   cwd=ROOT, check=True, capture_output=True, text=True)
    receipt = json.loads(output.read_bytes())
    assert receipt["stop"]["prestop_or_republished_samples_rejected"]
    assert receipt["stop"]["new_quiet_window_s"] == .2
    assert receipt["maintenance"]["device_alarm_inhibits_recovery"]
    assert receipt["session"]["native_36_field_device_mask"]


def test_delayed_native_rpm_tail_cannot_be_inferred_from_release_flag():
    import gzip
    import csv
    import z3

    base = ROOT/"evidence/sim2sim/fast"
    archive = Path(os.environ.get("WING_ARCHIVED_GAZEBO", Path.home()/"wing_mujoco_runs/sim2sim-01/fast-target"))
    cases = [r for r in json.loads((base/"early-finish-audit.json").read_bytes())["rows"]
             if r["p5_qualified"] is None]
    assert len(cases) == 6
    for case in cases:
        assert case["delay_ms"] == 80 and not case["p1_qualified"]
        assert case["p5_native_dwell_geometry_ok"] and case["p5_handoff_geometry_ok"]
        assert case["p5_dwell_max_observed_rpm"] is None
        raw = archive/case["native_source"]
        assert hashlib.sha256(raw.read_bytes()).hexdigest() == case["native_sha256"]
        with gzip.open(raw, "rt") as f:
            native_fields = next(csv.reader(f))
        assert not any("rpm" in field for field in native_fields)

    # Observations constrained here are the stored Boolean release verdict,
    # geometry qualifications and delayed public feedback. This is an
    # information bound on the scoring record, not a claim about all ODE forces.
    tail = z3.Real("peak_rpm_in_unrecorded_tail")
    for candidate, p5 in [(0, True), (z3.RealVal(".501"), False)]:
        s = z3.Solver()
        p1 = z3.BoolVal(False)
        s.add(tail == candidate, (tail <= z3.RealVal(".5")) == p5,
              z3.Not(z3.And(p1, tail <= z3.RealVal(".5"))))
        assert s.check() == z3.sat


def test_archived_sensor_delivery_changes_a_control_decision():
    from .golden_timing_probe import delayed_acquisition
    assert delayed_acquisition(True) == pytest.approx(.000012, abs=1e-12)
    assert delayed_acquisition(False) == 0.


def test_original_telemetry_joins_a_sealed_native_window():
    from .v2_historical_rpm import original_window
    base = ROOT/"evidence/sim2sim/fast"
    from wing_mj.fast_early import inspect
    cases = json.loads((base/"per-scenario.json").read_bytes())
    trial = next(c for c in cases if c["controls"] and c["reason"] == "success")
    archive = Path(os.environ.get("WING_ARCHIVED_GAZEBO",Path.home()/"wing_mujoco_runs/sim2sim-01/fast-target"))
    case = inspect(archive,trial)
    result = original_window(case,archive,archive/trial["controls"])
    assert result["frames"] == 26
    assert result["max_rpm"] == pytest.approx(case["p5_dwell_max_observed_rpm"],abs=1e-12)


def test_golden_startup_preserves_sensor_phase_after_a_late_release():
    from .golden_stimulus import placement_tick
    assert placement_tick(2_081_000_000) == placement_tick(1_761_000_000) == 2_081_000_000
    assert placement_tick(2_501_000_000) == 2_581_000_000
