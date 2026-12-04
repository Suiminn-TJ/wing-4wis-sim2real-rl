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
    test_dock_line_acquisition_and_release,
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
    original_mode_arbiter = LOCK["frozen_workspace_mode_arbiter"]
    assert original_mode_arbiter["sha256"] in (ROOT / original_mode_arbiter["source"]).read_text()
    assert hashlib.sha256((ROOT / original_mode_arbiter["path"]).read_bytes()).hexdigest() == original_mode_arbiter["sha256"]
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


def test_released_mode_arbiter_feedback_and_stop_service(tmp_path):
    # Exercise the actual generated ROS service types and the frozen Python Mode-Switch & Handover FSM.
    # The simulation prefix and ROS overlay are the same ones used by Gazebo.
    output = tmp_path / "handover-fsm.json"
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
    import z3
    from .v2_historical_rpm import recover, TICK_NS

    for row in recover():
        evidence = row["wheel_evidence"]
        end = evidence["end_ns"]
        prefix = list(range(end-500_000_000,end-80_000_000+TICK_NS,TICK_NS))
        tail = list(range(end-60_000_000,end+TICK_NS,TICK_NS))
        assert len(prefix) == 22 and evidence["proved_at_most_half_rpm_ns"] == prefix
        assert evidence["missing_original_ns"] == sorted(set(tail)-set(evidence["measured_stamp_ns"]))
        if not evidence["measured_frames"]:
            assert evidence["rpm_qualified"] is None and evidence["observed_peak_rpm"] is None

    # The stop predicate bound holds on the overlap. P1 already failed, so
    # the archived Boolean terminal also allows a P5 last tick above the cap.
    peak = z3.Real("peak_rpm_in_unrecorded_tail")
    for candidate, p5 in [(0, True), (z3.RealVal(".501"), False)]:
        s = z3.Solver()
        s.add(peak == candidate, (peak <= z3.RealVal(".5")) == p5,
              z3.Not(z3.And(z3.BoolVal(False), peak <= z3.RealVal(".5"))))
        assert s.check() == z3.sat


def test_delayed_prefix_rejects_wrong_clock_identity_and_handover():
    import copy
    from .v2_historical_rpm import FAST, delayed_prefix

    case = next(r for r in json.loads((FAST/"early-finish-audit.json").read_bytes())["rows"]
                if r["p5_qualified"] is None)
    archive = Path(os.environ.get("WING_ARCHIVED_GAZEBO",Path.home()/"wing_mujoco_runs/sim2sim-01/fast-target"))
    engine = (archive/case["native_source"]).parent
    paths = [engine.parent/"native-window.json", engine.parent/"initial.json", engine/"dr-transport.jsonl",
             engine.parent/"terminal.json", engine.parent/"sim2sim.json"]
    args = [json.loads(p.read_bytes()) for p in paths]
    assert len(delayed_prefix(case,*args)) == 22
    for which, keys, value in [
            (1, ("generation",), ["different-world",3]),
            (2, ("seed",), case["scenario_seed"]+1),
            (2, ("command","pending"), 3),
            (2, ("observation","received"), args[2]["observation"]["received"]-1),
            (2, ("observation","max_ns"), 100_000_000),
            (2, ("observation","last_pair_ns"), args[2]["observation"]["first_pairs_ns"][0]),
            (2, ("delivered_commands","exit","bus_kind"), "I"),
            (3, ("physics","owner_present"), True)]:
        mutated = copy.deepcopy(args)
        target = mutated[which]
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
        with pytest.raises(ValueError):
            delayed_prefix(case,*mutated)


def test_partial_original_receipts_do_not_supply_an_exact_peak(tmp_path):
    import csv
    import gzip
    from .v2_historical_rpm import TICK_NS, STEP_NS, archive_status, wheel_window

    # Synthetic reader fixtures only. A discovered archive always goes through
    # recover(), the frozen index and an actual certified handover first.
    end = 1_000_000_000
    stamps = list(range(end-500_000_000,end+TICK_NS,TICK_NS))
    prefix, tail = stamps[:-4], stamps[-4:]
    case = dict(generation=["fixture-world",3],scenario_seed=829,p5_public_dwell_complete_ns=end)
    native = tmp_path/"contacts.csv.gz"
    with gzip.open(native,"wt") as f:
        writer = csv.writer(f)
        writer.writerow(["sim_ns","x","y","z","roll","pitch","yaw"])
        for t in stamps:
            writer.writerow([t-STEP_NS,t*1e-9,2.,3.,0.,0.,.1])

    def write(name, raw):
        path = tmp_path/name
        with gzip.open(path,"wt") as f:
            for r in raw:
                f.write(json.dumps(r)+"\n")
        return path

    def check(raw):
        return wheel_window(case,native,[write("controls.jsonl.gz",raw)],prefix)

    rows = [dict(end_s=t*1e-9,generation=3,seed=829,leg=4,true_pose=[t*1e-9,2.,3.,0.,0.,.1],
                 measured_rpm=[.1,0.,0.,0.]) for t in tail]
    done = check(rows)
    assert done["missing_original_ns"] == [] and done["measured_frames"] == 4
    assert done["rpm_qualified"] is True and done["observed_peak_rpm"] == .1 and done["max_rpm"] is None
    assert archive_status(done) == "历史原件及延迟前缀证实轮速合格"
    partial = check(rows[:-1])
    assert archive_status(partial) == "历史归档不可判定（非 V2 缺陷）"
    assert partial["missing_original_ns"] == tail[-1:] and partial["rpm_qualified"] is None
    bad_rpm = {**rows[0],"measured_rpm":[0.,-.501,0.,0.]}
    failed = check([bad_rpm])
    assert failed["rpm_qualified"] is False and failed["violations_ns"] == tail[:1]
    assert failed["missing_original_ns"] == tail[1:] and failed["max_rpm"] is None
    assert archive_status(failed) == "历史原件证实轮速超限"
    failed_complete = check([bad_rpm,*rows[1:]])
    assert archive_status(failed_complete) == archive_status(failed)
    assert failed_complete["rpm_qualified"] is False and not failed_complete["missing_original_ns"]
    conflict = dict(bad_rpm,end_s=prefix[-1]*1e-9,true_pose=[prefix[-1]*1e-9,2.,3.,0.,0.,.1])
    with pytest.raises(ValueError,match="contradicts the sealed"):
        check([conflict,*rows])
    with pytest.raises(ValueError,match="original mission sample identity"):
        check([{**rows[0],"end_s":(stamps[0]-TICK_NS)*1e-9,"seed":830}])
    first = write("first.jsonl.gz",[rows[0]])
    second = write("second.jsonl.gz",[bad_rpm])
    with pytest.raises(ValueError,match="contradictory original"):
        wheel_window(case,native,[first,second],prefix)
    second = write("second.jsonl.gz",rows)
    merged = wheel_window(case,native,[first,second],prefix)
    assert merged["measured_frames"] == 4 and merged["missing_original_ns"] == []
    for bad in ([rows[0],rows[0]], [{**rows[0],"world_id":"another-world"}],
                [{**rows[0],"generation":4}], [{**rows[0],"true_pose":[0.]*6}],
                [{**rows[0],"measured_rpm":[float("nan")]*4}]):
        with pytest.raises(ValueError):
            check(bad)


def test_archived_sensor_delivery_changes_a_control_decision():
    from .golden_timing_probe import delayed_acquisition
    assert delayed_acquisition(True) == pytest.approx(.000012, abs=1e-12)
    assert delayed_acquisition(False) == 0.


def test_original_telemetry_joins_a_sealed_native_window(tmp_path):
    import gzip
    from .v2_historical_rpm import original_window, wheel_window
    base = ROOT/"evidence/sim2sim/fast"
    from wing_mj.fast_early import inspect
    cases = json.loads((base/"per-scenario.json").read_bytes())
    trial = next(c for c in cases if c["controls"] and c["reason"] == "success")
    archive = Path(os.environ.get("WING_ARCHIVED_GAZEBO",Path.home()/"wing_mujoco_runs/sim2sim-01/fast-target"))
    case = inspect(archive,trial)
    result = original_window(case,archive,archive/trial["controls"])
    assert result["frames"] == 26
    assert result["max_rpm"] == pytest.approx(case["p5_dwell_max_observed_rpm"],abs=1e-12)
    assert result["measured_frames"] == 26 and not result["missing_original_ns"]
    # Preserve the actual four lines byte-for-byte from a separately recorded
    # positive control. Here the complete original already verified the prefix.
    prefix = result["measured_stamp_ns"][:-4]
    last_four = set(result["measured_stamp_ns"][-4:])
    original = archive/trial["controls"]
    subset = tmp_path/"original-subset.jsonl.gz"
    with gzip.open(original,"rb") as source, gzip.open(subset,"wb") as dest:
        for line in source:
            if round(json.loads(line)["end_s"]*1e9) in last_four:
                dest.write(line)
    partial = wheel_window(case,archive/case["native_source"],[subset],prefix)
    assert partial["rpm_qualified"] == result["rpm_qualified"]
    assert partial["measured_frames"] == 4 and partial["max_rpm"] is None
    assert partial["missing_original_ns"] == [] and partial["measured_stamp_ns"] == sorted(last_four)


def test_golden_startup_preserves_sensor_phase_after_a_late_release():
    from .golden_stimulus import placement_tick
    assert placement_tick(2_081_000_000) == placement_tick(1_761_000_000) == 2_081_000_000
    assert placement_tick(2_501_000_000) == 2_581_000_000


@pytest.mark.parametrize("engine", ["mujoco", "gazebo"])
def test_full_route_wheel_feedback_detects_missing_frames_and_foreign_runs(tmp_path, engine):
    import gzip
    from .v2_route_dwell import wheel_feedback

    seed, epoch, t0 = 27, ["world-a", 2], 3_000_000_000
    times = t0 + np.arange(1, 4) * 20_000_000
    (tmp_path / "native-window.json").write_text(json.dumps({
        "source": "contacts.csv.gz", "epoch": epoch, "start_exclusive_ns": t0, "counted_steps": 60}))

    def write(stamps, speeds, trial_seed):
        if engine == "mujoco":
            np.savez(tmp_path / "native.npz", stamps=stamps, rpm=speeds,
                     seed=trial_seed, world_id=epoch[0], generation=epoch[1])
        else:
            with gzip.open(tmp_path / "controls.jsonl.gz", "wt") as stream:
                for stamp, values in zip(stamps, speeds, strict=True):
                    row = dict(start_s=(stamp-20_000_000)/1e9, end_s=stamp/1e9, seed=trial_seed,
                               generation=epoch[1], measured_rpm=values.tolist())
                    print(json.dumps(row), file=stream)

    rpm = np.arange(12).reshape(3, 4).astype(float)
    write(times, rpm, seed)
    assert wheel_feedback(tmp_path, engine, t0, 60, seed, epoch)["frames"] == 3
    for stamps, values, identity in ((times[[0, 2]], rpm[[0, 2]], seed),
                                     (times[[0, 0, 2]], rpm, seed),
                                     (times, rpm[:, :3], seed), (times, rpm, 99)):
        write(stamps, values, identity)
        with pytest.raises(ValueError):
            wheel_feedback(tmp_path, engine, t0, 60, seed, epoch)


def test_public_detour_translation_preserves_selected_mode_and_direction():
    from wing_mj.env import make_env
    from gate_b.plant import encode_body_velocity

    with make_env(training=False) as env:
        units = env.driver.units
        for mode in (2, 5):
            for vx, vy in ((0., 0.), (.06, .03), (-.06, .03), (.06, -.03),
                           (-.06, -.03), (0., .06), (0., -.06)):
                cmd = encode_body_velocity(units, mode, (0,0), vx, vy, 0., 2)
                assert cmd["mode"] == mode
                np.testing.assert_allclose(units.reference(cmd)[:3], [vx, vy, 0.], atol=1e-12)


@pytest.mark.parametrize("transit, dx, stopping, preferred, horizons", [
    (True, .04, (True, True), (True, True), [.30]),
    (True, .07, (True, True), (True, True), [1.50]),
    (False, .04, (True, True), (True, True), [1.50]),
    (True, .04, (False, True), (True, True), [1.50]),
    (True, .04, (True, False), (True, True), [1.50]),
    (True, .04, (True, True), (False, True), [.30, 1.50]),
    (True, .04, (True, True), (True, False), [.30, 1.50]),
])
def test_transit_preview_requires_a_visible_preferred_stopping_sweep(transit, dx, stopping, preferred, horizons):
    from gate_b.motion_guard import obstacle_preview

    now, pose, pivot = 42., (1., 2., .7), (.1, .2)
    motion = (.1, .02, -.03)
    receipts = []

    def evidence(pair):
        return dict(authorized=pair[0], observable=pair[1])

    def sweep(stamp, origin, center, angle, *, dx, dy, min_obstacle_m):
        assert (stamp, origin, center, min_obstacle_m) == (now, pose, pivot, .070)
        seconds = horizons[len(receipts)]
        assert (dx, dy, angle) == pytest.approx(tuple(v*seconds for v in motion))
        receipt = evidence(preferred if seconds == .30 else (False, False))
        receipts.append(receipt)
        return receipt

    result = obstacle_preview(sweep, now, pose, pivot, motion, (dx, .006),
                              .30, evidence(stopping), transit=transit)
    assert len(receipts) == len(horizons) and result is receipts[-1]


def test_extended_actor_history_uses_only_public_action_and_encoder_feedback():
    from gate_b.observations import ACTOR_HISTORY_N, HISTORY_EXTENDED, History

    extended=History(HISTORY_EXTENDED)
    ordinary=History()
    old={"angles":[0.]*4,"rpm":[0.]*4}
    for action in range(7):
        current={"angles":[.1*(action+1)]*4,"rpm":[float(action+1)]*4}
        for history in (extended,ordinary):
            history.append(old,current,action,.02,135.)
        old=current
    assert ACTOR_HISTORY_N==148 and len(extended.rows)==6
    np.testing.assert_array_equal(np.asarray(extended.rows)[-3:],np.asarray(ordinary.rows))
    np.testing.assert_array_equal(np.asarray(extended.rows)[:,8:15].argmax(1),np.arange(1,7))
    assert not History(HISTORY_EXTENDED).rows


def test_handover_fsm_archive_adapter_reads_legacy_timings_and_fault():
    from gate_h16.receipt import canonical_metrics, canonical_reason, intervals_ns

    assert intervals_ns({"fast":20_000_000,"switch_while_moving":300_000_000,"exit_center":1_020_000_000})=={
        "stationary_fast_switch":20_000_000,"moving_mode_switch":300_000_000,"terminal_center_and_release":1_020_000_000}
    assert canonical_reason("h16_fault")=="handover_fsm_fault"
    assert canonical_metrics({"h16_phase":"idle","h16_centered":True,"owner_present":False})=={
        "handover_fsm_phase":"idle","handover_fsm_centered":True,"owner_present":False}
