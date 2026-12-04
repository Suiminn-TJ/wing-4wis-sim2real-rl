"""Counterexample to extending an unobserved entry patch into the patrol route."""
import math

from gate_b.motion_guard import braking_sweep


def test_one_blind_cell_has_two_clearance_outcomes():
    # Minimal reduction of B2 / 4832991 / MuJoCo nominal. Only the public
    # grid, odometry, measured brake motion and the published 0.5 x 0.4 m
    # vehicle envelope enter this calculation. Both hypotheses leave all
    # published lidar support returns and the certified entry cells unchanged.
    point_xy = (-42.284, -94.799)
    cell_center = (-42.300, -94.780)  # one unknown FR 40 mm grid cell
    axle_pose = (-42.49126086383757, -94.53378457353942, -.5300466396146626)
    nav_pose = (-42.5002133528145, -94.54318044563021, -.516155520258327)
    dx, dy, phi = .01485179040000341, -.002150275352851117, -.0008394895292307583
    assert max(abs(a-b) for a,b in zip(point_xy, cell_center)) < .020
    ox, oy = point_xy[0]-axle_pose[0], point_xy[1]-axle_pose[1]
    co, si = math.cos(axle_pose[2]), math.sin(axle_pose[2])
    bx, by = co*ox+si*oy, -si*ox+co*oy
    nx, ny, yaw = nav_pose
    wx, wy = nx+bx*math.cos(yaw)-by*math.sin(yaw), ny+bx*math.sin(yaw)+by*math.cos(yaw)
    along = (wx+42.49)*math.cos(-math.pi/6) + (wy+94.54)*math.sin(-math.pi/6) + .6
    # Farthest certified forward coordinate after the 24 mm registration pad.
    assert along > .6 + .03 + .25 + .05 - .024
    def gap(x,y):
        return math.hypot(max(0., abs(x)-.25), max(0., abs(y)-.20))
    before = gap(bx,by)
    x, y = bx-dx, by-dy
    after = gap(math.cos(phi)*x+math.sin(phi)*y, -math.sin(phi)*x+math.cos(phi)*y)
    # A wholly supported patch imposes no edge at this point. An unobserved
    # boundary element here satisfies the initial 50 mm and crosses it at stop.
    assert .0628 < before < .0630
    assert .0481 < after < .0483


def test_measured_braking_is_checked_even_for_neutral_and_exit():
    class Unobserved:
        last = .8
        def sweep(self, now, pose, pivot, angle, **sweep):
            assert sweep["min_obstacle_m"] == .050
            assert sweep["dx"] > .02
            return {"authorized":False, "observable":False, "reason":"stale_cloud"}
    cmd = dict(mode=5, pivot=(0,0), forward=0., left=0., turn=0.)
    stopped, veto, detail = braking_sweep(Unobserved(), 1., (0,0,0), cmd,
                                         (0.,0.,0.), (.08,0.,0.),
                                         entry_prior=None, entering=False)
    assert stopped == cmd
    assert veto == "braking_stale_cloud"
    assert detail["measured_or_requested"] == "measured"


def test_entry_prior_checks_actual_momentum_before_issuing_a_capped_request():
    from pathlib import Path
    import yaml
    from gate_h16.units import ModeArbiterUnits
    from vendor.h16.chassis_tools.h16 import input as sticks
    from gate_b.motion_guard import UNKNOWN_SPEED_M_S, UNKNOWN_YAW_RAD_S, partial_witness
    from gate_b.scan import SectorMap

    pose = (0., 0., 0.)
    prior = (*pose, (0., 0.), (.60, 0.))
    grid = SectorMap()
    # One fresh rear return. The entry survey can support the tyres but
    # contributes no sensor witness to the forward braking envelope.
    assert grid.observe(1., [[-2., 0., -.03]], pose, (0., 0.))
    config = Path(__file__).resolve().parents[1] / "vendor/chassis_sdk/config/chassis.rk3588.yaml"
    units = ModeArbiterUnits.from_config(yaml.safe_load(config.read_text()), sticks)
    cmd = units.encode(5, forward_mps=.04)
    request = units.reference(cmd)[:3]
    for measured in ((.12, 0., 0.), (.04, 0., .18)):
        stopped, reason, detail = braking_sweep(
            grid, 1., pose, cmd, request, measured, entry_prior=prior, entering=True)
        assert stopped["forward"] == 0. and reason in ("braking_unknown_hull", "braking_unknown_support")
        assert detail["measured_or_requested"] == "measured"
        assert not partial_witness(detail)

    for measured in ((UNKNOWN_SPEED_M_S, 0., 0.), (.04, 0., UNKNOWN_YAW_RAD_S)):
        allowed, reason, detail = braking_sweep(
            grid, 1., pose, cmd, request, measured, entry_prior=prior, entering=True)
        assert (allowed, reason, detail) == (cmd, None, None)


def test_private_exam_missing_frame_and_latched_world(tmp_path):
    import ctypes
    import json
    import numpy as np
    import pytest
    from gate_b.exam_stop import NativeExam, MuJoCoExam, CORNER_STEP_M, ExamInterrupted
    from gate_b.native_score import NativeScore
    from gate_scene.geometry import WingSurface, entry, obstacle
    from wing_mj.physics import native
    surface=WingSurface()
    native_arm=native()[1]
    pose=np.array([*entry(-30),4.,0.,0.,-.5])
    exam=MuJoCoExam(tmp_path,1.,pose,surface,-30,native_arm)
    x,y,r,_=obstacle(-30)
    pose=np.array([x+r+.25+.052,y,4.,0.,0.,0.])
    native_arm(ctypes.byref(exam.native),pose.ctypes.data)
    assert exam.native.stop and abs(exam.native.clearance-.052)<1e-10
    with pytest.raises(ExamInterrupted):
        exam.record(1,pose[None,:],np.array([15]),np.array([0,0]),.001)
    receipt=json.loads((tmp_path/"independent-exam-stop.json").read_text())
    assert receipt["elapsed_s"]==.001 and receipt["true_clearance_m"]>=.050
    native_csv=tmp_path/"contacts.csv"
    native_csv.write_text("step,sim_ns,x,y,roll,pitch,yaw,body_obstacle,obstacle_mask,mask\n")
    score=NativeScore(native_csv)
    try:
        score.begin(1.)
        with pytest.raises(RuntimeError,match="stale"):
            score.read(1.002,None)
    finally:
        score.close()


def test_mujoco_exam_ends_inside_a_control_tick(tmp_path):
    import json
    import numpy as np
    import pytest
    from gate_b.exam_stop import ExamInterrupted, MuJoCoExam
    from gate_scene.geometry import WingSurface, obstacle
    from wing_mj.physics import ChassisPhysics
    physics=ChassisPhysics(flat=True)
    cx,cy,r,_=obstacle(-30)
    frame=physics.reset(cx+r+.25+.055,cy,0.)
    # A controlled test on the independent flat pad starts outside the exam
    # line, with a bounded velocity towards the separately declared exam post.
    physics.data.qvel[0]=-.5
    physics.exam=MuJoCoExam(tmp_path,8.,frame.pose,WingSurface(),-30,
                           physics._arm_exam,physics.data.time)
    with pytest.raises(ExamInterrupted,match="stopped the world"):
        physics.step(frame.angles,(0,)*4)
    receipt=json.loads((tmp_path/"independent-exam-stop.json").read_text())
    assert .001 <= receipt["elapsed_s"] < .020
    assert .050 <= receipt["true_clearance_m"] <= .053
    assert 0 < receipt["max_corner_step_m"] < .003
    with np.load(tmp_path/"exam-native-tail.npz") as tail:
        assert len(tail["poses"]) == round(receipt["elapsed_s"]*1000) == len(tail["masks"])
    frozen_time=physics.data.time
    with pytest.raises(RuntimeError,match="cannot advance"):
        physics.step(frame.angles,(0,)*4)
    assert physics.data.time == frozen_time
