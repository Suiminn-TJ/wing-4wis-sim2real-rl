import numpy as np
import pytest

from gate_b.fast_envelope import ACCEL, BRAKE, FastEnvelope, MAX_SPEED, track
from gate_scene.geometry import route


@pytest.mark.parametrize("angle", (-30, -40))
def test_speed_profile_stays_in_waypoint_disks_and_braking_bounds(angle):
    xy, s, v, clearance, gates = track(angle)
    assert v[0] == v[-1] == 0.
    assert np.max(v) <= MAX_SPEED and np.all(v >= 0.)
    assert min(clearance) >= .050
    assert np.all(np.diff(v*v) <= 2*ACCEL*np.diff(s) + 1.e-12)
    assert np.all(-np.diff(v*v) <= 2*BRAKE*np.diff(s) + 1.e-12)
    points = route(angle)
    assert all(np.linalg.norm(xy[gates[k]] - points[k]) <= .03 for k in (1,2,3))


def test_extension_needs_fresh_witness_and_cannot_override_a_hazard():
    evidence=dict(reason="unknown_hull", hull_known=1, support_known=0, obstacle_cells=0,
                  drop_cells=0, occluded_cells=0)
    assert FastEnvelope.allows_extended(evidence)
    for key in ("obstacle_cells","drop_cells","occluded_cells"):
        assert not FastEnvelope.allows_extended({**evidence,key:1})
    assert not FastEnvelope.allows_extended({**evidence,"hull_known":0})
    assert not FastEnvelope.allows_extended({**evidence,"reason":"stale_cloud"})


def test_option_mask_keeps_legal_fallback_when_no_fast_option_is_legal(monkeypatch):
    from gate_b.env import GateBEnv

    env=object.__new__(GateBEnv)
    env.fixed_action=None
    env.packet={"public":{},"fast_compatible":[False,True,False,False,False,True,False]}
    mask=np.array([False,True,False,False,False,True,True])
    monkeypatch.setattr("gate_b.env.action_mask",lambda *a,**k: mask.copy())
    assert np.flatnonzero(env.physical_mask()).tolist()==[1,5]
    mask[1]=mask[5]=False
    assert np.flatnonzero(env.physical_mask()).tolist()==[6]


def test_unexcited_traction_uses_floor_and_yaw_mismatch_only_reduces_it():
    from gate_b.fast_envelope import FRICTION_FLOOR
    from gate_scene.geometry import WHEELS

    env=FastEnvelope(-30)
    data=dict(t=0.,twist=(.2,0.,0.))
    # A wheel solution for 0.4 rad/s yaw, paired with zero gyro rotation.
    velocities=[(.4*-y+.2,.4*x) for x,y in WHEELS]
    data.update(rpm=[np.hypot(*v)/(.0535*2*np.pi/60) for v in velocities],
                angles=[np.arctan2(v[1],v[0]) for v in velocities])
    env.update_traction(data)
    assert .6*FRICTION_FLOOR <= env.friction < FRICTION_FLOOR
    after=env.friction
    env.update_traction(data)
    assert env.friction==after
    env.update_traction({**data,"t":.02,"twist":(.015,0.,0.)})
    assert after < env.friction <= FRICTION_FLOOR
