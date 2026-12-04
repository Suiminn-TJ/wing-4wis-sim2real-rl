"""Optimistic time bounds using the registered route and frozen actuator settings."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from gate_scene.geometry import entry, route


def travel(distance, acceleration, braking, cap=math.inf):
    peak = math.sqrt(2*distance/(1/acceleration+1/braking))
    speed = min(cap,peak)
    ramps = (1/acceleration+1/braking)*speed
    return ramps + max(0.,distance-.5*speed*ramps)/speed


def bounds(angle,mu):
    root=Path(__file__).resolve().parents[1]
    cfg=yaml.safe_load((root/"vendor/chassis_sdk/config/chassis.rk3588.yaml").read_text())
    wheel=cfg["wheels"]["FL"]
    rpm_mps=wheel["radius_m"]*math.tau/60
    d=np.linalg.norm(np.diff(np.array([entry(angle),*route(angle)]),axis=0),axis=1)
    # At each end of every segment, a passing pose can consume at most that disk's radius.
    # Sum the individual lower bounds. The best drive through all disks can be longer.
    radii=np.array([0.,.03,.03,.03,.03,.05])
    length=d-radii[1:]-radii[:-1]
    a=cfg["stream"]["drive_acceleration_rpmps"]*rpm_mps
    b=cfg["stream"]["drive_deceleration_rpmps"]*rpm_mps
    sdk=min(cfg["operator"]["max_linear_mps"],cfg["drive"]["max_motor_rpm"]*rpm_mps)
    parts=[float(length[0]),float(sum(length[1:]))]
    # P1 and P5 must each prove 0.5 s stationary. The H16 exit duration is
    # listed separately because it depends on measured steering at entry.
    friction=mu*9.81
    return dict(angle=angle,friction=mu,nominal_length_m=float(d.sum()),disk_lower_length_m=float(length.sum()),
                stationary_s=1., sdk_max_mps=sdk, frozen_app_caps_mps=[.16,.22],
                frozen_app_cap_s=1+sum(travel(s,a,b,c) for s,c in zip(parts,(.16,.22),strict=True)),
                sdk_lower_s=1+sum(travel(s,a,b,sdk) for s in parts),
                unlocked_friction_lower_s=1+sum(travel(s,friction,friction) for s in parts),
                frozen_exit_measured_s=1.020)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--angle",type=int,choices=(-30,-40),default=-30)
    args=parser.parse_args()
    print(json.dumps([bounds(args.angle,mu) for mu in (1.,.30)],indent=2))
