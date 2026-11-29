"""Gazebo private launch variant using the nominal chassis launch entry."""
import importlib.util

from gate_m3.physical import ROOT, transform_model


def generate_launch_description():
    path = ROOT / "src/wing_nav_chassis_sim/launch/chassis.launch.py"
    spec = importlib.util.spec_from_file_location("nominal_chassis_launch", path)
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    return launch.generate_launch_description(transform_model)
