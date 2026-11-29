import math
from pathlib import Path

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def chassis_parameters(path):
    # 只读取几何和运动参数。当前模型要求对称、同轮径的四个直驱轮。
    with open(path, encoding="utf-8") as source:
        config = yaml.safe_load(source)
    wheels = config["wheels"]
    front_left = wheels["FL"]
    length, width = front_left["x_m"], front_left["y_m"]
    if length <= 0 or width <= 0 or front_left["radius_m"] <= 0:
        raise ValueError("FL must be at positive x/y with a positive radius")
    locations = {"FL": (length, width), "FR": (length, -width),
                 "RL": (-length, width), "RR": (-length, -width)}
    for name, (x, y) in locations.items():
        wheel = wheels[name]
        if (not math.isclose(wheel["x_m"], x) or not math.isclose(wheel["y_m"], y)
                or wheel["radius_m"] != front_left["radius_m"]
                or wheel["motor_per_wheel_ratio"] != 1
                or wheel["steering_range"] != front_left["steering_range"]):
            raise ValueError(f"{name} geometry differs from the symmetric direct-drive model")
    stream = config["stream"]
    values = {
        "half_length": length, "half_width": width, "wheel_radius": front_left["radius_m"],
        "steering_min": front_left["steering_range"]["minimum_rad"],
        "steering_max": front_left["steering_range"]["maximum_rad"],
        "tracking_error_limit_rad": stream["tracking_error_limit_rad"],
        "steering_rate": stream["steering_rate_rpm"] * math.tau / 60,
        "max_wheel_rpm": config["drive"]["max_motor_rpm"],
        "drive_acceleration_rpmps": stream["drive_acceleration_rpmps"],
        "drive_deceleration_rpmps": stream["drive_deceleration_rpmps"],
        "max_linear_mps": config["operator"]["max_linear_mps"],
        "max_yaw_radps": config["operator"]["max_yaw_radps"],
        "command_timeout": config["timing"]["command_timeout_ms"] / 1000,
    }
    return {name: str(value) for name, value in values.items()}


def launch_chassis(context, transform_model=None):
    share = Path(get_package_share_directory("wing_nav_chassis_sim"))
    gazebo = Path(get_package_share_directory("gazebo_ros"))
    config = LaunchConfiguration("chassis_config").perform(context)
    mappings = chassis_parameters(config) if config else {}
    mappings["enable_lidar"] = LaunchConfiguration("enable_lidar").perform(context)
    model = xacro.process_file(str(share / "urdf/chassis.urdf.xacro"), mappings=mappings).toxml()
    if transform_model is not None:
        model = transform_model(model)
    return [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(gazebo / "launch/gazebo.launch.py")),
                                 condition=IfCondition(LaunchConfiguration("start_gazebo")),
                                 launch_arguments={"world": LaunchConfiguration("world"),
                                                   "gui": LaunchConfiguration("gui")}.items()),
        Node(package="robot_state_publisher", executable="robot_state_publisher", namespace="robot1",
             parameters=[{"use_sim_time": True, "frame_prefix": "robot1/",
                          "robot_description": ParameterValue(model, value_type=str)}]),
        Node(package="tf2_ros", executable="static_transform_publisher", name="world_to_robot1_odom",
             arguments=["--frame-id", "world", "--child-frame-id", "robot1/odom"],
             parameters=[{"use_sim_time": True}]),
        Node(package="gazebo_ros", executable="spawn_entity.py", name="spawn_robot1", output="screen",
             arguments=["-entity", "robot1", "-topic", "/robot1/robot_description",
                        "-x", LaunchConfiguration("x"), "-y", LaunchConfiguration("y"),
                        "-z", LaunchConfiguration("z"), "-Y", LaunchConfiguration("yaw")]),
    ]


def generate_launch_description(transform_model=None):
    share = Path(get_package_share_directory("wing_nav_chassis_sim"))
    defaults = {"world": str(share / "worlds/flat.world"), "gui": "false", "start_gazebo": "true",
                "chassis_config": "", "enable_lidar": "true", "x": "0", "y": "0", "z": "0.06", "yaw": "0"}
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()]
                             + [OpaqueFunction(function=launch_chassis, kwargs={"transform_model": transform_model})])
