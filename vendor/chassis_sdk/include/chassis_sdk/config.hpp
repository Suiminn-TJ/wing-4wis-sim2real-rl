#pragma once

#include "chassis_sdk/types.hpp"
#include <optional>

namespace chassis_sdk {

struct DriveAddress {
  unsigned controller{};  // Index in Config::drive_controllers.
  unsigned channel{};     // 0 = controller left, 1 = controller right.
};

struct ZlacConfig {
  std::string interface{"can0"};
  std::optional<unsigned> node_id;  // Assigned from the actual installation.
};

struct SteeringRange {
  double minimum_rad{-1.7453292519943295};  // -100 deg relative to forward zero.
  double maximum_rad{1.7453292519943295};   // +100 deg; both endpoints included.
};

struct WheelConfig {
  std::optional<unsigned> steering_id;
  std::optional<DriveAddress> drive;
  std::optional<double> x_m;
  std::optional<double> y_m;
  std::optional<double> radius_m;
  std::optional<double> motor_per_wheel_ratio;
  std::optional<int> steering_sign;
  std::optional<int> drive_sign;
  SteeringRange steering_range{};
};

struct Config {
  Mode mode{Mode::reference};
  bool auto_park{true};  // Calibration ignores this and never parks automatically.
  unsigned steering_device_index{1};  // Vendor SDK can1, 1 Mbit/s.
  std::string zero_file;  // Existing ID1..4 zero_positions.txt; not a new calibration.
  std::vector<ZlacConfig> drive_controllers;
  std::array<WheelConfig, 4> wheels;  // FL, FR, RL, RR.
  bool commissioned{};
  bool steering_path_verified{};  // Actual absolute move follows the direct unwrapped interval.
  bool zero_verified{};  // Forward zero file has been checked on this installation.
  bool stream_enabled{};  // Enable only after verifying continuous target updates on hardware.
  std::chrono::milliseconds stream_period{100};
  double steering_rate_limit_radps{0.5};
  double drive_acceleration_rpmps{10.0};
  double tracking_error_limit_rad{0.15};
  // Software protection defaults; verify against the installed actuator dynamics.
  double drive_tracking_error_rpm{8.0};  // Ceiling; low-speed tolerance is max(0.5 rpm, |target|/2).
  std::chrono::milliseconds drive_tracking_timeout{1500};
  std::chrono::milliseconds steering_tracking_timeout{1000};
  double steering_motor_rpm{20.0};
  double max_drive_motor_rpm{50.0};
  std::chrono::milliseconds command_timeout{1000};
  std::chrono::milliseconds feedback_timeout{800};
  std::chrono::milliseconds pose_timeout{8000};
  // 未单独设置制动斜率时，沿用原有加速度，包括直接构造 Config 的调用方。
  std::optional<double> drive_deceleration_rpmps;
  std::optional<double> drive_overspeed_rpm;
  std::optional<double> max_linear_mps;      // 车体中心平移速度。
  std::optional<double> stream_steering_motor_rpm;  // 连续行驶专用的舵机位置模式限速。
  std::optional<double> max_steering_output_rpm;  // 所有舵机速度命令的独立保险。

  bool allows_steering_rpm(double rpm) const {
    return rpm > 0 && rpm <= max_steering_output_rpm.value_or(100.0);
  }

  double stream_steering_speed_rpm() const {
    return stream_steering_motor_rpm.value_or(steering_motor_rpm);
  }

  double feedback_speed_limit_rpm() const {
    return drive_overspeed_rpm.value_or(1.5 * max_drive_motor_rpm);
  }
};

}  // namespace chassis_sdk
