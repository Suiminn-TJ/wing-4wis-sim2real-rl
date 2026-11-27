#pragma once
#include "chassis_sdk/config.hpp"
#include <optional>

namespace chassis_sdk {

struct PlanarVelocity {
  double x_mps{};
  double y_mps{};
};

struct LocalVelocityResult {
  Result result;
  std::optional<PlanarVelocity> value;  // Never consume a value on failure.
};

// Pure calculation at wheel position (x_m, y_m) relative to the body origin.
// Motion.velocity is at Motion.reference_(x/y)_m, not necessarily the origin.
// This does not choose wheel angles or command hardware.
LocalVelocityResult local_velocity(const Motion &motion, double x_m, double y_m);

struct WheelTargets {
  WheelValues angle_rad{};  // FL/FR/RL/RR, relative to each wheel's forward zero.
  WheelValues motor_rpm{};  // Mechanical motor rpm along angle_rad, before drive_sign.
};

struct AllocationResult {
  Result result;
  std::optional<WheelTargets> value;
};

// path_verified means the actuator is known to travel monotonically between the
// specified absolute angles. Endpoint checks alone cannot establish that fact.
Result validate_steering_path(const Config &config, const WheelValues &current_angle_rad,
                              const WheelValues &target_angle_rad, bool path_verified);

// For stream commands only: scale all three velocity components together.
// Reference point is unchanged; scale == 1 means the request fits as given.
Result limit_stream_motion(Motion &motion, const Config &config, double &scale);

// Pure wheel allocation; execution must separately verify mapping, calibration,
// fresh feedback and commissioning. No electrical sign is applied here.
// Each wheel chooses its nearest legal equivalent angle and matching rpm sign.
AllocationResult allocate_motion(const Motion &motion, const Config &config,
                                 const WheelValues &current_angle_rad, bool path_verified);

}  // namespace chassis_sdk
