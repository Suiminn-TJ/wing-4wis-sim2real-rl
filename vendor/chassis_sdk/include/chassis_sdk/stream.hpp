#pragma once
#include "chassis_sdk/kinematics.hpp"

namespace chassis_sdk {
struct StreamStep {
  Motion motion;  // Velocity at the body origin; reference_x/y are zero.
  WheelTargets targets;
  double fraction{};  // Towards the speed-limited goal; 0 while braking or steering in place.
};
struct StreamStepResult {
  Result result;
  std::optional<StreamStep> value;
};

// The executor supplies fresh calibrated angles and verifies standstill before
// starting a stationary steering maneuver and before releasing traction.
StreamStepResult next_stream_step(const Motion &previous, const Motion &desired,
    const Config &config, const WheelTargets &last_targets,
    const WheelValues &actual_angles, double dt_seconds);
}  // namespace chassis_sdk
