#include "chassis_sdk/kinematics.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace chassis_sdk {

LocalVelocityResult local_velocity(const Motion &motion, double x_m, double y_m) {
  const auto &velocity = motion.velocity;
  for (double value : {velocity.vx_mps, velocity.vy_mps, velocity.yaw_rate_radps,
                       motion.reference_x_m, motion.reference_y_m, x_m, y_m}) {
    if (!std::isfinite(value)) {
      return {{Error::invalid_argument, "Motion and wheel coordinates must be finite"}, std::nullopt};
    }
  }

  const double dx = x_m - motion.reference_x_m;
  const double dy = y_m - motion.reference_y_m;
  PlanarVelocity result;
  result.x_mps = velocity.vx_mps - velocity.yaw_rate_radps * dy;
  result.y_mps = velocity.vy_mps + velocity.yaw_rate_radps * dx;
  if (!std::isfinite(result.x_mps) || !std::isfinite(result.y_mps)) {
    return {{Error::invalid_argument, "Local velocity overflow"}, std::nullopt};
  }
  return {{}, result};
}

namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double steering_limit_rad = 1.7453292519943295;

bool valid_range(const SteeringRange &range) {
  return std::isfinite(range.minimum_rad) && std::isfinite(range.maximum_rad) &&
         range.minimum_rad < range.maximum_rad &&
         range.minimum_rad >= -steering_limit_rad && range.maximum_rad <= steering_limit_rad;
}

bool within(double angle, const SteeringRange &range) {
  return std::isfinite(angle) && angle >= range.minimum_rad && angle <= range.maximum_rad;
}

// 带参考点的请求先换算到车体中心，再检查平移速度。驻点旋转也用同一车心定义。
Result center_speed_scale(const Motion &motion, const Config &config, double &scale) {
  scale = 1;
  if (!config.max_linear_mps) return {};
  if (!std::isfinite(*config.max_linear_mps) || *config.max_linear_mps <= 0)
    return {Error::invalid_argument, "Invalid maximum chassis translation speed"};
  const auto center = local_velocity(motion, 0, 0);
  if (!center.value) return center.result;
  const double speed = std::hypot(center.value->x_mps, center.value->y_mps);
  if (!std::isfinite(speed)) return {Error::invalid_argument, "Chassis translation speed overflows"};
  if (speed > *config.max_linear_mps) scale = *config.max_linear_mps / speed;
  return {};
}

Result wheel_error(std::size_t i, const std::string &message) {
  return {Error::invalid_argument, "Wheel " + std::to_string(i) + ": " + message};
}

// 连续限速和普通分配使用同一套轮位、轮径和传动比换算。
Result wheel_speed(const Motion &motion, const WheelConfig &wheel, std::size_t i,
                   PlanarVelocity &velocity, double &rpm) {
  if (!wheel.x_m || !wheel.y_m || !wheel.radius_m || !wheel.motor_per_wheel_ratio) {
    return wheel_error(i, "geometry, radius and motor/wheel ratio are required");
  }
  if (!std::isfinite(*wheel.radius_m) || *wheel.radius_m <= 0 ||
      !std::isfinite(*wheel.motor_per_wheel_ratio) || *wheel.motor_per_wheel_ratio <= 0) {
    return wheel_error(i, "invalid radius or motor/wheel ratio");
  }
  const auto local = local_velocity(motion, *wheel.x_m, *wheel.y_m);
  if (!local.value) {
    return local.result;
  }
  velocity = *local.value;
  const double speed = std::hypot(velocity.x_mps, velocity.y_mps);
  rpm = (speed / *wheel.radius_m) * *wheel.motor_per_wheel_ratio * (60 / (2 * pi));
  if (!std::isfinite(rpm)) {
    return wheel_error(i, "required motor rpm overflows");
  }
  return {};
}
}  // namespace

Result limit_stream_motion(Motion &motion, const Config &config, double &scale) {
  if (!std::isfinite(config.max_drive_motor_rpm) || config.max_drive_motor_rpm <= 0) {
    return {Error::invalid_argument, "Invalid maximum motor rpm"};
  }
  double peak = 0;
  for (std::size_t i = 0; i < config.wheels.size(); ++i) {
    PlanarVelocity velocity;
    double rpm;
    const auto result = wheel_speed(motion, config.wheels[i], i, velocity, rpm);
    if (result.error != Error::none) {
      return result;
    }
    peak = std::max(peak, rpm);
  }
  if (peak > 0 && config.max_drive_motor_rpm < 1) {
    return {Error::invalid_argument, "Motor rpm limit cannot represent nonzero drive"};
  }
  // 驱动器只接受整数 RPM；非整数上限还要保证四舍五入后合法。
  const double round_boundary = std::floor(config.max_drive_motor_rpm) + 0.5;
  const double limit = std::min(config.max_drive_motor_rpm, std::nextafter(round_boundary, 0.0));
  const auto center = center_speed_scale(motion, config, scale);
  if (center.error != Error::none) return center;
  if (peak > limit) scale = std::min(scale, limit / peak);
  if (scale < 1) {
    // 车心线速度和所有轮速共用比例，留出轮速重算的舍入余量。
    scale *= 1 - 16 * std::numeric_limits<double>::epsilon();
    motion.velocity.vx_mps *= scale;
    motion.velocity.vy_mps *= scale;
    motion.velocity.yaw_rate_radps *= scale;
  }
  return {};
}

Result validate_steering_path(const Config &config, const WheelValues &current,
                              const WheelValues &target, bool path_verified) {
  if (!path_verified) {
    return {Error::unavailable, "Monotonic absolute steering travel has not been verified"};
  }
  for (std::size_t i = 0; i < config.wheels.size(); ++i) {
    const auto &range = config.wheels[i].steering_range;
    if (!valid_range(range)) {
      return wheel_error(i, "invalid steering range");
    }
    if (!within(current[i], range)) {
      return wheel_error(i, "current angle outside limits or invalid");
    }
    if (!within(target[i], range)) {
      return wheel_error(i, "target angle outside limits or invalid");
    }
    // A monotonic segment is contained in the interval iff both endpoints are.
  }
  return {};
}

AllocationResult allocate_motion(const Motion &motion, const Config &config,
                                 const WheelValues &current, bool path_verified) {
  const auto path = validate_steering_path(config, current, current, path_verified);
  if (path.error != Error::none) {
    return {path, std::nullopt};
  }
  if (!std::isfinite(config.max_drive_motor_rpm) || config.max_drive_motor_rpm <= 0) {
    return {{Error::invalid_argument, "Invalid maximum motor rpm"}, std::nullopt};
  }

  double center_scale;
  const auto center = center_speed_scale(motion, config, center_scale);
  if (center.error != Error::none) return {center, std::nullopt};
  if (center_scale < 1)
    return {{Error::invalid_argument, "Chassis translation exceeds configured maximum"}, std::nullopt};

  WheelTargets target;
  for (std::size_t i = 0; i < config.wheels.size(); ++i) {
    const auto &wheel = config.wheels[i];
    PlanarVelocity velocity;
    double rpm;
    const auto result = wheel_speed(motion, wheel, i, velocity, rpm);
    if (result.error != Error::none) {
      return {result, std::nullopt};
    }
    target.angle_rad[i] = current[i];
    if (velocity.x_mps == 0 && velocity.y_mps == 0) {
      continue;
    }

    if (rpm > config.max_drive_motor_rpm) {
      return {wheel_error(i, "required motor rpm exceeds limit"), std::nullopt};
    }

    const double heading = std::atan2(velocity.y_mps, velocity.x_mps);
    double shortest_travel = std::numeric_limits<double>::infinity();
    bool found = false;
    // 每个轮子选转动最少的等效角度。角度相差 180° 时用相反轮速实现同向滚动。
    // 转动距离相同时保留原方向对应的正轮速。
    for (int half_turns : {0, -1, 1}) {
      const double angle = heading + half_turns * pi;
      if (!within(angle, wheel.steering_range)) {
        continue;
      }
      const double travel = std::abs(angle - current[i]);
      if (travel >= shortest_travel) {
        continue;
      }
      shortest_travel = travel;
      target.angle_rad[i] = angle;
      if (half_turns == 0) {
        target.motor_rpm[i] = rpm;
      } else {
        target.motor_rpm[i] = -rpm;
      }
      found = true;
    }
    if (!found) {
      return {wheel_error(i, "no legal equivalent steering angle"), std::nullopt};
    }
  }
  const auto final_path = validate_steering_path(config, current, target.angle_rad, path_verified);
  if (final_path.error != Error::none) {
    return {final_path, std::nullopt};
  }
  return {{}, target};
}

}  // namespace chassis_sdk
