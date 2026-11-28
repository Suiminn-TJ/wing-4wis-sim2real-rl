#include "chassis_sdk/stream.hpp"
#include <algorithm>
#include <cmath>

namespace chassis_sdk {
namespace {
bool positive(double value) {
  return std::isfinite(value) && value > 0;
}

double peak_rpm(const WheelTargets &targets) {
  double peak = 0;
  for (double rpm : targets.motor_rpm) peak = std::max(peak, std::abs(rpm));
  return peak;
}

Motion blend(const Motion &previous, const Motion &desired, double fraction) {
  Motion motion;
  motion.velocity.vx_mps =
      (1 - fraction) * previous.velocity.vx_mps + fraction * desired.velocity.vx_mps;
  motion.velocity.vy_mps =
      (1 - fraction) * previous.velocity.vy_mps + fraction * desired.velocity.vy_mps;
  motion.velocity.yaw_rate_radps =
      (1 - fraction) * previous.velocity.yaw_rate_radps + fraction * desired.velocity.yaw_rate_radps;
  motion.reference_x_m = 0;
  motion.reference_y_m = 0;
  return motion;
}

bool bounded(const WheelTargets &previous, const WheelTargets &next,
             double angle_step, double rpm_step) {
  for (std::size_t i = 0; i < 4; ++i) {
    if (std::abs(previous.angle_rad[i] - next.angle_rad[i]) > angle_step ||
        std::abs(previous.motor_rpm[i] - next.motor_rpm[i]) > rpm_step) {
      return false;
    }
  }
  return true;
}

// 保持现有轮角及车体运动方向，四轮按同一比例减速，直至命令精确为零。
StreamStep brake(const Motion &from, const WheelTargets &last, double rpm_step) {
  const double peak = peak_rpm(last);
  const double scale = peak > rpm_step ? (peak - rpm_step) / peak : 0;
  auto targets = last;
  for (double &rpm : targets.motor_rpm) rpm *= scale;
  return {blend({}, from, scale), targets, 0};
}

bool needs_standstill(const WheelTargets &last, const WheelTargets &next) {
  for (std::size_t i = 0; i < last.motor_rpm.size(); ++i) {
    const double old_rpm = last.motor_rpm[i];
    const double new_rpm = next.motor_rpm[i];
    if (new_rpm != 0 && (old_rpm == 0 || (old_rpm < 0) != (new_rpm < 0))) return true;
  }
  return false;
}
}  // namespace

StreamStepResult next_stream_step(const Motion &previous, const Motion &desired,
    const Config &config, const WheelTargets &last, const WheelValues &actual, double dt) {
  if (!config.stream_enabled) {
    return {{Error::unavailable, "Continuous motion is disabled"}, std::nullopt};
  }
  if (!positive(dt)) {
    return {{Error::invalid_argument, "Invalid stream step duration"}, std::nullopt};
  }
  if (dt > 0.25) {
    return {{Error::timeout, "Stream planning interval exceeds 250 ms"}, std::nullopt};
  }
  const double deceleration = config.drive_deceleration_rpmps.value_or(config.drive_acceleration_rpmps);
  if (!positive(config.steering_rate_limit_radps) || !positive(config.stream_steering_speed_rpm()) ||
      !positive(config.drive_acceleration_rpmps) || !positive(deceleration) ||
      !positive(config.tracking_error_limit_rad) || config.stream_period.count() < 10 ||
      config.stream_period.count() > 250) {
    return {{Error::invalid_argument, "Invalid continuous motion limits"}, std::nullopt};
  }

  const auto path = validate_steering_path(config, actual, last.angle_rad, config.steering_path_verified);
  if (path.error != Error::none) {
    return {path, std::nullopt};
  }
  bool tracking_lag = false;
  for (std::size_t i = 0; i < 4; ++i) {
    if (!std::isfinite(last.motor_rpm[i]) || std::abs(last.motor_rpm[i]) > config.max_drive_motor_rpm) {
      return {{Error::invalid_argument, "Invalid previous drive targets"}, std::nullopt};
    }
    if (std::abs(actual[i] - last.angle_rad[i]) > config.tracking_error_limit_rad) {
      tracking_lag = true;
    }
  }

  Motion limited = desired;
  double scale = 1;
  const auto limit = limit_stream_motion(limited, config, scale);
  if (limit.error != Error::none) return {limit, std::nullopt};
  const auto old_origin = local_velocity(previous, 0, 0);
  const auto new_origin = local_velocity(limited, 0, 0);
  if (!old_origin.value) {
    return {old_origin.result, std::nullopt};
  }
  if (!new_origin.value) {
    return {new_origin.result, std::nullopt};
  }

  Motion from;
  from.velocity.vx_mps = old_origin.value->x_mps;
  from.velocity.vy_mps = old_origin.value->y_mps;
  from.velocity.yaw_rate_radps = previous.velocity.yaw_rate_radps;
  from.reference_x_m = 0;
  from.reference_y_m = 0;

  Motion to;
  to.velocity.vx_mps = new_origin.value->x_mps;
  to.velocity.vy_mps = new_origin.value->y_mps;
  to.velocity.yaw_rate_radps = limited.velocity.yaw_rate_radps;
  to.reference_x_m = 0;
  to.reference_y_m = 0;

  const auto goal = allocate_motion(limited, config, last.angle_rad, config.steering_path_verified);
  if (!goal.value) {
    return {goal.result, std::nullopt};
  }
  // 舵机位置模式与参考轨迹使用同一个上限；较低的现场电机转速也约束插值。
  constexpr double radians_per_revolution = 6.2831853071795864769;
  const double motor_rate = config.stream_steering_speed_rpm() * radians_per_revolution / 60.0;
  const double angle_step = std::min(config.steering_rate_limit_radps, motor_rate) * dt;
  const double rpm_step = config.drive_acceleration_rpmps * dt;
  const double brake_step = deceleration * dt;
  if (!positive(angle_step) || !positive(rpm_step) || !positive(brake_step)) {
    return {{Error::invalid_argument, "Stream increment overflows or underflows"}, std::nullopt};
  }

  // 换向或轮角反馈落后时不边滚边翻轮；执行层在零速后等待四轮实际停稳。
  const bool at_rest = peak_rpm(last) == 0;
  if (!at_rest && (peak_rpm(*goal.value) == 0 || tracking_lag || needs_standstill(last, *goal.value))) {
    return {{}, brake(from, last, brake_step)};
  }

  // 停稳摆轮时，以最大剩余转角决定共同用时。各轮按自己的行程分配角速度。
  if (at_rest) {
    WheelValues remaining{};
    double longest_travel = 0;
    bool aligned = true;
    auto targets = last;
    for (std::size_t i = 0; i < 4; ++i) {
      double change = goal.value->angle_rad[i] - last.angle_rad[i];
      const double lead = last.angle_rad[i] - actual[i];
      if (std::abs(goal.value->angle_rad[i] - actual[i]) > config.tracking_error_limit_rad)
        aligned = false;
      // 单轮反馈超差时，只允许该轮向实测位置收回，不让它拖停其余正常轮。
      if (std::abs(lead) > config.tracking_error_limit_rad) {
        aligned = false;
        change = std::clamp(change, std::min(0., -lead), std::max(0., -lead));
      }
      remaining[i] = change;
      longest_travel = std::max(longest_travel, std::abs(change));
    }
    if (!aligned || longest_travel > angle_step) {
      const double fraction = longest_travel > angle_step ? angle_step / longest_travel : 1.;
      StreamStep step{from, targets, 0};
      for (std::size_t i = 0; i < 4; ++i) {
        // 接近跟随上限时只走实测轮角腾出的余量，避免跨线后整拍停住。
        const double lead = last.angle_rad[i] - actual[i];
        const double margin = config.tracking_error_limit_rad;
        const double advance = remaining[i] * fraction;
        const double lower = std::min(0., -margin - lead), upper = std::max(0., margin - lead);
        const double error = goal.value->angle_rad[i] - actual[i];
        if (goal.value->motor_rpm[i] != 0 && std::abs(error) > margin)
          step.steering_intent[i] = {error > 0 ? 1 : -1, error > 0 ? advance >= upper : advance <= lower};
        auto &angle = step.targets.angle_rad[i];
        angle += std::clamp(advance, lower, upper);
        if (std::abs(angle - last.angle_rad[i]) > angle_step)
          angle = std::nextafter(angle, last.angle_rad[i]);
      }
      return {{}, step};
    }
    const double goal_peak = peak_rpm(*goal.value);
    if (goal_peak > rpm_step) {
      const double fraction = rpm_step / goal_peak;
      targets = *goal.value;
      for (double &rpm : targets.motor_rpm) rpm *= fraction;
      return {{}, StreamStep{blend({}, to, fraction), targets, fraction}};
    }
  }

  if (bounded(last, *goal.value, angle_step, rpm_step)) {
    return {{}, StreamStep{to, *goal.value, 1}};
  }

  // 两端同一轮静止时，插值中它仍是支点。直接在支点分配，避免换算到车心
  // 后的浮点相消产生微小“轮速”，给本应静止的轮子算出任意转角。
  std::optional<std::size_t> pivot;
  for (std::size_t i = 0; i < last.motor_rpm.size(); ++i) {
    if (last.motor_rpm[i] == 0 && goal.value->motor_rpm[i] == 0) {
      pivot = i;
      break;
    }
  }
  double low = 0;
  double high = 1;
  std::optional<StreamStep> best;
  for (int iteration = 0; iteration < 48; ++iteration) {
    const double fraction = (low + high) / 2;
    const auto motion = blend(from, to, fraction);
    Motion allocation_motion = motion;
    if (pivot) {
      const auto &wheel = config.wheels[*pivot];
      allocation_motion.reference_x_m = *wheel.x_m;
      allocation_motion.reference_y_m = *wheel.y_m;
      allocation_motion.velocity.vx_mps = 0;
      allocation_motion.velocity.vy_mps = 0;
    }
    const auto candidate = allocate_motion(allocation_motion, config, last.angle_rad, config.steering_path_verified);
    if (candidate.value && !needs_standstill(last, *candidate.value) &&
        bounded(last, *candidate.value, angle_step, rpm_step)) {
      low = fraction;
      best = StreamStep{motion, *candidate.value, fraction};
    } else {
      high = fraction;
    }
  }
  if (!best || best->fraction < 1e-9) {
    return {{}, brake(from, last, brake_step)};
  }
  return {{}, *best};
}
}  // namespace chassis_sdk
