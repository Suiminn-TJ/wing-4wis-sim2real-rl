#pragma once

#include "chassis_sdk/stream.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace wing_nav_chassis_sim {
namespace sdk = chassis_sdk;

// 只复用 SDK 的运动学和参考轨迹；本类没有 CAN、厂家库或真实底盘实例。
class ChassisSimControl {
public:
  explicit ChassisSimControl(sdk::Config config, double max_yaw_radps)
      : config_(std::move(config)), max_yaw_radps_(max_yaw_radps) {}

  void reset(const sdk::WheelValues &angles) {
    targets_ = {};
    targets_.angle_rad = angles;
    motion_ = {};
    stationary_since_ = -1.;
    progress_ = {};
    last_sample_ = -1.;
  }

  // The release SDK starts a discrete HALT from the four sampled motor RPMs.
  // The existing stream brake then scales them together using the YAML deceleration.
  void begin_measured_halt(const sdk::WheelValues &angles, const sdk::WheelValues &rpm) {
    reset(angles);
    targets_.motor_rpm = rpm;
    for (double &v : targets_.motor_rpm)
      v = std::clamp(v, -config_.max_drive_motor_rpm, config_.max_drive_motor_rpm);
  }

  sdk::Result update(sdk::Motion desired, const sdk::WheelValues &angles,
                     const sdk::WheelValues &wheel_rpm, double dt, double sample_time) {
    if (!std::isfinite(dt) || dt <= 0 || dt > 0.25 || !std::isfinite(sample_time) || sample_time < last_sample_)
      return stop_with_error("Invalid simulation control interval");
    for (double value : {desired.velocity.vx_mps, desired.velocity.vy_mps,
                         desired.velocity.yaw_rate_radps}) {
      if (!std::isfinite(value)) return stop_with_error("Non-finite velocity command");
    }
    bool stationary = true;
    for (std::size_t index = 0; index < 4; ++index) {
      if (!std::isfinite(angles[index]) || !std::isfinite(wheel_rpm[index]))
        return stop_with_error("Non-finite simulated joint feedback");
      stationary = stationary && std::abs(wheel_rpm[index]) <= 0.5;
    }
    const auto path = sdk::validate_steering_path(config_, angles, targets_.angle_rad, true);
    if (path.error != sdk::Error::none) {
      stop_with_error(path.message);
      return path;
    }
    // Only consecutive physical samples witness a standstill. A duplicate
    // timestamp cannot buy another planning tick or advance a wheel reference.
    if (!stationary) stationary_since_ = -1.;
    if (sample_time == last_sample_) return {};
    const double period = config_.stream_period.count() / 1000.;
    if (stationary && (stationary_since_ < 0. || sample_time - last_sample_ > period + 1e-9))
      stationary_since_ = sample_time;

    // 偏航限幅与 SDK 的四轮同比限速一样保持 vx/vy/wz 比例。
    const double yaw = std::abs(desired.velocity.yaw_rate_radps);
    if (yaw > max_yaw_radps_) {
      const double scale = max_yaw_radps_ / yaw;
      desired.velocity.vx_mps *= scale;
      desired.velocity.vy_mps *= scale;
      desired.velocity.yaw_rate_radps *= scale;
    }

    // 零牵引之后必须取得真实关节停稳反馈，才允许摆轮或重新牵引。
    const bool at_rest = std::all_of(targets_.motor_rpm.begin(), targets_.motor_rpm.end(),
                                   [](double rpm) { return rpm == 0; });
    last_sample_ = sample_time;
    if (at_rest && (stationary_since_ < 0. || sample_time - stationary_since_ < 0.2 - 1e-9)) {
      progress_ = {};
      return {};
    }
    // The released SDK samples before planning. A withdrawn/reversed goal at
    // the timeout boundary must not fault on the superseded request.
    const double timeout = config_.steering_tracking_timeout.count() / 1000.;
    for (std::size_t i = 0; i < progress_.size(); ++i) {
      auto &wheel = progress_[i];
      if (!wheel.direction) continue;
      const double directed = wheel.direction * angles[i];
      if (wheel.progress_at < 0. || directed - wheel.best > .001) {
        wheel.best = directed;
        wheel.progress_at = sample_time;
      } else if (sample_time - wheel.progress_at >= timeout - 1e-9) {
        if (goal_ahead(desired, i, wheel.direction, angles[i])) {
          targets_.motor_rpm = {};
          motion_ = {};
          return {sdk::Error::hardware, "Stationary steering stalled; old stream target discarded. Wheel " + std::to_string(i)};
        }
        wheel = {};
      }
    }

    const auto step = sdk::next_stream_step(motion_, desired, config_, targets_, angles, dt);
    if (!step.value) {
      stop_with_error(step.result.message);
      return step.result;
    }
    targets_ = step.value->targets;
    // Confirm a new stop from measurements obtained after the first zero write.
    if (!at_rest && std::all_of(targets_.motor_rpm.begin(), targets_.motor_rpm.end(),
                                [](double rpm) { return rpm == 0.; }))
      stationary_since_ = -1.;
    motion_ = step.value->motion;
    for (std::size_t i = 0; i < progress_.size(); ++i) {
      auto &wheel = progress_[i];
      const auto &intent = step.value->steering_intent[i];
      if (intent.direction != wheel.direction) {
        wheel.direction = intent.limited ? intent.direction : 0;
        wheel.best = wheel.direction * angles[i];
        wheel.progress_at = -1.;
      }
    }
    return {};
  }

  const sdk::WheelTargets &targets() const { return targets_; }

private:
  struct WheelProgress {
    int direction = 0;
    double best = 0., progress_at = -1.;
  };
  bool goal_ahead(const sdk::Motion &desired, std::size_t i, int direction, double actual) const {
    const auto goal = sdk::allocate_motion(desired, config_, targets_.angle_rad, config_.steering_path_verified);
    return goal.value && goal.value->motor_rpm[i] != 0. &&
           direction * (goal.value->angle_rad[i] - actual) > config_.tracking_error_limit_rad;
  }
  sdk::Result stop_with_error(const std::string &message) {
    targets_.motor_rpm = {};
    motion_ = {};
    stationary_since_ = -1.;
    return {sdk::Error::invalid_argument, message};
  }

  sdk::Config config_;
  double max_yaw_radps_;
  sdk::Motion motion_;
  sdk::WheelTargets targets_;
  double stationary_since_ = -1.;
  std::array<WheelProgress,4> progress_{};
  double last_sample_ = -1.;
};
}  // namespace wing_nav_chassis_sim
