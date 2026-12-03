// Exercise the shared controller at the SDK reference boundary.
#include "chassis_sim_control.hpp"
#include "gate_interlock.hpp"
#include <iostream>

using wing_nav_chassis_sim::ChassisSimControl;
namespace sdk = chassis_sdk;

int main() {
  sdk::Config cfg;
  cfg.stream_period = std::chrono::milliseconds(20);
  cfg.stream_enabled = cfg.steering_path_verified = true;
  cfg.stream_steering_motor_rpm = 25.;
  cfg.steering_rate_limit_radps = 25. * std::acos(-1.) / 30.;
  cfg.drive_deceleration_rpmps = 180.;
  cfg.drive_acceleration_rpmps = 125.;
  cfg.max_drive_motor_rpm = 450.;
  cfg.max_linear_mps = 2.52;
  for (std::size_t i = 0; i < 4; ++i) {
    auto &wheel = cfg.wheels[i];
    wheel.x_m = i < 2 ? .185 : -.185;
    wheel.y_m = i % 2 ? -.13 : .13;
    wheel.radius_m = .0535;
    wheel.motor_per_wheel_ratio = 1.;
  }

  ChassisSimControl plant(cfg, std::acos(-1.));
  const sdk::Motion forward{{.12, 0., 0.}, 0., 0.};
  for (int copy = 0; copy < 12; ++copy) {
    const auto r = plant.update(forward, {}, {}, .02, .08);
    if (r.error != sdk::Error::none) return 1;
    if (plant.targets().motor_rpm != sdk::WheelValues{}) {
      std::cerr << "Traction on copy " << copy + 1 << " of one stationary sample at 80 ms\n";
      return 2;
    }
  }
  // A new train of physical samples must still release a feasible forward goal.
  for (int tick = 1; tick <= 15; ++tick)
    if (plant.update(forward, {}, {}, .02, .08 + .02 * tick).error != sdk::Error::none) return 3;
  if (plant.targets().motor_rpm[0] <= 0.) return 4;

  // A new lateral request arrives while the old wheels are still coasting.
  // Replay 80 ms of measured movement and drop one sample in the fresh dwell.
  sdk::WheelValues coasting;
  coasting.fill(6.);
  plant.begin_measured_halt({}, coasting);
  const sdk::Motion lateral{{0., .12, 0.}, 0., 0.};
  sdk::WheelValues angles{};
  bool turned = false;
  for (int tick = 1; tick <= 25; ++tick) {
    if (tick == 8) continue;
    const auto rpm = tick <= 4 ? coasting : sdk::WheelValues{};
    const auto r = plant.update(lateral, angles, rpm, .02, tick*.02);
    if (r.error != sdk::Error::none) return 5;
    for (std::size_t i = 0; i < angles.size(); ++i) {
      const double next = plant.targets().angle_rad[i];
      if (std::abs(next-angles[i]) > cfg.steering_rate_limit_radps*.02 + 1e-10) return 6;
      if (tick < 19 && next != 0.) return 7;
      if (tick > 2 && plant.targets().motor_rpm[i] != 0.) return 8;
      turned |= next != 0.;
      angles[i] = next;
    }
  }
  wing_nav_chassis_sim::GateInterlock brake;
  const auto stop = (std::uint64_t{9} << 32) + 1;
  if (!brake.begin('S', 9, stop)) return 10;
  if (brake.observe(1., true, true, true)) return 11;
  if (brake.observe(1.2, true, true, true) || brake.can_claim(9, stop+1)) {
    std::cerr << "Two isolated samples 200 ms apart discharged the active stop ticket\n";
    return 12;
  }
  for (int tick = 1; tick <= 10; ++tick)
    if (brake.observe(1.2 + tick*.02, true, true, true) != (tick == 10)) return 13;
  if (!turned) return 9;

  // A loaded wheel can remain at measured zero while its drive target is positive.
  plant.reset({});
  const sdk::Motion reverse{{-.12, 0., 0.}, 0., 0.};
  for (int tick = 0; tick <= 10; ++tick) {
    if (plant.update(tick == 10 ? forward : sdk::Motion{}, {}, {}, .02, tick * .02).error != sdk::Error::none)
      return 14;
  }
  if (plant.targets().motor_rpm[0] <= 0.) return 15;
  if (plant.update({}, {}, {}, .02, .22).error != sdk::Error::none ||
      plant.targets().motor_rpm != sdk::WheelValues{}) return 16;
  // First fresh post-write sample at .24 s, so reverse can only start at .44 s.
  for (int tick = 12; tick <= 22; ++tick) {
    if (plant.update(reverse, {}, {}, .02, tick * .02).error != sdk::Error::none) return 17;
    if (tick < 22 && plant.targets().motor_rpm != sdk::WheelValues{}) return 18;
  }
  return plant.targets().motor_rpm[0] < 0. ? 0 : 19;
}
