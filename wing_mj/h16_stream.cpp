// MuJoCo binding to the archived Gazebo controller and SDK stream.
#include "chassis_sim_control.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>

using wing_nav_chassis_sim::ChassisSimControl;
namespace sdk = chassis_sdk;
using Wheels = sdk::WheelValues;
static Wheels wheels(const double *values) {
    Wheels result;
    std::copy_n(values, 4, result.begin());
    return result;
}

extern "C" {
void *wing_stream_create(const double *p) {
    sdk::Config c{};
    c.stream_enabled = c.steering_path_verified = true;
    c.stream_period = std::chrono::milliseconds(20);
    c.stream_steering_motor_rpm = p[0];
    c.steering_rate_limit_radps = p[0] * 2 * std::acos(-1.) / 60;
    c.drive_acceleration_rpmps = p[1];
    c.drive_deceleration_rpmps = p[2];
    c.tracking_error_limit_rad = p[3];
    c.max_drive_motor_rpm = p[4];
    c.max_linear_mps = p[5];
    c.steering_tracking_timeout = std::chrono::milliseconds(static_cast<int64_t>(p[7]));
    for (std::size_t i = 0; i < 4; ++i) {
        auto &w = c.wheels[i];
        const auto *x = p + 8 + i*6;
        w.x_m=x[0]; w.y_m=x[1]; w.radius_m=x[2]; w.motor_per_wheel_ratio=x[3];
        w.steering_range = {x[4], x[5]};
    }
    return new ChassisSimControl(std::move(c), p[6]);
}
void wing_stream_destroy(void *raw) { delete static_cast<ChassisSimControl *>(raw); }
void wing_stream_reset(void *raw, const double *angles, const double *rpm, int halt) {
    auto &stream = *static_cast<ChassisSimControl *>(raw);
    if (halt) stream.begin_measured_halt(wheels(angles),wheels(rpm));
    else stream.reset(wheels(angles));
}
int wing_stream_step(void *raw, const double *motion, const double *angles,
                     const double *rpm, double now, double *steer, double *drive) {
    auto &stream = *static_cast<ChassisSimControl *>(raw);
    sdk::Motion goal{};
    goal.velocity = {motion[0],motion[1],motion[2]};
    goal.reference_x_m = motion[3];
    goal.reference_y_m = motion[4];
    auto result = stream.update(goal, wheels(angles), wheels(rpm), .020, now);
    std::copy_n(stream.targets().angle_rad.begin(),4,steer);
    std::copy_n(stream.targets().motor_rpm.begin(),4,drive);
    return static_cast<int>(result.error);
}
}
