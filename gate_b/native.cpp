// C ABI for the same frozen wheel allocation used by the Gazebo control plugin.
#include "chassis_sdk/kinematics.hpp"
#include <algorithm>
#include <array>
#include <cmath>

extern "C" int gate_allocate(const double *geometry, const double *motion,
                             const double *actual, double *angles, double *rpm) {
  chassis_sdk::Config config;
  for (int i=0;i<4;++i) {
    auto &wheel=config.wheels[i];
    wheel.x_m=geometry[7*i]; wheel.y_m=geometry[7*i+1];
    wheel.radius_m=geometry[7*i+2]; wheel.motor_per_wheel_ratio=geometry[7*i+3];
    wheel.steering_range={geometry[7*i+4],geometry[7*i+5]};
    wheel.drive_sign=static_cast<int>(geometry[7*i+6]);
  }
  config.max_linear_mps=geometry[28];
  config.max_drive_motor_rpm=geometry[29];
  chassis_sdk::WheelValues measured;
  std::copy_n(actual,4,measured.begin());
  chassis_sdk::Motion request{{motion[0],motion[1],motion[2]},motion[3],motion[4]};
  const auto result=chassis_sdk::allocate_motion(request,config,measured,true);
  if (!result.value) return static_cast<int>(result.result.error);
  std::copy_n(result.value->angle_rad.begin(),4,angles);
  std::copy_n(result.value->motor_rpm.begin(),4,rpm);
  return 0;
}
