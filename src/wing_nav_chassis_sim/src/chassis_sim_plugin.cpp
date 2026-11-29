#include "chassis_sim_control.hpp"
#include "gate_profile.hpp"
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <gazebo/physics/SurfaceParams.hh>

#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <tf2_ros/transform_broadcaster.h>

#include <array>
#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace wing_nav_chassis_sim {
namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double control_period = 0.02;
constexpr double steering_gain = 200.0;
const std::array<std::string, 4> wheel_names{"fl", "fr", "rl", "rr"};

double positive(sdf::ElementPtr sdf, const std::string &name, double fallback) {
  const double value = sdf->Get<double>(name, fallback).first;
  if (!std::isfinite(value) || value <= 0)
    throw std::invalid_argument(name + " must be finite and positive");
  return value;
}

bool planar_command(const geometry_msgs::msg::Twist &message) {
  return std::isfinite(message.linear.x) && std::isfinite(message.linear.y) &&
         std::isfinite(message.angular.z) && message.linear.z == 0 &&
         message.angular.x == 0 && message.angular.y == 0;
}
}  // namespace

class ChassisSimPlugin : public gazebo::ModelPlugin {
public:
  ~ChassisSimPlugin() override {
    update_connection_.reset();
    pause_connection_.reset();
    command_subscription_.reset();
  }

  void Load(gazebo::physics::ModelPtr model, sdf::ElementPtr sdf) override {
    model_ = model;
    node_ = gazebo_ros::Node::Get(sdf);
    try {
      load_config(sdf);
      base_link_ = model_->GetLink(sdf->Get<std::string>("base_link", "base_link").first);
      if (!base_link_) throw std::invalid_argument("base_link was not found");
      for (std::size_t index = 0; index < 4; ++index) {
        steering_[index] = model_->GetJoint(wheel_names[index] + "_steer_joint");
        wheels_[index] = model_->GetJoint(wheel_names[index] + "_wheel_joint");
        if (!steering_[index] || !wheels_[index])
          throw std::invalid_argument("Missing steering/wheel joint for " + wheel_names[index]);
      }
      if (const char *audit = std::getenv("WING_M3_WHEEL_READBACK")) {
        std::ofstream report(audit);
        report << "wheel,mu,mu2,physical_rpm,sdk_reference_rpm\n" << std::setprecision(17);
        for (const auto &name : wheel_names) {
          const auto link = model_->GetLink(name + "_wheel_link");
          const auto contact = link->GetCollisions().at(0)->GetSurface()->FrictionPyramid();
          if (!contact) throw std::runtime_error("missing ODE wheel friction");
          report << name << ',' << contact->MuPrimary() << ',' << contact->MuSecondary() << ','
                 << physical_steering_rate_ * 60 / (2 * pi) << ','
                 << config_.stream_steering_motor_rpm.value() << '\n';
        }
        if (!report.good()) throw std::runtime_error("could not record ODE wheel parameters");
      }
      control_ = std::make_unique<ChassisSimControl>(config_, max_yaw_radps_);
      odom_publisher_ = node_->create_publisher<nav_msgs::msg::Odometry>("odom", 10);
      joint_publisher_ = node_->create_publisher<sensor_msgs::msg::JointState>("joint_states", 10);
      transform_publisher_ = std::make_unique<tf2_ros::TransformBroadcaster>(node_);
      if (const char *path = std::getenv("WING_H16_SOCKET")) {
        gate_ = std::make_unique<GateProfile>(path, model_, base_link_, steering_, wheels_);
        pause_connection_ = gazebo::event::Events::ConnectPause([this](bool paused) {
          if (paused) gate_paused_.store(true);
        });
      } else command_subscription_ = node_->create_subscription<geometry_msgs::msg::Twist>(
          "cmd_vel", rclcpp::QoS(1),
          [this](geometry_msgs::msg::Twist::ConstSharedPtr message) { receive_command(*message); });
      Reset();
      update_connection_ = gazebo::event::Events::ConnectWorldUpdateBegin(
          std::bind(&ChassisSimPlugin::update, this, std::placeholders::_1));
      RCLCPP_INFO(node_->get_logger(), "Four-steer simulation: %s -> %s; truth odometry, no hardware SDK",
                  (gate_ ? "gate/private" : command_subscription_->get_topic_name()), odom_publisher_->get_topic_name());
    } catch (const std::exception &error) {
      RCLCPP_ERROR(node_->get_logger(), "Chassis simulation plugin disabled: %s", error.what());
    }
  }

  void Reset() override {
    if (!control_) return;
    const double now = model_->GetWorld()->SimTime().Double();
    last_update_ = now;
    last_physics_time_ = now;
    simulation_time_.store(now);
    sdk::WheelValues angles{};
    for (std::size_t index = 0; index < 4; ++index) angles[index] = steering_[index]->Position(0);
    control_->reset(angles);
    // In the leased profile neither a pause nor a clock reset clears a latched
    // stop or stall; only a health-checked maintenance ticket may clear it.
    if (gate_) gate_->invalidate();
    else faulted_ = false;
    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      command_ = {};
      have_command_ = false;
    }
    stop_joints();
  }

private:
  // 参数全部是仿真逻辑单位；不加载实车配置、零位或电气正负号。
  void load_config(sdf::ElementPtr sdf) {
    odom_frame_ = sdf->Get<std::string>("odom_frame", "robot1/odom").first;
    base_frame_ = sdf->Get<std::string>("base_frame", "robot1/base_link").first;
    const double half_length = positive(sdf, "half_length", 0.185);
    const double half_width = positive(sdf, "half_width", 0.130);
    const double radius = positive(sdf, "wheel_radius", 0.0535);
    const double minimum = sdf->Get<double>("steering_min", -100 * pi / 180).first;
    const double maximum = sdf->Get<double>("steering_max", 100 * pi / 180).first;
    if (!std::isfinite(minimum) || !std::isfinite(maximum) || minimum >= 0 || maximum <= 0 ||
        minimum < -100 * pi / 180 || maximum > 100 * pi / 180)
      throw std::invalid_argument("Steering interval must contain zero and stay within +/-100 degrees");
    config_.stream_enabled = true;
    config_.steering_path_verified = true;
    config_.stream_period = std::chrono::milliseconds(20);
    config_.steering_rate_limit_radps = positive(sdf, "steering_rate", 50 * 2 * pi / 60);
    // Limit only the physical ODE motor. The SDK stream retains its nominal reference ramp.
    physical_steering_rate_ = positive(sdf, "physical_steering_rpm",
        config_.steering_rate_limit_radps * 60 / (2 * pi)) * (2 * pi / 60);
    config_.stream_steering_motor_rpm = config_.steering_rate_limit_radps * 60 / (2 * pi);
    config_.max_drive_motor_rpm = positive(sdf, "max_wheel_rpm", 450);
    config_.drive_acceleration_rpmps = positive(sdf, "drive_acceleration_rpmps", 125);
    config_.drive_deceleration_rpmps = positive(sdf, "drive_deceleration_rpmps", 180);
    config_.max_linear_mps = positive(sdf, "max_linear_mps", 2.52);
    config_.tracking_error_limit_rad = std::getenv("WING_H16_SOCKET")
        ? positive(sdf, "tracking_error_limit_rad", 0.15) : 0.03;
    max_yaw_radps_ = positive(sdf, "max_yaw_radps", pi);
    command_timeout_ = positive(sdf, "command_timeout", 1.0);
    steering_torque_ = positive(sdf, "steering_torque", 5);
    drive_torque_ = positive(sdf, "drive_torque", 2.0);
    for (std::size_t index = 0; index < 4; ++index) {
      auto &wheel = config_.wheels[index];
      wheel.x_m = index < 2 ? half_length : -half_length;
      wheel.y_m = index % 2 == 0 ? half_width : -half_width;
      wheel.radius_m = radius;
      wheel.motor_per_wheel_ratio = 1;
      wheel.steering_range = {minimum, maximum};
    }
  }

  void receive_command(const geometry_msgs::msg::Twist &message) {
    const bool valid = planar_command(message);
    std::lock_guard<std::mutex> lock(command_mutex_);
    command_ = {};
    if (valid) {
      command_.velocity = {message.linear.x, message.linear.y, message.angular.z};
    } else {
      RCLCPP_WARN(node_->get_logger(), "Invalid planar cmd_vel; clearing motion target");
    }
    command_sim_time_ = simulation_time_.load();
    command_wall_time_ = std::chrono::steady_clock::now();
    have_command_ = valid;
  }

  // Gazebo 时间和墙钟均检查；暂停后恢复不能重新执行暂停前的旧非零目标。
  sdk::Motion current_command(double now) {
    std::lock_guard<std::mutex> lock(command_mutex_);
    const double wall_age = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - command_wall_time_).count();
    if (!have_command_ || now < command_sim_time_ || now - command_sim_time_ > command_timeout_ ||
        wall_age > command_timeout_) {
      command_ = {};
      have_command_ = false;
    }
    return command_;
  }

  void stop_joints() {
    for (std::size_t index = 0; index < 4; ++index) {
      steering_[index]->SetParam("fmax", 0, steering_torque_);
      steering_[index]->SetParam("vel", 0, 0.0);
      wheels_[index]->SetParam("fmax", 0, drive_torque_);
      wheels_[index]->SetParam("vel", 0, 0.0);
    }
  }

  void update(const gazebo::common::UpdateInfo &info) {
    const double now = info.simTime.Double();
    simulation_time_.store(now);
    if ((gate_ && gate_paused_.exchange(false)) || now < last_update_) {
      Reset();
      return;
    }
    const double physics_dt = now - last_physics_time_;
    if (physics_dt <= 0) return;
    last_physics_time_ = now;
    if (gate_) gate_->sample_contacts();
    const double elapsed = now - last_update_;
    if (elapsed + 1e-9 < control_period) {
      apply_actuators(physics_dt);
      return;
    }
    last_update_ = now;
    sdk::WheelValues angles{}, wheel_rpm{};
    for (std::size_t index = 0; index < 4; ++index) {
      angles[index] = steering_[index]->Position(0);
      wheel_rpm[index] = wheels_[index]->GetVelocity(0) * 60 / (2 * pi);
    }
    if (gate_) gate_->tick(now, angles, wheel_rpm, faulted_, *control_);
    if (!faulted_ && !(gate_ && (gate_->discrete() || gate_->did_reset()))) {
      // 慢周期不补步、不扩大一拍的参考变化；实际停稳时间也只累计这一拍。
      const auto result = control_->update(gate_ ? gate_->desired() : current_command(now), angles, wheel_rpm,
                                          std::min(elapsed, control_period), now);
      if (result.error != sdk::Error::none) {
        faulted_ = true;
        RCLCPP_ERROR(node_->get_logger(), "Simulation control stopped: %s",
                     result.message.c_str());
      }
    }
    apply_actuators(physics_dt);
    publish_state(info.simTime);
  }

  // 关节伺服随物理步更新；20 ms 规划周期不降低位置保持环的刷新率。
  void apply_actuators(double physics_dt) {
    if (faulted_) {
      stop_joints();
      return;
    }
    auto targets = control_->targets();
    double rate_cap = std::min(physical_steering_rate_, config_.steering_rate_limit_radps);
    if (gate_ && gate_->discrete()) {
      targets.angle_rad = gate_->goal();
      targets.motor_rpm = {};
      rate_cap = std::min(rate_cap, 0.5);
    }
    for (std::size_t index = 0; index < 4; ++index) {
      const double error = targets.angle_rad[index] - steering_[index]->Position(0);
      if (!std::isfinite(error)) {
        faulted_ = true;
        stop_joints();
        RCLCPP_ERROR(node_->get_logger(), "Non-finite steering feedback");
        return;
      }
      const double rate_limit = std::min(rate_cap, std::abs(error) / physics_dt);
      const double rate = std::clamp(steering_gain * error, -rate_limit, rate_limit);
      // ODE 有限力矩关节电机驱动物理模型；不设置车体位姿或速度。
      steering_[index]->SetParam("fmax", 0, steering_torque_);
      steering_[index]->SetParam("vel", 0, rate);
      wheels_[index]->SetParam("fmax", 0, drive_torque_);
      wheels_[index]->SetParam("vel", 0, targets.motor_rpm[index] * (2 * pi / 60));
    }
  }

  // 位姿保留 Gazebo 世界坐标，出生偏置只由 spawn 设置一次；速度表达在车体坐标系。
  void publish_state(const gazebo::common::Time &now) {
    nav_msgs::msg::Odometry odom;
    odom.header.stamp.sec = now.sec;
    odom.header.stamp.nanosec = now.nsec;
    odom.header.frame_id = odom_frame_;
    odom.child_frame_id = base_frame_;
    const auto pose = base_link_->WorldPose();
    odom.pose.pose.position.x = pose.Pos().X();
    odom.pose.pose.position.y = pose.Pos().Y();
    odom.pose.pose.position.z = pose.Pos().Z();
    odom.pose.pose.orientation.x = pose.Rot().X();
    odom.pose.pose.orientation.y = pose.Rot().Y();
    odom.pose.pose.orientation.z = pose.Rot().Z();
    odom.pose.pose.orientation.w = pose.Rot().W();
    const auto linear = pose.Rot().RotateVectorReverse(base_link_->WorldLinearVel());
    const auto angular = pose.Rot().RotateVectorReverse(base_link_->WorldAngularVel());
    odom.twist.twist.linear.x = linear.X();
    odom.twist.twist.linear.y = linear.Y();
    odom.twist.twist.linear.z = linear.Z();
    odom.twist.twist.angular.x = angular.X();
    odom.twist.twist.angular.y = angular.Y();
    odom.twist.twist.angular.z = angular.Z();
    odom_publisher_->publish(odom);

    geometry_msgs::msg::TransformStamped transform;
    transform.header = odom.header;
    transform.child_frame_id = base_frame_;
    transform.transform.translation.x = pose.Pos().X();
    transform.transform.translation.y = pose.Pos().Y();
    transform.transform.translation.z = pose.Pos().Z();
    transform.transform.rotation = odom.pose.pose.orientation;
    transform_publisher_->sendTransform(transform);

    sensor_msgs::msg::JointState joints;
    joints.header = odom.header;
    for (std::size_t index = 0; index < 4; ++index) {
      joints.name.push_back(wheel_names[index] + "_steer_joint");
      joints.position.push_back(steering_[index]->Position(0));
      joints.velocity.push_back(steering_[index]->GetVelocity(0));
      joints.name.push_back(wheel_names[index] + "_wheel_joint");
      joints.position.push_back(wheels_[index]->Position(0));
      joints.velocity.push_back(wheels_[index]->GetVelocity(0));
    }
    joint_publisher_->publish(joints);
  }

  gazebo::physics::ModelPtr model_;
  gazebo::physics::LinkPtr base_link_;
  std::array<gazebo::physics::JointPtr, 4> steering_, wheels_;
  gazebo::event::ConnectionPtr update_connection_, pause_connection_;
  std::unique_ptr<GateProfile> gate_;
  std::atomic<bool> gate_paused_{false};
  gazebo_ros::Node::SharedPtr node_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr command_subscription_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_publisher_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> transform_publisher_;
  std::unique_ptr<ChassisSimControl> control_;
  sdk::Config config_;
  std::string odom_frame_, base_frame_;
  double max_yaw_radps_ = pi;
  double command_timeout_ = 1.0;
  double physical_steering_rate_ = 0;
  double steering_torque_ = 5;
  double drive_torque_ = 2.0;
  double last_update_ = 0;
  double last_physics_time_ = 0;
  bool faulted_ = false;
  std::mutex command_mutex_;
  std::atomic<double> simulation_time_{0};
  sdk::Motion command_;
  double command_sim_time_ = 0;
  std::chrono::steady_clock::time_point command_wall_time_{};
  bool have_command_ = false;
};

GZ_REGISTER_MODEL_PLUGIN(ChassisSimPlugin)
}  // namespace wing_nav_chassis_sim
