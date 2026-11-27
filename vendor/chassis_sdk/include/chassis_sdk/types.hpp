#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

namespace chassis_sdk {

using RequestId = std::uint64_t;
using Clock = std::chrono::steady_clock;
using WheelValues = std::array<double, 4>;  // FL, FR, RL, RR.

struct Velocity {
  double vx_mps{};
  double vy_mps{};
  double yaw_rate_radps{};
};

struct Motion {
  Velocity velocity;
  double reference_x_m{};  // Velocity is specified at this body-fixed point.
  double reference_y_m{};
};

enum class Mode { reference, measured, calibration };
enum class Phase { closed, stopping, steering, ready, driving, parked, fault };
enum class StopReason { requested, control_lost };
enum class Progress { unknown, accepted, executing, completed, cancelled, failed, expired };
enum class Error { none, invalid_argument, unavailable, busy, timeout, hardware, fault };

struct Result {
  Error error{Error::none};
  std::string message;
};

struct Receipt {
  RequestId id{};  // Zero means rejected. Acceptance does not mean completion.
  Result result;
};

struct Operation {
  RequestId id{};
  Progress progress{Progress::unknown};
  Result result;
};

struct SteeringFeedback {
  double absolute_deg{};
  double angle_rad{};  // Meaningful only when calibrated is true.
  bool calibrated{};
  bool enabled{};
  std::uint32_t fault{};
  bool valid{};
  Clock::time_point sampled_at{};
};

struct DriveFeedback {
  double motor_rpm{};
  bool enabled{};
  std::uint32_t fault{};
  bool valid{};
  Clock::time_point sampled_at{};
};

struct Capabilities {
  bool reference_poses{};
  bool body_motion{};
  bool velocity_stream{};
};

struct State {
  Phase phase{Phase::closed};
  Mode mode{Mode::reference};
  RequestId active_request{};
  std::array<SteeringFeedback, 4> steering_by_id{};  // IDs 1..4, even before mapping.
  std::vector<DriveFeedback> drive_channels;  // Config controllers, each left then right.
  WheelValues target_angle_rad{};
  WheelValues target_motor_rpm{};
  bool wheel_targets_valid{};
  std::vector<double> commanded_drive_rpm;  // Controller/channel order, actual rounded commands.
  bool drive_targets_valid{};
  bool reached{};
  bool stopped{};
  Capabilities capabilities;
  Result fault;
};

// Commissioning commands use explicit motor units and the same coordinator.
enum class ReferencePose { rotate, lateral, crab_forward, turn, park, forward, crab_reverse };
struct BeginCalibration { bool safe_path_confirmed{}; };
struct EnableSteering { double motor_rpm{20.0}; };
struct DisableSteering {};
struct SetSteeringSpeed { double motor_rpm{20.0}; };
struct SetReferenceAngles { WheelValues offset_deg_by_id{}; };
struct SetMotorPosition { unsigned id{}; double absolute_deg{}; };
struct JogMotor { unsigned id{}; double delta_deg{}; };
struct CaptureZero { bool forward_reference_confirmed{}; };
struct DriveChannelTarget { unsigned controller{}; unsigned channel{}; int motor_rpm{}; };
struct BenchDrive {
  std::vector<DriveChannelTarget> targets;
  bool wheels_lifted_confirmed{};
};
using ServiceCommand = std::variant<ReferencePose, EnableSteering, DisableSteering,
                                    SetSteeringSpeed, SetReferenceAngles,
                                    SetMotorPosition, JogMotor, CaptureZero, BenchDrive, BeginCalibration>;

}  // namespace chassis_sdk
