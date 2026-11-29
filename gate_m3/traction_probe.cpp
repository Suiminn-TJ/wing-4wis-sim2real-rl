// Calibration-only world plugin. Never loaded by the paired evaluation worlds.
#include <gazebo/common/Plugin.hh>
#include <gazebo/common/Events.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/physics/SurfaceParams.hh>
#include <fstream>
#include <array>
#include <iomanip>

namespace gazebo {
class GateTractionProbe : public WorldPlugin {
  physics::WorldPtr world;
  physics::LinkPtr base;
  event::ConnectionPtr connection;
  std::ofstream log;
  double start = -1;
  std::array<physics::JointPtr, 4> steer;
public:
  void Load(physics::WorldPtr w, sdf::ElementPtr spec) override {
    world = w;
    log.open(spec->Get<std::string>("trace"));
    log << "t,fy_n,x,y,z,vx,vy,vz,roll,pitch,yaw,fl_angle,fr_angle,rl_angle,rr_angle,fl_rate,fr_rate,rl_rate,rr_rate\n" << std::setprecision(15);
    connection = event::Events::ConnectWorldUpdateBegin([this](const common::UpdateInfo &info) {
      if (!base) {
        auto robot = world->ModelByName("robot1");
        if (!robot) return;
        base = robot->GetLink("base_link");
        size_t i = 0;
        for (auto wheel : {"fl", "fr", "rl", "rr"})
          steer[i++] = robot->GetJoint(std::string(wheel) + "_steer_joint");
      }
      const auto pose = base->WorldPose();
      // The probe is active only on the independent flat calibration pad.
      if (pose.Pos().X() < 235 || pose.Pos().X() > 245) return;
      const double now = info.simTime.Double();
      if (start < 0) start = now;
      const double elapsed = now - start;
      if (elapsed > 8.) return;
      // Low tow point limits roll load transfer during the lateral skid.
      // Mass weighting preserves the total force and fore/aft balance.
      const double acceleration = elapsed >= 2. && elapsed < 2.25 ? 13.5 : 0.;
      double total = 0.;
      double mass = 0.;
      ignition::math::Vector3d momentum;
      for (const auto &link : base->GetModel()->GetLinks()) {
        const double m = link->GetInertial()->Mass();
        mass += m;
        momentum += m * link->WorldCoGLinearVel();
        const double force = m * acceleration;
        if (force > 0) {
          auto tow = link->WorldCoGPose().Pos();
          const double pad_z = 1.;
          tow.Z() = (tow.Z() + pad_z) / 2.;
          link->AddForceAtWorldPosition(ignition::math::Vector3d(0, force, 0), tow);
        }
        total += force;
      }
      const auto v = momentum / mass;
      log << elapsed << ',' << total << ',' << pose.Pos().X() << ',' << pose.Pos().Y()
          << ',' << pose.Pos().Z() << ',' << v.X() << ',' << v.Y() << ',' << v.Z()
          << ',' << pose.Rot().Roll() << ',' << pose.Rot().Pitch() << ',' << pose.Rot().Yaw();
      for (const auto &joint : steer) log << ',' << joint->Position(0);
      for (const auto &joint : steer) log << ',' << joint->GetVelocity(0);
      log << '\n';
      if (info.simTime.nsec % 100000000 == 0) log.flush();
    });
  }
};
GZ_REGISTER_WORLD_PLUGIN(GateTractionProbe)
}
