// Read-only post-ODE wheel measurements for the independent simulation bench.
#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/Contact.hh>
#include <gazebo/physics/ContactManager.hh>
#include <gazebo/physics/physics.hh>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>

namespace gazebo {
using Vec = ignition::math::Vector3d;
struct ContactSum {
  unsigned count = 0;
  double normal = 0, tangent = 0, spin_moment = 0, slip = 0;
  Vec weighted_point;
};
class V2WheelMeter : public WorldPlugin {
  physics::WorldPtr world;
  physics::ContactManager *manager = nullptr;
  event::ConnectionPtr connection;
  std::ofstream output;
  std::array<physics::JointPtr,4> spin, steer;
  std::array<physics::LinkPtr,4> links;
  std::array<std::string,4> names{"fl","fr","rl","rr"};
  void sample() {
    if (!links[0]) {
      auto robot = world->ModelByName("robot1");
      if (!robot) return;
      for (int w=0; w<4; ++w) {
        spin[w]=robot->GetJoint(names[w]+"_wheel_joint");
        steer[w]=robot->GetJoint(names[w]+"_steer_joint");
        links[w]=robot->GetLink(names[w]+"_wheel_link");
        if (!spin[w] || !steer[w] || !links[w]) throw std::runtime_error("wheel telemetry joint missing");
        spin[w]->SetProvideFeedback(true);
      }
    }
    std::array<ContactSum,4> sums{};
    for (unsigned i=0; i<manager->GetContactCount(); ++i) {
      auto *c=manager->GetContact(i);
      for (int w=0; w<4; ++w) {
        bool is_first=c->collision1->GetLink()==links[w];
        if (!is_first && c->collision2->GetLink()!=links[w]) continue;
        for (int k=0; k<c->count; ++k) {
          const auto &wr=c->wrench[k];
          // ODEPhysics::UpdatePhysics stores both wrenches in each
          // respective link frame (Gazebo 11), while positions and normals
          // use world coordinates. Convert before projecting onto either.
          auto link_rotation=links[w]->WorldPose().Rot();
          Vec force=link_rotation.RotateVector(is_first ? wr.body1Force : wr.body2Force);
          Vec moment=link_rotation.RotateVector(is_first ? wr.body1Torque : wr.body2Torque);
          Vec n=c->normals[k].Normalized();
          Vec r=c->positions[k]-links[w]->WorldCoGPose().Pos();
          Vec velocity=links[w]->WorldCoGLinearVel()+links[w]->WorldAngularVel().Cross(r);
          double fn=std::abs(force.Dot(n));
          auto &s=sums[w];
          ++s.count;
          s.normal+=fn;
          s.tangent+=(force-n*force.Dot(n)).Length();
          s.spin_moment+=moment.Dot(spin[w]->GlobalAxis(0));
          s.slip+=fn*(velocity-n*velocity.Dot(n)).Length();
          s.weighted_point+=fn*c->positions[k];
        }
      }
    }
    auto t=world->SimTime();
    auto ns=static_cast<long long>(t.sec)*1000000000LL+t.nsec;
    for (int w=0; w<4; ++w) {
      auto &s=sums[w];
      Vec point = s.normal>0 ? s.weighted_point/s.normal : Vec::Zero;
      // Joint::GetForceTorque reports the child's force ON the joint in child
      // coordinates. The reaction ON the wheel has the opposite sign.
      Vec reaction=-links[w]->WorldPose().Rot().RotateVector(spin[w]->GetForceTorque(0).body2Torque);
      output<<ns<<','<<names[w]<<','<<spin[w]->GetVelocity(0)*60/(2*M_PI)<<','
            <<steer[w]->Position(0)<<','<<steer[w]->GetVelocity(0)<<','
            <<spin[w]->GetParam("fmax",0)<<','<<reaction.Dot(spin[w]->GlobalAxis(0))<<','
            <<s.count<<','<<s.normal<<','<<s.tangent<<','<<s.spin_moment<<','
            <<(s.normal>0?s.slip/s.normal:0)<<','<<point.X()<<','<<point.Y()<<','<<point.Z()<<'\n';
    }
  }
 public:
  void Load(physics::WorldPtr w, sdf::ElementPtr spec) override {
    world=w;
    manager=world->Physics()->GetContactManager();
    manager->SetNeverDropContacts(true);
    output.open(spec->Get<std::string>("trace"));
    if (!output) throw std::runtime_error("could not open independent wheel telemetry");
    output<<"time_ns,wheel,rpm,steer_rad,steer_rad_s,drive_limit_nm,drive_reaction_nm,points,normal_n,tangent_n,contact_spin_nm,slip_mps,cop_x,cop_y,cop_z\n"<<std::setprecision(16);
    connection=event::Events::ConnectWorldUpdateEnd([this](){sample();});
  }
};
GZ_REGISTER_WORLD_PLUGIN(V2WheelMeter)
}
