// Private post-ODE score stream. No ROS topics or controller inputs.
#include <gazebo/common/Events.hh>
#include <gazebo/common/Plugin.hh>
#include <gazebo/physics/Contact.hh>
#include <gazebo/physics/ContactManager.hh>
#include <gazebo/physics/physics.hh>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>

namespace gate_scene {
namespace {
const std::array<std::string,4> wheel_prefixes{
  "robot1::fl_wheel_link::", "robot1::fr_wheel_link::",
  "robot1::rl_wheel_link::", "robot1::rr_wheel_link::"
};
bool prefix(const std::string &name, const std::string &stem) {
  return name.compare(0,stem.size(),stem)==0;
}
unsigned wheel_bit(const std::string &name) {
  for (std::size_t i=0;i<wheel_prefixes.size();++i)
    if (prefix(name,wheel_prefixes[i])) return 1U<<i;
  return 0;
}
std::int64_t nanos(const gazebo::common::Time &t) {
  return static_cast<std::int64_t>(t.sec)*1000000000LL + t.nsec;
}
}

class WingContacts final : public gazebo::WorldPlugin {
 public:
  void Load(gazebo::physics::WorldPtr world,sdf::ElementPtr) override {
    const char *path=std::getenv("GATE_CONTACTS_FILE");
    if (!path || !*path) {
      gzerr<<"Gate A scorer disabled: GATE_CONTACTS_FILE is required\n";
      return;
    }
    out_=std::fopen(path,"wx");
    if (!out_) {
      gzerr<<"Gate A scorer cannot create new output "<<path<<": "<<std::strerror(errno)<<"\n";
      return;
    }
    if (std::getenv("GATE_LIVE_NATIVE")) std::setvbuf(out_,nullptr,_IOLBF,0);
    world_=std::move(world);
    contacts_=world_->Physics()->GetContactManager();
    contacts_->SetNeverDropContacts(true);
    std::fputs("epoch,step,sim_ns,mask,obstacle_mask,body_obstacle,n_contacts,contact_min_ns,contact_max_ns,x,y,z,roll,pitch,yaw,ground_mask,body_wing,depth_fl,depth_fr,depth_rl,depth_rr,up_fl,up_fr,up_rl,up_rr,travel_fl,travel_fr,travel_rl,travel_rr\n",out_);
    std::fflush(out_);
    connection_=gazebo::event::Events::ConnectWorldUpdateEnd(std::bind(&WingContacts::sample,this));
    gzmsg<<"Gate A post-ODE contact scoring enabled\n";
  }

  void Reset() override {
    if (last_step_time_>=0) ++epoch_;
    last_step_time_=-1;
  }

  ~WingContacts() override {
    connection_.reset();
    if (out_) std::fclose(out_);
  }

 private:
  void sample() {
    if (!base_) {
      auto robot=world_->ModelByName("robot1");
      if (!robot) return;
      base_=robot->GetLink("base_link");
      if (!base_) return;
      const std::array<std::string,4> corners{"fl","fr","rl","rr"};
      for (std::size_t i=0; i<corners.size(); ++i)
        suspension_[i]=robot->GetJoint(corners[i]+"_suspension_joint");
    }
    const auto time=nanos(world_->SimTime());
    if (last_step_time_==time) return;
    if (last_step_time_>time) ++epoch_;
    last_step_time_=time;
    unsigned mask=0, obstacle_mask=0;
    bool body_obstacle=false, body_wing=false;
    unsigned ground_mask=0;
    std::array<double,4> depths{}, upward{};
    std::int64_t oldest=-1,newest=-1;
    auto count=contacts_->GetContactCount();
    for (unsigned i=0;i<count;++i) {
      auto contact=contacts_->GetContact(i);
      if (!contact || contact->count<=0 || !contact->collision1 || !contact->collision2) continue;
      const auto ct=nanos(contact->time);
      if (oldest<0 || ct<oldest) oldest=ct;
      if (newest<0 || newest<ct) newest=ct;
      const auto &a=contact->collision1->GetScopedName();
      const auto &b=contact->collision2->GetScopedName();
      const bool first_is_robot=prefix(a,"robot1::");
      const auto &car=first_is_robot?a:b;
      if (!prefix(car,"robot1::")) continue;
      const auto &other=first_is_robot?b:a;
      const auto bit=wheel_bit(car);
      const bool wing=prefix(other,"c919_inspection_aircraft::");
      const bool ground=prefix(other,"ground_plane::");
      if (wing) {
        mask|=bit;
        body_wing|=bit==0;
      }
      if (ground) ground_mask|=bit;
      if (bit && (wing || ground)) {
        std::size_t wheel=0;
        while ((1U<<wheel)!=bit) ++wheel;
        for (int j=0; j<contact->count; ++j) {
          depths[wheel]=std::max(depths[wheel],contact->depths[j]);
          const auto &w=contact->wrench[j];
          upward[wheel]+=(first_is_robot?w.body1Force:w.body2Force).Z();
        }
      }
      if (prefix(other,"gate_obstacle::")) {
        obstacle_mask|=bit;
        body_obstacle=true;
      }
    }
    const auto pose=base_->WorldPose();
    const auto angles=pose.Rot().Euler();
    auto step=world_->Iterations();
    std::fprintf(out_,"%u,%u,%lld,%u,%u,%d,%u,%lld,%lld,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%u,%d",
       epoch_,step,static_cast<long long>(time),mask,obstacle_mask,body_obstacle?1:0,count,
       static_cast<long long>(oldest),static_cast<long long>(newest),pose.Pos().X(),pose.Pos().Y(),
       pose.Pos().Z(),angles.X(),angles.Y(),angles.Z(),ground_mask,body_wing?1:0);
    for (const double v:depths) std::fprintf(out_,",%.8f",v);
    for (const double v:upward) std::fprintf(out_,",%.6f",v);
    for (const auto &joint:suspension_) std::fprintf(out_,",%.8f",joint?joint->Position(0):0.);
    std::fputc('\n',out_);
    if (step%200==0) std::fflush(out_);
  }

  unsigned epoch_=0;
  std::int64_t last_step_time_=-1;
  std::FILE *out_=nullptr;
  gazebo::physics::WorldPtr world_;
  gazebo::physics::LinkPtr base_;
  std::array<gazebo::physics::JointPtr,4> suspension_{};
  gazebo::physics::ContactManager *contacts_=nullptr;
  gazebo::event::ConnectionPtr connection_;
};
GZ_REGISTER_WORLD_PLUGIN(WingContacts)
}
