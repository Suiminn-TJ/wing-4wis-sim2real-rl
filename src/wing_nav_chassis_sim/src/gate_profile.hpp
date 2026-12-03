#pragma once

#include "gate_socket.hpp"
#include "gate_interlock.hpp"
#include "chassis_sim_control.hpp"
#include <gazebo/physics/Contact.hh>
#include <gazebo/physics/ContactManager.hh>
#include <gazebo/physics/physics.hh>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace wing_nav_chassis_sim {
class GateProfile {
  using Joints = std::array<gazebo::physics::JointPtr, 4>;
  using Values = sdk::WheelValues;
public:
  GateProfile(const std::string &path, gazebo::physics::ModelPtr model,
              gazebo::physics::LinkPtr base, const Joints &steering, const Joints &wheels)
      : socket_(path), model_(model), base_(base), steering_(steering), wheels_(wheels) {
    auto world = model_->GetWorld();
    contact_manager_ = world->Physics()->GetContactManager();
    contact_manager_->SetNeverDropContacts(true);
    surface_ = world->ModelByName("c919_inspection_aircraft");
    if (!surface_) surface_ = world->ModelByName("ground_plane");
    if (!surface_) surface_ = world->ModelByName("ground");
    for (size_t i=0; i<4; ++i) wheel_links_[i] = wheels_[i]->GetChild();
  }
  void invalidate() {
    ++generation_;
    tick_ = owner_ = operation_ = 0;
    brake_ = {};
    stationary_since_ = -1;
    discrete_ = false;
    z_active_ = false;
    desired_ = {};
    contact_masks_.clear();
  }
  void sample_contacts() {
    unsigned mask = 0;
    for (unsigned j = 0; j < contact_manager_->GetContactCount(); ++j) {
      auto *contact = contact_manager_->GetContact(j);
      if (!contact || !contact->count || !contact->collision1 || !contact->collision2) continue;
      auto a = contact->collision1->GetLink(), b = contact->collision2->GetLink();
      if (!a || !b || !surface_) continue;
      if (b->GetModel() == surface_) std::swap(a,b);
      if (a->GetModel() != surface_) continue;
      for (size_t i = 0; i < 4; ++i) if (b == wheel_links_[i]) mask |= 1u << i;
    }
    const char digits[] = "0123456789abcdef";
    if (contact_masks_.size() >= 100) contact_masks_.clear();
    contact_masks_.push_back(digits[mask]);
  }
  void tick(double now, const Values &angles, const Values &rpm, bool &faulted, ChassisSimControl &control) {
    did_reset_ = false;
    ++tick_;
    const bool still = std::all_of(rpm.begin(),rpm.end(),[](double v){ return std::isfinite(v) && std::abs(v)<=0.5; });
    if (!still) stationary_since_ = -1;
    else if (stationary_since_ < 0) stationary_since_ = now;
    bool stopped = stationary_since_ >= 0 && now-stationary_since_ >= 0.2-1e-9;
    unsigned wheel_fault_mask = 0;
    for (std::size_t i = 0; i < angles.size(); ++i) {
      if (!std::isfinite(angles[i]) || std::abs(angles[i]) > 1.7453292521 + 1e-6) wheel_fault_mask |= 1u << i;
      if (!std::isfinite(rpm[i])) wheel_fault_mask |= 1u << (4+i);
    }
    const auto &drives = control.targets().motor_rpm;
    const bool zero_written = faulted || discrete_ ||
        std::all_of(drives.begin(), drives.end(), [](double v){return v == 0.;});
    if (brake_.active()) {
      stopped = brake_.observe(now, still, zero_written, wheel_fault_mask == 0);
      if (brake_.kind() == 'X' && stopped) {
        faulted = false;
        control.reset(angles);
        brake_.finish();
      }
    }
    if (!socket_.connected()) {
      contact_masks_.clear();
      return;
    }
    const auto p = base_->WorldPose();
    std::ostringstream out;
    out << std::setprecision(14) << generation_ << ' ' << tick_ << ' ' << now << ' '
        << faulted << ' ' << stopped << ' ' << owner_ << ' ' << operation_ << ' '
        << (contact_masks_.empty() ? "-" : contact_masks_);
    for (double a : angles) out << ' ' << a;
    for (double r : rpm) out << ' ' << r;
    out << ' ' << p.Pos().X() << ' ' << p.Pos().Y() << ' ' << p.Pos().Z()
        << ' ' << p.Rot().Roll() << ' ' << p.Rot().Pitch() << ' ' << p.Rot().Yaw();
    for (auto &j : steering_) out << ' ' << j->GetVelocity(0);
    out << ' ' << z_active_;
    for (double v : control.targets().motor_rpm) out << ' ' << (discrete_ ? 0. : v);
    for (double v : (discrete_ ? goal_ : control.targets().angle_rad)) out << ' ' << v;
    out << ' ' << wheel_fault_mask;
    contact_masks_.clear();
    std::string response;
    if (!socket_.exchange(out.str(), response)) {
      // A lost wire while leased is a hard control-loss stop, independently of
      // any stale V frame the disconnected client might later try to replay.
      if (owner_) faulted = true;
      socket_.disconnect(); invalidate(); control.reset(angles); return;
    }
    std::istringstream in(response);
    unsigned long long generation, seq, owner, operation;
    char kind = 0;
    if (!(in >> generation >> seq >> owner >> operation >> kind)
        || generation != generation_ || seq != tick_) {
      desired_ = {}; discrete_ = false;  // An invalid frame cannot renew traction.
      return;
    }
    if (kind == 'T' && !owner_ && stopped) {
      double factor;
      if (in >> factor && std::isfinite(factor) && factor >= 0 && factor <= 3)
        model_->GetWorld()->Physics()->SetRealTimeUpdateRate(factor*1000.0);
      return;
    }
    if (kind != 'Z') z_active_ = false;
    if (kind == 'S' || kind == 'L' || kind == 'R') {
      // Requested/global stop has no owner prerequisite. A release may only
      // cancel its own owner (or a claim which never reached the plant).
      if (kind == 'R' && ((owner >> 32) != generation_ || !owner || (owner_ && owner != owner_))) return;
      if (!brake_.begin(kind, generation_, operation)) return;
      operation_ = operation;
      owner_ = 0;
      discrete_ = false;
      desired_ = {};
      stationary_since_ = -1;
      if (kind == 'L') faulted = true;
      if (faulted) control.reset(angles);
      else control.begin_measured_halt(angles, rpm);
      return;
    }
    if (kind == 'C') {
      if (!owner_ && brake_.can_claim(generation_, owner) && still && (!faulted || stopped)) {
        brake_.finish();
        owner_ = owner;
      }
      return;
    }
    if (kind == 'X') {
      // The upstream H16 has already validated its maintenance gesture. Physics
      // independently proves ownership, zero traction, health and a new dwell.
      if (!faulted || !owner_ || owner != owner_ || !stopped || !zero_written || wheel_fault_mask ||
          !brake_.begin(kind, generation_, operation)) return;
      operation_ = operation;
      desired_ = {};
      discrete_ = false;
      stationary_since_ = -1;
      control.reset(angles);
      return;
    }
    if (kind == 'B' && !owner_ && !faulted && stopped) {
      double x,y,z,yaw;
      Values init{};
      if (!(in >> x >> y >> z >> yaw) || !std::isfinite(x) || !std::isfinite(y)
          || !std::isfinite(z) || !std::isfinite(yaw) || !read_angles(in,init)) return;
      // A reproducible fixture starts the solver RNG at placement, after any
      // variable number of pre-spawn world steps. The command line seed alone
      // only controls process startup. Ordinary driving never resets the RNG.
      if (const char *seed_text = std::getenv("WING_V2_PLACEMENT_SEED")) {
        std::uint32_t seed = 0;
        const char *end = seed_text + std::strlen(seed_text);
        const auto parse = std::from_chars(seed_text, end, seed);
        if (parse.ec != std::errc{} || parse.ptr != end)
          throw std::invalid_argument("invalid deterministic fixture seed");
        model_->GetWorld()->Physics()->SetSeed(seed);
      }
      model_->SetLinkWorldPose({x,y,z,0.,0.,yaw},base_);
      for (size_t i = 0; i < 4; ++i) {
        steering_[i]->SetPosition(0, init[i]); wheels_[i]->SetPosition(0, 0);
      }
      for (auto &link : model_->GetLinks()) link->ResetPhysicsStates();
      invalidate();
      control.reset(init);
      did_reset_ = true;
      return;
    }
    if (kind == 'F' && !owner_ && !faulted && stopped) {
      brake_.finish();
      Values target{};
      if (read_angles(in,target)) { goal_ = target; discrete_ = true; desired_ = {}; }
      return;
    }
    if (brake_.active() || !owner_ || owner != owner_ || faulted) {
      if (discrete_) control.reset(angles);
      discrete_ = false;
      desired_ = {};
      return;
    }
    if ((kind == 'V' || kind == 'H' || kind == 'Z') &&
        (!brake_.after_last_stop(generation_, operation) || operation < operation_)) {
      desired_ = {};
      discrete_ = false;
      return;
    }
    if (kind == 'V') {
      sdk::Motion next{};
      if (!(in >> next.velocity.vx_mps >> next.velocity.vy_mps >> next.velocity.yaw_rate_radps
               >> next.reference_x_m >> next.reference_y_m)) {
        desired_ = {}; discrete_ = false; return;
      }
      if (discrete_) control.reset(angles);
      desired_ = next;
      discrete_ = false;
    } else if (kind == 'Z') {
      desired_ = {};
      // SDK Kind::steer calls stop_and_wait for this ticket before rotate().
      if (operation != operation_) {
        stationary_since_ = -1;
        discrete_ = z_active_ = false;
        control.begin_measured_halt(angles,rpm);
      } else if (stopped) {
        goal_ = {};
        discrete_ = z_active_ = true;
      }
    } else {
      if (discrete_) control.reset(angles);
      discrete_ = false; desired_ = {};
    }
    if (kind == 'H' && operation != operation_) {
      stationary_since_ = -1;
      control.begin_measured_halt(angles,rpm);
    }
    operation_ = operation;
  }
  const sdk::Motion &desired() const { return desired_; }
  bool did_reset() const { return did_reset_; }
  bool discrete() const { return discrete_; }
  const Values &goal() const { return goal_; }
private:
  static bool read_angles(std::istream &stream, Values &out) {
    for (double &v : out)
      if (!(stream >> v) || !std::isfinite(v) || std::abs(v)>1.7453292521) return false;
    return true;
  }
  GateSocket socket_;
  GateInterlock brake_;
  gazebo::physics::ModelPtr model_, surface_;
  gazebo::physics::LinkPtr base_;
  Joints steering_, wheels_;
  std::array<gazebo::physics::LinkPtr,4> wheel_links_{};
  gazebo::physics::ContactManager *contact_manager_;
  unsigned long long generation_ = 0, tick_ = 0, owner_ = 0, operation_ = 0;
  double stationary_since_ = -1;
  bool discrete_ = false, did_reset_ = false, z_active_ = false;
  sdk::Motion desired_{};
  Values goal_{};
  std::string contact_masks_;
};
}  // namespace wing_nav_chassis_sim
