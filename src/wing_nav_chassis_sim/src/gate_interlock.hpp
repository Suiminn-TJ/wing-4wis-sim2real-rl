#pragma once

#include <cstdint>

namespace wing_nav_chassis_sim {

// Tickets include the world generation in their high word. A preempted claim
// cannot be revived by a delayed C, even when its sender supplies a fresh tick.
class GateInterlock {
public:
  using Id = std::uint64_t;

  bool begin(char kind, Id generation, Id ticket) {
    if (!after_last_stop(generation, ticket))
      return false;
    last_ticket_ = ticket;
    kind_ = kind;
    stationary_since_ = -1.;
    confirmed_ = false;
    return true;
  }

  bool observe(double now, bool all_wheels_still, bool zero_written, bool healthy) {
    if (!active()) return false;
    if (!all_wheels_still || !zero_written || !healthy) {
      stationary_since_ = -1.;
      confirmed_ = false;
    } else if (stationary_since_ < 0.) {
      stationary_since_ = now;
    } else {
      confirmed_ = now - stationary_since_ >= .200 - 1e-9;
    }
    return confirmed_;
  }

  bool after_last_stop(Id generation, Id ticket) const {
    return (ticket >> 32) == generation && (ticket & 0xffffffffu) && ticket > last_ticket_;
  }
  bool can_claim(Id generation, Id session) const {
    return after_last_stop(generation, session) && (!active() || confirmed_);
  }

  bool active() const { return kind_ != 0; }
  char kind() const { return kind_; }
  void finish() { kind_ = 0; }
private:
  Id last_ticket_ = 0;
  char kind_ = 0;
  double stationary_since_ = -1.;
  bool confirmed_ = false;
};

}  // namespace wing_nav_chassis_sim
