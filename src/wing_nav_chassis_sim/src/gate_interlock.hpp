#pragma once

#include <cmath>
#include <cstdint>

namespace wing_nav_chassis_sim {

// A stop receipt is issued every 20 ms. Time without feedback cannot
// certify a stopped wheel, even if both ends of the gap are stationary.
class StandstillWindow {
public:
  bool observe(double now, bool eligible) {
    if (!std::isfinite(now) || now < 0. || now < last_) {
      since_ = -1.;
      return false;
    }
    if (!eligible) since_ = -1.;
    else if (since_ < 0. || now - last_ > .020 + 1e-9) since_ = now;
    last_ = now;
    return since_ >= 0. && now - since_ >= .200 - 1e-9;
  }

private:
  double since_ = -1., last_ = -1.;
};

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
    window_ = {};
    confirmed_ = false;
    return true;
  }

  bool observe(double now, bool all_wheels_still, bool zero_written, bool healthy) {
    if (!active()) return false;
    confirmed_ = window_.observe(now, all_wheels_still && zero_written && healthy);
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
  StandstillWindow window_;
  bool confirmed_ = false;
};

}  // namespace wing_nav_chassis_sim
