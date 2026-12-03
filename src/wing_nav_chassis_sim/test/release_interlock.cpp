// Release-5d324254 physical control contract. No Gazebo, CAN or wall-clock sleeps.
#include "chassis_sim_control.hpp"
#include "gate_interlock.hpp"
#include <iostream>
#include <stdexcept>

using namespace wing_nav_chassis_sim;
using Wheels = sdk::WheelValues;
constexpr double period = .02;

void require(bool test, const char *message) {
  if (!test) throw std::runtime_error(message);
}
bool zero(const Wheels &v) {
  return std::all_of(v.begin(), v.end(), [](double x){ return x == 0.; });
}

sdk::Config config() {
  sdk::Config c;
  c.steering_path_verified = true;
  c.stream_enabled = true;
  c.stream_steering_motor_rpm = 50.;
  c.steering_rate_limit_radps = 50. * 6.283185307179586 / 60.;
  c.drive_deceleration_rpmps = 180.;
  c.max_drive_motor_rpm = 450.;
  c.max_linear_mps = 2.52;
  for (std::size_t i=0; i<4; ++i) {
    auto &w = c.wheels[i];
    w.x_m = i < 2 ? .185 : -.185;
    w.y_m = i % 2 ? -.13 : .13;
    w.radius_m = .0535;
    w.motor_per_wheel_ratio = 1.;
  }
  return c;
}

int jam(bool jitter, double &first_clamp) {
  ChassisSimControl plant(config(), 3.141592653589793);
  const sdk::Motion desired{{.10,.20,0},0.,0.};
  for (int tick=1; tick<=150; ++tick) {
    Wheels measured{};
    if (jitter && tick%2) measured.fill(.0004);
    auto result=plant.update(desired,measured,{},period,tick*period);
    if (first_clamp<0 && plant.targets().angle_rad[0]-measured[0] >= .15-1e-8)
      first_clamp=tick*period;
    if (result.error != sdk::Error::none) {
      require(result.error==sdk::Error::hardware && zero(plant.targets().motor_rpm), "jam must discard traction");
      return tick;
    }
  }
  throw std::runtime_error("jam was not detected");
}

int main() {
  const sdk::Motion positive{{.10,.20,0},0.,0.}, reverse{{.10,-.20,0},0.,0.};
  double clamp=-1., jitter_clamp=-1.;
  const int fault_tick=jam(false,clamp);
  const int jitter_tick=jam(true,jitter_clamp);
  require(fault_tick*period-clamp>=1.-1e-8 && fault_tick*period-clamp<=1.+period+1e-8, "incorrect fresh-feedback stall interval");
  require(std::abs(jitter_tick-fault_tick)<=1, "sub-milliradian jitter renewed the watchdog");
  for (auto replacement : {sdk::Motion{},reverse}) {
    ChassisSimControl plant(config(),3.141592653589793);
    for (int i=1; i<fault_tick; ++i)
      require(plant.update(positive,{},{},period,i*period).error==sdk::Error::none,"early fault");
    require(plant.update(replacement,{},{},period,fault_tick*period).error==sdk::Error::none,
            "withdrawal or reversal faulted on the old request");
  }
  ChassisSimControl moving(config(),3.141592653589793), stale(config(),3.141592653589793);
  Wheels actual{};
  for (int i=1; i<=160; ++i) {
    actual.fill(.00035*i);
    require(moving.update(positive,actual,{},period,i*period).error==sdk::Error::none, "net steering progress faulted");
    require(stale.update(positive,{},{},period,1.).error==sdk::Error::none, "duplicate samples armed or advanced watchdog");
  }
  const sdk::Motion pivot{{0.,0.,.30},.185,.130};
  ChassisSimControl passive(config(),3.141592653589793);
  for (int i=1; i<160; ++i) {
    actual=passive.targets().angle_rad;
    actual[0]=0.;
    require(passive.update(pivot,actual,{},period,i*period).error==sdk::Error::none,"passive pivot wheel armed a stall");
  }
  ChassisSimControl brake(config(),3.141592653589793);
  Wheels rpm{{36.,-18.,9.,-4.5}};
  brake.begin_measured_halt({},rpm);
  require(brake.update({}, {}, rpm,period,1.).error==sdk::Error::none,"soft halt failed");
  require(std::abs(brake.targets().motor_rpm[0]-32.4)<1e-8, "controlled stop did not begin from measured RPM");
  for (int i=1;i<=12;++i)
    require(brake.update({}, {}, brake.targets().motor_rpm,period,1.+i*period).error==sdk::Error::none,"soft halt did not complete");
  require(zero(brake.targets().motor_rpm),"soft brake did not output zero");

  GateInterlock gate;
  auto quiet_window = [&](double start) {
    for (int tick = 0; tick <= 10; ++tick)
      require(gate.observe(start + tick*period, true, true, true) == (tick == 10),
              "full 200 ms of consecutive stationary receipts required");
  };
  constexpr GateInterlock::Id generation=31, base=generation<<32;
  require(gate.begin('S',generation,base+7),"independent stop rejected");
  require(!gate.begin('S',generation,base+7) && !gate.can_claim(generation,base+5),"duplicate or revoked claim");
  require(!gate.observe(2.,true,false,true) && !gate.observe(2.4,true,false,true),"counted time before zero write");
  require(!gate.observe(2.42,true,true,true) && !gate.observe(2.60,true,true,true),"counted pre-stop stationary interval");
  require(!gate.observe(2.62,false,true,true),"counted moving wheel");
  require(!gate.observe(2.64,true,true,true) && !gate.observe(2.83,true,true,true),"failed to restart all-wheel dwell");
  require(!gate.observe(2.84,true,true,true) && !gate.can_claim(generation,base+8),"missing samples authorized a new claim");
  quiet_window(2.90);
  require(gate.can_claim(generation,base+8),"confirmed stop/new claim rejected");
  require(!gate.begin('L',generation,base+6),"superseded stop ticket accepted");
  require(gate.begin('L',generation,base+9),"control-loss stop rejected");
  require(!gate.observe(3.2,true,true,false) && !gate.can_claim(generation,base+10),"unhealthy feedback authorized");
  quiet_window(3.22);
  gate.finish();
  require(gate.begin('X',generation,base+11),"gated reset rejected");
  quiet_window(3.44);
  require(!gate.after_last_stop(generation,base+11) && gate.after_last_stop(generation,base+12),
          "reset ticket cannot be reused for motion");
  require(!gate.begin('S',generation,base-(1ull<<32)+99),"prior epoch accepted");
  std::cout<<"{\"stalled_s\":"<<fault_tick*period<<",\"first_lead_clamp_s\":"<<clamp
           <<",\"jitter_fault_s\":"<<jitter_tick*period
           <<",\"no_progress_after_clamp_s\":"<<fault_tick*period-clamp
           <<",\"progress_reversal_withdrawal_duplicate_feedback_passive_wheel\":true,"
             "\"measured_soft_halt_first_rpm\":32.4,\"new_stop_200ms\":true,"
             "\"stale_ticket_refused\":true,\"maintenance_new_dwell\":true}\n";
}
