#include <gazebo/gazebo_client.hh>
#include <gazebo/msgs/msgs.hh>
#include <gazebo/transport/transport.hh>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

namespace {
const std::array<std::string, 4> wheels{"fl", "fr", "rl", "rr"};
std::array<unsigned, 4> hits{};
unsigned samples = 0;
unsigned four_at_once = 0;
std::mutex lock;
std::string surface;

void collect(const boost::shared_ptr<const gazebo::msgs::Contacts> &message) {
  std::array<bool, 4> seen{};
  for (const auto &contact : message->contact()) {
    const auto &a = contact.collision1();
    const auto &b = contact.collision2();
    const auto *wheel = a.compare(0, surface.size(), surface) == 0 ? &b :
                        b.compare(0, surface.size(), surface) == 0 ? &a : nullptr;
    if (!wheel || contact.position_size() == 0) continue;
    for (size_t i = 0; i < wheels.size(); ++i) {
      if (wheel->find("robot1::" + wheels[i] + "_wheel_link::") == 0) seen[i] = true;
    }
  }
  std::lock_guard<std::mutex> guard(lock);
  ++samples;
  unsigned count = 0;
  for (size_t i = 0; i < seen.size(); ++i) {
    if (seen[i]) { ++hits[i]; ++count; }
  }
  if (count == 4) ++four_at_once;
}
}

int main(int argc, char **argv) {
  if (argc != 2) { std::cerr << "usage: physics_probe SURFACE_MODEL\n"; return 2; }
  surface = std::string(argv[1]) + "::";
  gazebo::client::setup();
  gazebo::transport::NodePtr node(new gazebo::transport::Node);
  node->Init();
  const auto reply = gazebo::transport::request(node->GetTopicNamespace(), "physics_info", "",
                                                 gazebo::common::Time(4, 0));
  gazebo::msgs::Physics physics;
  if (!reply || reply->response() != "success" || !physics.ParseFromString(reply->serialized_data())) {
    std::cerr << "No physics_info response\n"; gazebo::client::shutdown(); return 3;
  }
  const auto subscription = node->Subscribe("~/physics/contacts", &collect);
  std::this_thread::sleep_for(std::chrono::seconds(3));
  bool ok = physics.type() == gazebo::msgs::Physics::ODE;
  {
    std::lock_guard<std::mutex> guard(lock);
    std::cout << "engine=" << gazebo::msgs::Physics::Type_Name(physics.type())
              << " step=" << physics.max_step_size()
              << " update_rate=" << physics.real_time_update_rate()
              << " sim_enabled=" << physics.enable_physics()
              << " contacts_samples=" << samples << " four_same_sample=" << four_at_once;
    for (size_t i = 0; i < wheels.size(); ++i) {
      std::cout << " " << wheels[i] << "=" << hits[i];
      ok = ok && hits[i] > 0;
    }
    std::cout << std::endl;
  }
  gazebo::client::shutdown();
  return ok ? 0 : 4;
}
