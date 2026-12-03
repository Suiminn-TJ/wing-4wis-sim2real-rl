// Private examiner. The trial's own ODE scorer flushes its final native row
// and exits this isolated gzserver before another integration can run.
#pragma once
#include "../gate_b/exam_geometry.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace gate_scene {
class NativeExam {
  using Pose=std::array<double,6>;
  using Corners=std::array<double,8>;
  std::filesystem::path config_;
  bool armed_=false, stopped_=false;
  std::int64_t start_ns_=0, previous_ns_=-1;
  double post_x_=0,post_y_=0,post_r_=0,max_step_=0;
  std::vector<double> boundary_;
  Pose previous_pose_{};

  double clearance(const Pose &pose, Corners &corners) const {
    return wing_exam_clearance(pose.data(),post_x_,post_y_,post_r_,
                               boundary_.data(),boundary_.size()/2,corners.data());
  }
  bool read_arm() {
    std::ifstream armed(config_.parent_path()/"armed.txt");
    if (!armed) return false;
    std::ifstream geometry(config_);
    int count=0;
    if (!(armed>>start_ns_) || start_ns_<0 || !(geometry>>post_x_>>post_y_>>post_r_>>count)
        || count<1 || count>100000 || !(post_r_>0))
      throw std::runtime_error("invalid independent exam geometry or start");
    boundary_.resize(count*2);
    for (auto &v:boundary_)
      if (!(geometry>>v) || !std::isfinite(v)) throw std::runtime_error("invalid exam wing boundary");
    armed_=true;
    return true;
  }
 public:
  NativeExam() {
    if (const char *path=std::getenv("WING_EXAM_CONFIG")) config_=path;
  }
  void before_next() const {
    // Both post-ODE observers, including the frozen canonical score stream,
    // have returned. Terminate before the next ODE integration.
    if (stopped_) std::_Exit(73);
  }
  void sample(std::int64_t ns,const Pose &pose,std::FILE *scorer) {
    if (config_.empty()) return;
    if ((!armed_ && !read_arm()) || ns<start_ns_) {
      previous_ns_=ns;previous_pose_=pose;return;
    }
    Corners corners{},previous{};
    const double distance=clearance(pose,corners);
    bool bad=!std::isfinite(distance);
    double step=0;
    if (ns!=start_ns_) {
      bad|=previous_ns_<start_ns_ || ns-previous_ns_!=1000000;
      clearance(previous_pose_,previous);
      step=wing_exam_corner_delta(previous.data(),corners.data());
      bad|=!std::isfinite(step) || step>.003+1e-10;
      max_step_=std::max(max_step_,step);
    }
    previous_ns_=ns;previous_pose_=pose;
    if (!bad && distance>.053) return;
    // All contacts and final pose for ns have already been appended by this
    // very callback, so there is no independent callback ordering assumption.
    if (std::fflush(scorer) || ::fsync(::fileno(scorer))) std::_Exit(74);
    const auto receipt=config_.parent_path()/"independent-exam-stop.json";
    auto *out=std::fopen(receipt.c_str(),"wx");
    if (!out) std::_Exit(74);
    std::fprintf(out,"{\"reason\":\"exam_interrupted\",\"start_s\":%.9f,\"stop_s\":%.9f,"
      "\"elapsed_s\":%.9f,\"true_clearance_m\":%.16g,\"native_final_xy_m\":[%.16g,%.16g],"
      "\"max_corner_step_m\":%.16g,\"domain_violation\":%s,\"actual_floor_m\":0.050,"
      "\"native_guard_m\":0.053,\"stop_source\":\"gazebo_post_ode\"}\n",
      start_ns_/1e9,ns/1e9,(ns-start_ns_)/1e9,distance,pose[0],pose[1],max_step_,bad?"true":"false");
    if (std::fflush(out) || ::fsync(::fileno(out)) || std::fclose(out)) std::_Exit(74);
    stopped_=true;
  }
};
}
