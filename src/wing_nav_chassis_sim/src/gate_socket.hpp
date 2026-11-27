#pragma once

#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace wing_nav_chassis_sim {
// One private supervisor exchanges exactly one packet per physical control tick.
// A disconnected or unresponsive peer loses its connection and its generation.
class GateSocket {
public:
  explicit GateSocket(const std::string &path) : path_(path) {
    // A synchronous VecEnv can pause this world while another slot cold-restarts.
    // This bounds only the wall wait for a private packet; simulation time is stopped.
    const char *cohort = std::getenv("WING_GATE_SYNC_COHORT");
    if (cohort && std::strcmp(cohort, "1") == 0) peer_wait_ms_ = 120000;
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (path.empty() || path.front() != '/' || path.size() >= sizeof(address.sun_path))
      throw std::invalid_argument("invalid WING_H16_SOCKET path");
    std::memcpy(address.sun_path, path.c_str(), path.size()+1);
    listener_ = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (listener_ == -1) throw std::runtime_error("cannot create private gate socket");
    if (bind(listener_, reinterpret_cast<sockaddr *>(&address), sizeof(address)) == -1) {
      close(listener_);
      throw std::runtime_error("gate bind failed: " + std::string(strerror(errno)));
    }
    if (chmod(path.c_str(), 0600) || listen(listener_, 1)) {
      close(listener_);
      unlink(path_.c_str());
      throw std::runtime_error("gate listen failed");
    }
  }
  ~GateSocket() { disconnect(); close(listener_); unlink(path_.c_str()); }
  GateSocket(const GateSocket &) = delete;
  GateSocket &operator=(const GateSocket &) = delete;
  bool connected() {
    if (peer_ < 0) peer_ = accept4(listener_, nullptr, nullptr, SOCK_CLOEXEC);
    return peer_ >= 0;
  }
  bool exchange(const std::string &feedback, std::string &command) {
    if (send(peer_, feedback.data(), feedback.size(), MSG_NOSIGNAL | MSG_DONTWAIT) < 0) return false;
    pollfd fd{peer_, POLLIN, 0};
    if (poll(&fd, 1, peer_wait_ms_) <= 0) return false;
    char buffer[1024];
    const ssize_t n = recv(peer_, buffer, sizeof(buffer), MSG_TRUNC);
    if (n <= 0 || n >= static_cast<ssize_t>(sizeof(buffer))) return false;
    command.assign(buffer,n);
    return true;
  }
  void disconnect() {
    if (peer_ >= 0) close(peer_);
    peer_ = -1;
  }
private:
  std::string path_;
  int peer_wait_ms_ = 5000;
  int listener_ = -1, peer_ = -1;
};
}  // namespace wing_nav_chassis_sim
