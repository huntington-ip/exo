// JACCL-Fast v3 — Public API (100% ABI-compatible with MLX v0.32.4 & Ergo/Pragmatik)
#pragma once

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "jaccl/group.h"
#include "jaccl/rdma.h"

extern "C" {
// Ergo/Pragmatik serving policy ABI (protocol v2 compatible)
int ergo_rdma_protocol_version();
void ergo_rdma_set_profile(int profile);

// JACCL-Fast introspection ABI
int jaccl_fast_version();
const char* jaccl_fast_build_info();
}

namespace jaccl {

class Config {
 public:
  Config();

  Config& set_rank(const char* rank_str);
  Config& set_rank(int rank);
  Config& set_coordinator(const char* coordinator);
  Config& set_coordinator(std::string coordinator);
  Config& set_devices_from_file(const char* dev_file);
  Config& set_devices(
      std::vector<std::vector<std::vector<std::string>>> devices);
  Config& prefer_ring(bool prefer = true);
  Config& set_all_gather(AllGatherFn agf);
  Config& set_all_gather_factory(std::function<AllGatherFn(int, int)> factory);

  bool is_valid_mesh() const;
  bool is_valid_ring() const;
  bool is_valid() const;

  int get_rank() const {
    return rank_;
  }

  int get_size() const {
    return size_;
  }

  std::string get_coordinator() const {
    return coordinator_;
  }

  bool get_prefer_ring() const {
    return prefer_ring_;
  }

  static Config from_env();

  friend std::shared_ptr<Group> init(const Config& cfg, bool strict);

 private:
  std::vector<std::vector<std::string>> get_mesh_connectivity() const;
  std::pair<std::vector<std::string>, std::vector<std::string>>
  get_ring_connectivity() const;
  SideChannel get_side_channel() const;

  int rank_;
  int size_;
  std::string coordinator_;
  std::vector<std::vector<std::vector<std::string>>> devices_;
  bool prefer_ring_;
  AllGatherFn all_gather_fn_;
  std::function<AllGatherFn(int, int)> all_gather_factory_;
};

bool is_available();

std::shared_ptr<Group> init(bool strict = false);

std::shared_ptr<Group> init(
    bool strict,
    std::function<AllGatherFn(int, int)> factory);

std::shared_ptr<Group> init(const Config& cfg, bool strict = false);

} // namespace jaccl
