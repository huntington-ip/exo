// JACCL-Fast v3 — RingGroup public header (100% zero-missing-symbol MLX JACCL ABI)
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "jaccl/group.h"
#include "jaccl/rdma.h"

namespace jaccl {

class RingGroupImpl;

class RingGroup : public Group {
 public:
  RingGroup(
      int rank,
      int size,
      std::vector<Connection> left,
      std::vector<Connection> right,
      SideChannel side_channel);
  // Upstream MLX JACCL constructor overload for 100% symbol parity
  RingGroup(
      int rank,
      int size,
      const std::vector<std::string>& left_devices,
      const std::vector<std::string>& right_devices,
      SideChannel side_channel);
  ~RingGroup() override;

  void initialize();
  void allocate_buffers();

  int rank() override;
  int size() override;

  void all_sum(const void* in, void* out, size_t n_bytes, int dtype) override;
  void all_max(const void* in, void* out, size_t n_bytes, int dtype) override;
  void all_min(const void* in, void* out, size_t n_bytes, int dtype) override;
  void all_gather(const void* in, void* out, size_t n_bytes) override;
  void sum_scatter(const void* in, void* out, size_t n_bytes, int dtype) override;
  void send(const void* in, size_t n_bytes, int dst) override;
  void recv(void* out, size_t n_bytes, int src) override;
  void barrier() override;

 private:
  std::unique_ptr<RingGroupImpl> impl_;
};

} // namespace jaccl
