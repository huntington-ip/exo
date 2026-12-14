// JACCL-Fast v3 — MeshGroup public header (100% zero-missing-symbol MLX JACCL ABI)
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "jaccl/group.h"
#include "jaccl/rdma.h"

namespace jaccl {

class MeshGroupImpl;

class MeshGroup : public Group {
 public:
  MeshGroup(
      int rank,
      int size,
      std::vector<Connection> connections,
      SideChannel side_channel);
  // Upstream MLX JACCL constructor overload for 100% symbol parity
  MeshGroup(
      int rank,
      const std::vector<std::vector<std::string>>& device_names,
      SideChannel side_channel);
  ~MeshGroup() override;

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
  std::unique_ptr<MeshGroupImpl> impl_;
};

} // namespace jaccl
