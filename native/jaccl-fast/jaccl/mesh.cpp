// JACCL-Fast v3 — MeshGroup wrapper + C ABI protocol/version hooks
#include "jaccl/mesh.h"
#include "jaccl/mesh_impl.h"

namespace jaccl {

MeshGroup::MeshGroup(
    int rank,
    int size,
    std::vector<Connection> connections,
    SideChannel side_channel)
    : impl_(std::make_unique<MeshGroupImpl>(
          rank,
          size,
          std::move(connections),
          std::move(side_channel))) {}

MeshGroup::MeshGroup(
    int rank,
    const std::vector<std::vector<std::string>>& device_names,
    SideChannel side_channel)
    : impl_(std::make_unique<MeshGroupImpl>(
          rank,
          static_cast<int>(device_names.size()),
          create_connections(device_names.at(static_cast<size_t>(rank))),
          std::move(side_channel))) {}

MeshGroup::~MeshGroup() = default;

void MeshGroup::initialize() {}
void MeshGroup::allocate_buffers() {}

int MeshGroup::rank() { return impl_->rank(); }
int MeshGroup::size() { return impl_->size(); }

void MeshGroup::all_sum(const void* in, void* out, size_t n_bytes, int dtype) {
  impl_->all_sum(in, out, n_bytes, dtype);
}

void MeshGroup::all_max(const void* in, void* out, size_t n_bytes, int dtype) {
  impl_->all_max(in, out, n_bytes, dtype);
}

void MeshGroup::all_min(const void* in, void* out, size_t n_bytes, int dtype) {
  impl_->all_min(in, out, n_bytes, dtype);
}

void MeshGroup::all_gather(const void* in, void* out, size_t n_bytes) {
  impl_->all_gather(in, out, n_bytes);
}

void MeshGroup::sum_scatter(const void* in, void* out, size_t n_bytes, int dtype) {
  impl_->sum_scatter(in, out, n_bytes, dtype);
}

void MeshGroup::send(const void* in, size_t n_bytes, int dst) {
  impl_->send(in, n_bytes, dst);
}

void MeshGroup::recv(void* out, size_t n_bytes, int src) {
  impl_->recv(out, n_bytes, src);
}

void MeshGroup::barrier() {
  impl_->barrier();
}

} // namespace jaccl

extern "C" {

int ergo_rdma_protocol_version() {
  return 2;
}

void ergo_rdma_set_profile(int profile) {
  jaccl::detail::global_rdma_profile().store(profile, std::memory_order_relaxed);
}

int jaccl_fast_version() {
  return 300;
}

const char* jaccl_fast_build_info() {
  return "JACCL-Fast v3.0.0 (C++20 + ARM64 NEON + IBV_MTU_4096 + IBV_SEND_INLINE + PrePost6)";
}

} // extern "C"
