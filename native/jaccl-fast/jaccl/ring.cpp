// JACCL-Fast v3 — RingGroup wrapper
#include "jaccl/ring.h"
#include "jaccl/ring_impl.h"

namespace jaccl {

RingGroup::RingGroup(
    int rank,
    int size,
    std::vector<Connection> left,
    std::vector<Connection> right,
    SideChannel side_channel)
    : impl_(std::make_unique<RingGroupImpl>(
          rank,
          size,
          std::move(left),
          std::move(right),
          std::move(side_channel))) {}

RingGroup::RingGroup(
    int rank,
    int size,
    const std::vector<std::string>& left_devices,
    const std::vector<std::string>& right_devices,
    SideChannel side_channel)
    : impl_(std::make_unique<RingGroupImpl>(
          rank,
          size,
          create_connections(left_devices),
          create_connections(right_devices),
          std::move(side_channel))) {}

RingGroup::~RingGroup() = default;

void RingGroup::initialize() {}
void RingGroup::allocate_buffers() {}

int RingGroup::rank() { return impl_->rank(); }
int RingGroup::size() { return impl_->size(); }

void RingGroup::all_sum(const void* in, void* out, size_t n_bytes, int dtype) {
  impl_->all_sum(in, out, n_bytes, dtype);
}

void RingGroup::all_max(const void* in, void* out, size_t n_bytes, int dtype) {
  impl_->all_max(in, out, n_bytes, dtype);
}

void RingGroup::all_min(const void* in, void* out, size_t n_bytes, int dtype) {
  impl_->all_min(in, out, n_bytes, dtype);
}

void RingGroup::all_gather(const void* in, void* out, size_t n_bytes) {
  impl_->all_gather(in, out, n_bytes);
}

void RingGroup::sum_scatter(const void* in, void* out, size_t n_bytes, int dtype) {
  impl_->sum_scatter(in, out, n_bytes, dtype);
}

void RingGroup::send(const void* in, size_t n_bytes, int dst) {
  impl_->send(in, n_bytes, dst);
}

void RingGroup::recv(void* out, size_t n_bytes, int src) {
  impl_->recv(out, n_bytes, src);
}

void RingGroup::barrier() {
  impl_->barrier();
}

} // namespace jaccl
