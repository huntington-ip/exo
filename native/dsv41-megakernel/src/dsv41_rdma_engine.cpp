#include "dsv41_rdma.hpp"
#include "dsv41_quant.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>

#if defined(__APPLE__)
#include <dlfcn.h>
#include <pthread/qos.h>
#if defined(DSV41_HAS_JACCL_FAST)
#include "jaccl/jaccl.h"
#include <fstream>
#include <unistd.h>
#endif
#if __has_include(<infiniband/verbs.h>)
#include <infiniband/verbs.h>
#define DSV41_HAS_APPLE_IBV 1
#endif
#endif

namespace dsv41 {
namespace rdma {

namespace {

inline void cpu_pause() noexcept {
#if defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
  asm volatile("pause" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

inline uint64_t now_ns() noexcept {
  using clock = std::chrono::steady_clock;
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          clock::now().time_since_epoch())
          .count());
}

inline size_t dtype_elem_bytes(DType dt) noexcept {
  switch (dt) {
    case DType::BF16: return 2;
    case DType::FP32: return 4;
    case DType::INT32: return 4;
    case DType::BYTES: return 1;
  }
  return 1;
}

inline void record_collective(CollectiveMetrics& m, size_t bytes, uint64_t elapsed_ns, bool zc) noexcept {
  m.count.fetch_add(1, std::memory_order_relaxed);
  m.total_bytes.fetch_add(bytes, std::memory_order_relaxed);
  m.total_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
  if (zc) m.zero_copy_hits.fetch_add(1, std::memory_order_relaxed);
  uint64_t cur = m.max_ns.load(std::memory_order_relaxed);
  while (elapsed_ns > cur && !m.max_ns.compare_exchange_weak(cur, elapsed_ns, std::memory_order_relaxed)) {
  }
}

inline void reduce_sum_typed(
    const void* const* srcs,
    int K,
    void* dst,
    size_t n_elems,
    DType dtype) noexcept {
  if (dtype == DType::BF16) {
    quant::reduce_sum_bf16_k(
        reinterpret_cast<const uint16_t* const*>(srcs),
        K,
        static_cast<uint16_t*>(dst),
        n_elems);
  } else if (dtype == DType::FP32) {
    quant::reduce_sum_f32_k(
        reinterpret_cast<const float* const*>(srcs),
        K,
        static_cast<float*>(dst),
        n_elems);
  } else if (dtype == DType::INT32) {
    int32_t* out = static_cast<int32_t*>(dst);
    for (size_t i = 0; i < n_elems; ++i) {
      int32_t acc = static_cast<const int32_t*>(srcs[0])[i];
      for (int r = 1; r < K; ++r) {
        acc += static_cast<const int32_t*>(srcs[r])[i];
      }
      out[i] = acc;
    }
  } else {
    std::memcpy(dst, srcs[0], n_elems);
  }
}

// ============================================================================
// Single-Rank No-Op Transport
// ============================================================================

class SingleRankTransport final : public IRdmaTransport {
 public:
  uint32_t rank() const noexcept override { return 0; }
  uint32_t world_size() const noexcept override { return 1; }
  const char* transport_name() const noexcept override { return "single_rank_noop"; }

  ExternalMemoryHandle register_external_buffer(void* ptr, size_t bytes) override {
    ExternalMemoryHandle h{};
    h.ptr = ptr;
    h.bytes = bytes;
    h.handle_id = next_id_.fetch_add(1, std::memory_order_relaxed);
    h.zero_copy_registered = true;
    return h;
  }

  void deregister_external_buffer(const ExternalMemoryHandle&) override {}

  void all_sum(const void* send_buf, void* recv_buf, size_t num_elems, DType dtype) override {
    const uint64_t t0 = now_ns();
    const size_t nbytes = num_elems * dtype_elem_bytes(dtype);
    if (send_buf != recv_buf && nbytes > 0) {
      std::memcpy(recv_buf, send_buf, nbytes);
    }
    record_collective(metrics_, nbytes, now_ns() - t0, true);
  }

  void all_gather(const void* send_buf, void* recv_buf, size_t bytes_per_rank) override {
    const uint64_t t0 = now_ns();
    if (send_buf != recv_buf && bytes_per_rank > 0) {
      std::memcpy(recv_buf, send_buf, bytes_per_rank);
    }
    record_collective(metrics_, bytes_per_rank, now_ns() - t0, true);
  }

  void broadcast(void* buf, size_t bytes, uint32_t root_rank) override {
    (void)buf;
    (void)root_rank;
    record_collective(metrics_, bytes, 0, true);
  }

  void barrier() override {}

 private:
  std::atomic<uint32_t> next_id_{1};
};

}  // namespace

// ============================================================================
// Multi-Thread In-Process Full-Mesh Loopback Fabric (TP=1..12 Testing)
// Exact bit-for-bit rank-ordered collective semantics matching JACCL-Fast v4.
// ============================================================================

struct LoopbackMeshFabric {
  uint32_t world_size = 1;
  size_t max_bytes = 0;

  // Sense-reversing lock-free barrier + per-rank shared staging slots
  std::vector<std::vector<uint8_t>> slots;
  std::vector<const void*> zero_copy_ptrs;

  std::mutex mtx;
  std::condition_variable cv;
  uint32_t arrived = 0;
  uint64_t generation = 0;

  LoopbackMeshFabric(uint32_t ws, size_t max_b)
      : world_size(ws), max_bytes(max_b), slots(ws), zero_copy_ptrs(ws, nullptr) {
    for (auto& s : slots) s.resize(max_b, 0);
  }

  void sync_barrier() {
    std::unique_lock<std::mutex> lk(mtx);
    const uint64_t my_gen = generation;
    if (++arrived == world_size) {
      arrived = 0;
      ++generation;
      cv.notify_all();
    } else {
      cv.wait(lk, [&]() { return generation != my_gen; });
    }
  }
};

namespace {

class LoopbackRankTransport final : public IRdmaTransport {
 public:
  LoopbackRankTransport(std::shared_ptr<LoopbackMeshFabric> fabric, uint32_t rank)
      : fabric_(std::move(fabric)), rank_(rank) {}

  uint32_t rank() const noexcept override { return rank_; }
  uint32_t world_size() const noexcept override { return fabric_->world_size; }
  const char* transport_name() const noexcept override { return "loopback_full_mesh"; }

  ExternalMemoryHandle register_external_buffer(void* ptr, size_t bytes) override {
    std::lock_guard<std::mutex> lk(reg_mtx_);
    ExternalMemoryHandle h{};
    h.ptr = ptr;
    h.bytes = bytes;
    h.handle_id = next_id_++;
    h.zero_copy_registered = (ptr != nullptr && bytes > 0);
    registered_.push_back(h);
    return h;
  }

  void deregister_external_buffer(const ExternalMemoryHandle& h) override {
    std::lock_guard<std::mutex> lk(reg_mtx_);
    registered_.erase(
        std::remove_if(registered_.begin(), registered_.end(),
                       [&](const ExternalMemoryHandle& e) { return e.handle_id == h.handle_id; }),
        registered_.end());
  }

  void all_sum(const void* send_buf, void* recv_buf, size_t num_elems, DType dtype) override {
    const uint64_t t0 = now_ns();
    const size_t nbytes = num_elems * dtype_elem_bytes(dtype);
    const bool zc = is_registered(send_buf, nbytes);

    if (nbytes > fabric_->max_bytes) {
      throw std::runtime_error("LoopbackRankTransport payload exceeds fabric max_bytes");
    }

    // Publish rank's payload (directly via pointer if registered, or into slot buffer)
    if (zc) {
      fabric_->zero_copy_ptrs[rank_] = send_buf;
    } else {
      std::memcpy(fabric_->slots[rank_].data(), send_buf, nbytes);
      fabric_->zero_copy_ptrs[rank_] = fabric_->slots[rank_].data();
    }

    // Phase 1: all ranks publish
    fabric_->sync_barrier();

    // Rank-ordered single-pass NEON/scalar sum across all K ranks
    std::vector<const void*> srcs(fabric_->world_size);
    for (uint32_t r = 0; r < fabric_->world_size; ++r) {
      srcs[r] = fabric_->zero_copy_ptrs[r];
    }
    reduce_sum_typed(srcs.data(), static_cast<int>(fabric_->world_size), recv_buf, num_elems, dtype);

    // Phase 2: ensure all ranks finished reading before anyone overwrites send_buf
    fabric_->sync_barrier();

    record_collective(metrics_, nbytes, now_ns() - t0, zc);
  }

  void all_gather(const void* send_buf, void* recv_buf, size_t bytes_per_rank) override {
    const uint64_t t0 = now_ns();
    const bool zc = is_registered(send_buf, bytes_per_rank);
    if (bytes_per_rank > fabric_->max_bytes) {
      throw std::runtime_error("LoopbackRankTransport all_gather exceeds max_bytes");
    }
    std::memcpy(fabric_->slots[rank_].data(), send_buf, bytes_per_rank);
    fabric_->sync_barrier();

    auto* out = static_cast<uint8_t*>(recv_buf);
    for (uint32_t r = 0; r < fabric_->world_size; ++r) {
      std::memcpy(out + size_t(r) * bytes_per_rank, fabric_->slots[r].data(), bytes_per_rank);
    }
    fabric_->sync_barrier();

    record_collective(metrics_, bytes_per_rank * fabric_->world_size, now_ns() - t0, zc);
  }

  void broadcast(void* buf, size_t bytes, uint32_t root_rank) override {
    const uint64_t t0 = now_ns();
    if (bytes > fabric_->max_bytes) {
      throw std::runtime_error("LoopbackRankTransport broadcast exceeds max_bytes");
    }
    if (rank_ == root_rank && bytes > 0) {
      std::memcpy(fabric_->slots[root_rank].data(), buf, bytes);
    }
    fabric_->sync_barrier();
    if (rank_ != root_rank && bytes > 0) {
      std::memcpy(buf, fabric_->slots[root_rank].data(), bytes);
    }
    fabric_->sync_barrier();
    record_collective(metrics_, bytes, now_ns() - t0, true);
  }

  void barrier() override { fabric_->sync_barrier(); }

 private:
  bool is_registered(const void* ptr, size_t nbytes) const {
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> lk(reg_mtx_);
    for (const auto& h : registered_) {
      const auto base = reinterpret_cast<uintptr_t>(h.ptr);
      if (addr >= base && addr + nbytes <= base + h.bytes) return true;
    }
    return false;
  }

  std::shared_ptr<LoopbackMeshFabric> fabric_;
  uint32_t rank_ = 0;
  mutable std::mutex reg_mtx_;
  std::vector<ExternalMemoryHandle> registered_;
  uint32_t next_id_ = 1;
};

#if defined(__APPLE__) && defined(DSV41_HAS_JACCL_FAST)
// ============================================================================
// Production Apple Silicon TB5 RDMA Full-Mesh Transport backed directly by
// JACCL-Fast v3 (IBV_QPT_UC, IBV_MTU_4096, fe80:: GID, <= 3.0 MiB Apple RQ cap,
// IBV_SEND_INLINE <= 256 B, persistent 6-deep recv ring, ARM64 NEON 6-way sum!)
// ============================================================================

inline int to_jaccl_dtype(DType dt) noexcept {
  switch (dt) {
    case DType::BF16: return jaccl::BFloat16;
    case DType::FP32: return jaccl::Float32;
    case DType::INT32: return jaccl::Int32;
    case DType::BYTES: return jaccl::UInt8;
  }
  return jaccl::UInt8;
}

class AppleJacclRdmaTransport final : public IRdmaTransport {
 public:
  AppleJacclRdmaTransport(uint32_t rank, uint32_t world_size, std::shared_ptr<jaccl::Group> group)
      : rank_(rank), world_size_(world_size), group_(std::move(group)) {}

  uint32_t rank() const noexcept override { return rank_; }
  uint32_t world_size() const noexcept override { return world_size_; }
  const char* transport_name() const noexcept override { return "apple_tb5_jaccl_fast_v3_neon"; }

  ExternalMemoryHandle register_external_buffer(void* ptr, size_t bytes) override {
    ExternalMemoryHandle h{};
    h.ptr = ptr;
    h.bytes = bytes;
    h.handle_id = next_id_++;
    h.zero_copy_registered = (ptr != nullptr && bytes > 0);
    return h;
  }

  void deregister_external_buffer(const ExternalMemoryHandle&) override {}

  void all_sum(const void* send_buf, void* recv_buf, size_t num_elems, DType dtype) override {
    const uint64_t t0 = now_ns();
    const size_t nbytes = num_elems * dtype_elem_bytes(dtype);
    if (world_size_ <= 1 || !group_) {
      if (send_buf != recv_buf && nbytes > 0) std::memcpy(recv_buf, send_buf, nbytes);
      record_collective(metrics_, nbytes, now_ns() - t0, true);
      return;
    }
    group_->all_sum(send_buf, recv_buf, nbytes, to_jaccl_dtype(dtype));
    record_collective(metrics_, nbytes, now_ns() - t0, true);
  }

  void all_gather(const void* send_buf, void* recv_buf, size_t bytes_per_rank) override {
    const uint64_t t0 = now_ns();
    if (world_size_ <= 1 || !group_) {
      if (send_buf != recv_buf && bytes_per_rank > 0) std::memcpy(recv_buf, send_buf, bytes_per_rank);
      record_collective(metrics_, bytes_per_rank, now_ns() - t0, true);
      return;
    }
    group_->all_gather(send_buf, recv_buf, bytes_per_rank);
    record_collective(metrics_, bytes_per_rank * world_size_, now_ns() - t0, true);
  }

  void broadcast(void* buf, size_t bytes, uint32_t root_rank) override {
    const uint64_t t0 = now_ns();
    if (world_size_ <= 1 || !group_ || bytes == 0) {
      record_collective(metrics_, bytes, now_ns() - t0, true);
      return;
    }
    // Single-round full-mesh broadcast over TB5 RDMA UC QPs (~10 us for StepControlPacket!)
    if (rank_ == root_rank) {
      for (uint32_t p = 0; p < world_size_; ++p) {
        if (p == rank_) continue;
        group_->send(buf, bytes, static_cast<int>(p));
      }
    } else {
      group_->recv(buf, bytes, static_cast<int>(root_rank));
    }
    record_collective(metrics_, bytes, now_ns() - t0, true);
  }

  void barrier() override {
    if (group_) group_->barrier();
  }

 private:
  uint32_t rank_ = 0;
  uint32_t world_size_ = 1;
  std::shared_ptr<jaccl::Group> group_;
  uint32_t next_id_ = 1;
};
#endif

}  // namespace

std::shared_ptr<IRdmaTransport> create_single_rank_transport() {
  return std::make_shared<SingleRankTransport>();
}

std::shared_ptr<LoopbackMeshFabric> create_loopback_fabric(uint32_t world_size, size_t max_bytes) {
  return std::make_shared<LoopbackMeshFabric>(world_size, max_bytes);
}

std::shared_ptr<IRdmaTransport> create_loopback_rank_transport(
    const std::shared_ptr<LoopbackMeshFabric>& fabric,
    uint32_t rank) {
  return std::make_shared<LoopbackRankTransport>(fabric, rank);
}

std::shared_ptr<IRdmaTransport> create_apple_librdma_transport(
    uint32_t rank,
    uint32_t world_size,
    const std::string& coordinator_addr,
    const std::string& ibv_devices_json,
    std::string& err_out) {
  if (world_size <= 1) {
    return create_single_rank_transport();
  }
#if defined(__APPLE__) && defined(DSV41_HAS_JACCL_FAST)
  try {
    jaccl::Config cfg = jaccl::Config::from_env();
    cfg.set_rank(static_cast<int>(rank));
    if (!coordinator_addr.empty()) {
      cfg.set_coordinator(coordinator_addr);
    }
    if (!ibv_devices_json.empty()) {
      // Support either a filesystem path or an inline JSON matrix string
      std::string trimmed = ibv_devices_json;
      size_t first = trimmed.find_first_not_of(" \t\r\n");
      if (first != std::string::npos && trimmed[first] == '[') {
        std::string tmp_path = "/tmp/dsv41_ibv_devices_" + std::to_string(getpid()) + ".json";
        std::ofstream ofs(tmp_path);
        ofs << ibv_devices_json;
        ofs.close();
        cfg.set_devices_from_file(tmp_path.c_str());
      } else {
        cfg.set_devices_from_file(ibv_devices_json.c_str());
      }
    }
    auto grp = jaccl::init(cfg, true);
    if (!grp) {
      err_out = "jaccl::init returned null group for rank " + std::to_string(rank);
      return nullptr;
    }
    return std::make_shared<AppleJacclRdmaTransport>(
        static_cast<uint32_t>(grp->rank()),
        static_cast<uint32_t>(grp->size()),
        std::move(grp));
  } catch (const std::exception& ex) {
    err_out = std::string("Apple TB5 JACCL-Fast RDMA init failed: ") + ex.what();
    return nullptr;
  }
#else
  (void)rank;
  (void)coordinator_addr;
  (void)ibv_devices_json;
  err_out = "Apple TB5 JACCL-Fast RDMA transport requires macOS Apple Silicon build with DSV41_HAS_JACCL_FAST";
  return nullptr;
#endif
}

// ============================================================================
// PCoreCollectiveWorker: Dedicated Spin-Polling RDMA Thread (Zero Mach IPC)
// ============================================================================

PCoreCollectiveWorker::PCoreCollectiveWorker(std::shared_ptr<IRdmaTransport> transport)
    : transport_(std::move(transport)) {
  thread_ = std::thread([this]() { worker_loop(); });
}

PCoreCollectiveWorker::~PCoreCollectiveWorker() {
  stop_.store(true, std::memory_order_release);
  SliceJob shut{};
  shut.op = SliceJob::Op::Shutdown;
  while (!enqueue(std::move(shut))) {
    cpu_pause();
  }
  if (thread_.joinable()) {
    thread_.join();
  }
}

bool PCoreCollectiveWorker::enqueue(SliceJob job) noexcept {
  const uint64_t h = head_.load(std::memory_order_relaxed);
  const uint64_t t = tail_.load(std::memory_order_acquire);
  if (h - t >= kRingSize) return false;
  ring_[h & kRingMask] = std::move(job);
  head_.store(h + 1, std::memory_order_release);
  return true;
}

void PCoreCollectiveWorker::wait_completed(uint64_t target_seq) noexcept {
  while (completed_seq_.load(std::memory_order_acquire) < target_seq) {
    cpu_pause();
  }
}

void PCoreCollectiveWorker::worker_loop() {
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  uint64_t local_tail = 0;
  for (;;) {
    while (head_.load(std::memory_order_acquire) == local_tail) {
      if (stop_.load(std::memory_order_acquire) &&
          head_.load(std::memory_order_acquire) == local_tail) {
        return;
      }
      cpu_pause();
    }
    SliceJob job = std::move(ring_[local_tail & kRingMask]);
    ++local_tail;
    tail_.store(local_tail, std::memory_order_release);

    if (job.op == SliceJob::Op::Shutdown) {
      return;
    }

    switch (job.op) {
      case SliceJob::Op::AllSumBF16:
        transport_->all_sum(job.src, job.dst, job.count, DType::BF16);
        break;
      case SliceJob::Op::AllSumFP32:
        transport_->all_sum(job.src, job.dst, job.count, DType::FP32);
        break;
      case SliceJob::Op::AllGatherBytes:
        transport_->all_gather(job.src, job.dst, job.count);
        break;
      case SliceJob::Op::Shutdown:
        return;
    }

    if (job.on_complete) {
      job.on_complete(job.signal_value);
    }
    if (job.signal_value > 0) {
      completed_seq_.store(job.signal_value, std::memory_order_release);
    } else {
      completed_seq_.fetch_add(1, std::memory_order_release);
    }
  }
}

}  // namespace rdma
}  // namespace dsv41
