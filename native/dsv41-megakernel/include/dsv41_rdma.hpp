#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace dsv41 {
namespace rdma {

enum class DType : uint8_t {
  BF16 = 0,
  FP32 = 1,
  INT32 = 2,
  BYTES = 3,
};

struct CollectiveMetrics {
  std::atomic<uint64_t> count{0};
  std::atomic<uint64_t> total_bytes{0};
  std::atomic<uint64_t> total_ns{0};
  std::atomic<uint64_t> max_ns{0};
  std::atomic<uint64_t> zero_copy_hits{0};
  std::atomic<uint64_t> overlapped_slices{0};

  double mean_us() const noexcept {
    const uint64_t c = count.load(std::memory_order_relaxed);
    return c ? (static_cast<double>(total_ns.load(std::memory_order_relaxed)) / (1000.0 * static_cast<double>(c))) : 0.0;
  }
};

// Handle for an external MTLStorageModeShared buffer registered ONCE with ibv_reg_mr
// so RDMA sends/receives DIRECTLY from/to GPU unified memory with ZERO memcpy!
struct ExternalMemoryHandle {
  void* ptr = nullptr;
  size_t bytes = 0;
  uint32_t handle_id = 0;
  bool zero_copy_registered = false;
};

class IRdmaTransport {
 public:
  virtual ~IRdmaTransport() = default;

  virtual uint32_t rank() const noexcept = 0;
  virtual uint32_t world_size() const noexcept = 0;
  virtual const char* transport_name() const noexcept = 0;

  // Register an external 16KB-page-aligned MTLStorageModeShared buffer for zero-copy RDMA.
  virtual ExternalMemoryHandle register_external_buffer(void* ptr, size_t bytes) = 0;
  virtual void deregister_external_buffer(const ExternalMemoryHandle& h) = 0;

  // Rank-ordered all_sum (directly reading send_buf and writing recv_buf).
  // When send_buf/recv_buf lie inside registered external MRs, Apple librdma sends/recvs
  // directly out of GPU unified memory without memcpy.
  virtual void all_sum(
      const void* send_buf,
      void* recv_buf,
      size_t num_elems,
      DType dtype) = 0;

  // All-gather of fixed-size per-rank payloads (used for 8B greedy argmax or tiny top-K+LSE).
  virtual void all_gather(
      const void* send_buf,
      void* recv_buf,
      size_t bytes_per_rank) = 0;

  // Root-to-all broadcast (used for Rank 0 -> Ranks 1..N StepControlPacket lockstep).
  virtual void broadcast(
      void* buf,
      size_t bytes,
      uint32_t root_rank = 0) = 0;

  virtual void barrier() = 0;

  const CollectiveMetrics& metrics() const noexcept { return metrics_; }
  void reset_metrics() noexcept {
    metrics_.count.store(0, std::memory_order_relaxed);
    metrics_.total_bytes.store(0, std::memory_order_relaxed);
    metrics_.total_ns.store(0, std::memory_order_relaxed);
    metrics_.max_ns.store(0, std::memory_order_relaxed);
    metrics_.zero_copy_hits.store(0, std::memory_order_relaxed);
    metrics_.overlapped_slices.store(0, std::memory_order_relaxed);
  }

 protected:
  CollectiveMetrics metrics_;
};

// 1-rank no-op transport (single Mac / unit test)
std::shared_ptr<IRdmaTransport> create_single_rank_transport();

// Multi-rank in-process shared-memory full-mesh transport for real 6-thread TP=6
// stress & numerical-equivalence verification (works identically on Linux & macOS!)
struct LoopbackMeshFabric;
std::shared_ptr<LoopbackMeshFabric> create_loopback_fabric(uint32_t world_size, size_t max_bytes = 4 * 1024 * 1024);
std::shared_ptr<IRdmaTransport> create_loopback_rank_transport(
    const std::shared_ptr<LoopbackMeshFabric>& fabric,
    uint32_t rank);

// Native Apple Silicon TB5 librdma transport (UC, MTU-4096, fe80:: GID, <= 3.0 MiB Apple RQ cap,
// zero-copy external MR registration for MTLStorageModeShared buffers).
// Falls back cleanly with an explanatory error on non-macOS hosts.
std::shared_ptr<IRdmaTransport> create_apple_librdma_transport(
    uint32_t rank,
    uint32_t world_size,
    const std::string& coordinator_addr,
    const std::string& ibv_devices_json,
    std::string& err_out);

// ============================================================================
// Dedicated P-Core Spin-Polling Collective Worker (supports Dual-Slice Overlap)
// Eliminates Mach IPC / MTLSharedEventListener wakeup latency (~181-300 us -> ~2-4 us)
// ============================================================================

struct SliceJob {
  enum class Op : uint8_t {
    AllSumBF16 = 0,
    AllSumFP32 = 1,
    AllGatherBytes = 2,
    Shutdown = 3,
  };
  Op op = Op::AllSumBF16;
  const void* src = nullptr;
  void* dst = nullptr;
  size_t count = 0;          // Elements for AllSum, bytes_per_rank for AllGather
  uint64_t signal_value = 0; // Value to signal back to GPU event/mailbox upon completion
  std::function<void(uint64_t)> on_complete;
};

class PCoreCollectiveWorker {
 public:
  explicit PCoreCollectiveWorker(std::shared_ptr<IRdmaTransport> transport);
  ~PCoreCollectiveWorker();

  PCoreCollectiveWorker(const PCoreCollectiveWorker&) = delete;
  PCoreCollectiveWorker& operator=(const PCoreCollectiveWorker&) = delete;

  // Lock-free SPSC enqueue from GPU poll loop (returns false only if ring full)
  bool enqueue(SliceJob job) noexcept;

  // Wait until completed_seq >= target (tight spin with CPU yield)
  void wait_completed(uint64_t target_seq) noexcept;

  uint64_t completed_seq() const noexcept {
    return completed_seq_.load(std::memory_order_acquire);
  }

 private:
  void worker_loop();

  static constexpr size_t kRingSize = 64;  // power of 2
  static constexpr size_t kRingMask = kRingSize - 1;

  std::shared_ptr<IRdmaTransport> transport_;
  std::array<SliceJob, kRingSize> ring_{};
  alignas(128) std::atomic<uint64_t> head_{0};
  alignas(128) std::atomic<uint64_t> tail_{0};
  alignas(128) std::atomic<uint64_t> completed_seq_{0};
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

}  // namespace rdma
}  // namespace dsv41
