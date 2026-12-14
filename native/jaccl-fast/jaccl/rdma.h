// JACCL-Fast v3 — Ultra-Fast RDMA Core (IBV_MTU_4096, IBV_SEND_INLINE, Zero-Hash Arena)
#pragma once

#include <infiniband/verbs.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "jaccl/tcp.h"

constexpr const char* IBV_TAG = "[jaccl-fast]";
constexpr int SEND_WR = 1;
constexpr int RECV_WR = 2;
constexpr int MAX_SEND_WR = 256;
constexpr int MAX_RECV_WR = 256;
constexpr int BUFFER_SIZES = 8;
constexpr int NUM_BUFFERS = 2;
constexpr int FRAME_SIZE = 4096;

namespace {

template <typename T, typename = void>
struct is_container : std::false_type {};

template <typename T>
struct is_container<
    T,
    std::void_t<typename T::value_type, typename T::iterator>>
    : std::true_type {};

inline std::pair<int, int64_t> buffer_size_from_message(int64_t msg) {
  if (__builtin_available(macOS 26.3, iOS 26.3, tvOS 26.3, visionOS 26.3, *)) {
    for (int k = BUFFER_SIZES - 1; k > 0; k--) {
      if (msg >= FRAME_SIZE * (1 << k)) {
        return {k, FRAME_SIZE * (1 << k)};
      }
    }
  }
  return {0, FRAME_SIZE};
}

} // namespace

namespace jaccl {

// Runtime-tunable transport settings (read once at init, zero hot-path overhead)
struct FastTransportTuning {
  uint32_t max_inline_bytes = 0;      // JACCL_MAX_INLINE (default 0: Apple librdma UC requires registered MR)
  int prepost_depth = 0;              // JACCL_PREPOST_DEPTH (default 0: exact-length dynamic recv required by Apple librdma UC)
  size_t slot_bytes = 512 * 1024;     // JACCL_SLOT_BYTES (default 512 KiB; 6x512 KiB = 3.0 MiB < 3.5 MiB Apple RQ cap)
  size_t scatter_threshold = 131072;  // JACCL_SCATTER_THRESHOLD (default 128 KiB)
  int forced_mtu = 0;                 // JACCL_PATH_MTU (0=auto active_mtu, or 1024/2048/4096)
  int forced_gid_index = -1;          // JACCL_GID_INDEX (-1=auto link-local IPv6 -> IPv4)
};

const FastTransportTuning& transport_tuning();

struct IBVWrapper {
  IBVWrapper();
  bool is_available() {
    return librdma_handle_ != nullptr;
  }

  ibv_device** (*get_device_list)(int*);
  const char* (*get_device_name)(ibv_device*);
  ibv_context* (*open_device)(ibv_device*);
  void (*free_device_list)(ibv_device**);
  int (*close_device)(ibv_context*);

  ibv_pd* (*alloc_pd)(ibv_context*);
  ibv_qp* (*create_qp)(ibv_pd*, ibv_qp_init_attr*);
  ibv_cq* (*create_cq)(ibv_context*, int, void*, ibv_comp_channel*, int);
  int (*destroy_cq)(ibv_cq*);
  int (*destroy_qp)(ibv_qp*);
  int (*dealloc_pd)(ibv_pd*);

  int (*query_port)(ibv_context*, uint8_t, ibv_port_attr*);
  int (*query_gid)(ibv_context*, uint8_t, int, ibv_gid*);
  int (*modify_qp)(ibv_qp*, ibv_qp_attr*, int);
  ibv_mr* (*reg_mr)(ibv_pd*, void*, size_t, int);
  int (*dereg_mr)(ibv_mr*);

 private:
  void* librdma_handle_;
};

IBVWrapper& ibv();

struct Destination {
  int local_id;
  int queue_pair_number;
  int packet_sequence_number;
  ibv_gid global_identifier;
};

/**
 * ABI-compatible SharedBuffer (kept for external callers such as rdma_latency).
 */
class SharedBuffer {
 public:
  SharedBuffer(size_t num_bytes);
  SharedBuffer(SharedBuffer&& b);
  ~SharedBuffer();

  SharedBuffer(const SharedBuffer&) = delete;
  SharedBuffer& operator=(const SharedBuffer&) = delete;

  void register_to_protection_domain(ibv_pd* protection_domain);

  size_t size() const {
    return num_bytes_;
  }

  uint32_t local_key(ibv_pd* protection_domain) const {
    return memory_regions_.at(protection_domain)->lkey;
  }

  ibv_sge to_scatter_gather_entry(ibv_pd* protection_domain) const {
    ibv_sge entry;
    entry.addr = reinterpret_cast<uintptr_t>(data_);
    entry.length = static_cast<uint32_t>(size());
    entry.lkey = local_key(protection_domain);
    return entry;
  }

  template <typename T>
  T* data() {
    return static_cast<T*>(data_);
  }

  template <typename T>
  T* begin() {
    return static_cast<T*>(data_);
  }

  template <typename T>
  T* end() {
    return static_cast<T*>(data_) + size() / sizeof(T);
  }

 private:
  void* data_;
  size_t num_bytes_;
  std::unordered_map<ibv_pd*, ibv_mr*> memory_regions_;
};

/**
 * Single contiguous 16KB-page-aligned registered memory arena.
 * Eliminates unordered_map hashing and reduces MR count from 48/port to 1-2/port.
 */
class FastArena {
 public:
  FastArena() : data_(nullptr), num_bytes_(0) {}
  explicit FastArena(size_t num_bytes);
  FastArena(FastArena&& other) noexcept;
  FastArena& operator=(FastArena&& other) noexcept;
  ~FastArena();

  FastArena(const FastArena&) = delete;
  FastArena& operator=(const FastArena&) = delete;

  // Register this arena to a PD and return the raw lkey directly for flat caching.
  uint32_t register_pd(ibv_pd* pd);

  char* base() const noexcept { return static_cast<char*>(data_); }
  size_t bytes() const noexcept { return num_bytes_; }

 private:
  void release();
  void* data_;
  size_t num_bytes_;
  std::vector<ibv_mr*> mrs_;
};

struct Connection {
  ibv_context* ctx;
  ibv_pd* protection_domain;
  ibv_cq* completion_queue;
  ibv_qp* queue_pair;
  Destination src;
  int source_gid_index_ = 0;
  uint32_t max_inline_data_ = 0;
  ibv_mtu active_mtu_ = IBV_MTU_4096;

  Connection(ibv_context* ctx_);
  Connection(Connection&& c);

  Connection(const Connection&) = delete;
  Connection& operator=(Connection&) = delete;

  ~Connection();
  void allocate_protection_domain();
  void create_completion_queue(int num_entries);
  void create_queue_pair();

  const Destination& info();
  void queue_pair_init();
  void queue_pair_rtr(const Destination& dst);
  void queue_pair_rts();

  // Zero-hash raw fast path (used by JACCL-Fast Mesh & Ring engines)
  inline void post_send_raw(
      uintptr_t addr,
      uint32_t length,
      uint32_t lkey,
      uint64_t work_request_id) const {
    ibv_sge sge;
    sge.addr = addr;
    sge.length = length;
    sge.lkey = lkey;

    ibv_send_wr wr;
    wr.wr_id = work_request_id;
    wr.next = nullptr;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED |
        ((length <= max_inline_data_) ? IBV_SEND_INLINE : 0u);

    ibv_send_wr* bad = nullptr;
    if (int status = ibv_post_send(queue_pair, &wr, &bad);
        __builtin_expect(status != 0, 0)) {
      std::ostringstream msg;
      msg << "[jaccl-fast] Send failed with error code " << status
          << " (len=" << length << ")";
      throw std::runtime_error(msg.str());
    }
  }

  inline void post_recv_raw(
      uintptr_t addr,
      uint32_t length,
      uint32_t lkey,
      uint64_t work_request_id) const {
    ibv_sge sge;
    sge.addr = addr;
    sge.length = length;
    sge.lkey = lkey;

    ibv_recv_wr wr;
    wr.wr_id = work_request_id;
    wr.next = nullptr;
    wr.sg_list = &sge;
    wr.num_sge = 1;

    ibv_recv_wr* bad = nullptr;
    if (int status = ibv_post_recv(queue_pair, &wr, &bad);
        __builtin_expect(status != 0, 0)) {
      std::ostringstream msg;
      msg << "[jaccl-fast] Recv failed with error code " << status
          << " (len=" << length << ")";
      throw std::runtime_error(msg.str());
    }
  }

  // ABI-compatible SharedBuffer overloads (with optional exact length)
  void post_send(
      const SharedBuffer& buff,
      uint64_t work_request_id,
      uint32_t length = 0) {
    auto entry = buff.to_scatter_gather_entry(protection_domain);
    if (length) {
      if (length > entry.length) {
        throw std::invalid_argument("RDMA length exceeds registered buffer");
      }
      entry.length = length;
    }
    post_send_raw(entry.addr, entry.length, entry.lkey, work_request_id);
  }

  void post_recv(
      const SharedBuffer& buff,
      uint64_t work_request_id,
      uint32_t length = 0) {
    auto entry = buff.to_scatter_gather_entry(protection_domain);
    if (length) {
      if (length > entry.length) {
        throw std::invalid_argument("RDMA length exceeds registered buffer");
      }
      entry.length = length;
    }
    post_recv_raw(entry.addr, entry.length, entry.lkey, work_request_id);
  }

  inline int poll(int num_completions, ibv_wc* work_completions) const {
    return ibv_poll_cq(completion_queue, num_completions, work_completions);
  }
};

std::vector<Connection> create_connections(
    const std::vector<std::string>& device_names);

inline int poll(
    std::span<const Connection> connections,
    int num_completions,
    ibv_wc* work_completions) {
  int completions = 0;
  for (auto& c : connections) {
    if (c.ctx == nullptr) continue;
    if (completions >= num_completions) return completions;
    int n = ibv_poll_cq(
        c.completion_queue,
        num_completions - completions,
        work_completions + completions);
    if (n < 0) return n;
    completions += n;
  }
  return completions;
}

inline int poll(
    std::span<const Connection> connections_1,
    std::span<const Connection> connections_2,
    int num_completions,
    ibv_wc* work_completions) {
  int completions = 0;
  int n1 = poll(connections_1, num_completions, work_completions);
  if (n1 < 0) return n1;
  completions += n1;
  if (completions < num_completions) {
    int n2 = poll(
        connections_2,
        num_completions - completions,
        work_completions + completions);
    if (n2 < 0) return n2;
    completions += n2;
  }
  return completions;
}

using AllGatherFn =
    std::function<void(const char* src, char* dst, size_t n_bytes)>;

class TCPAllGather {
 public:
  TCPAllGather(int rank, int size, const char* addr);
  TCPAllGather(const TCPAllGather&) = delete;
  TCPAllGather(TCPAllGather&&) = delete;
  TCPAllGather& operator=(const TCPAllGather&) = delete;
  TCPAllGather& operator=(TCPAllGather&&) = delete;

  void operator()(const char* src, char* dst, size_t n_bytes);

 private:
  int rank_;
  int size_;
  std::vector<TCPSocket> sockets_;
  std::mutex mutex_;
};

class SideChannel {
 public:
  SideChannel(int rank, int size, AllGatherFn agf);
  SideChannel(SideChannel&& sc);
  SideChannel(const SideChannel&) = delete;
  SideChannel& operator=(const SideChannel&) = delete;

  template <typename T>
  std::vector<T> all_gather(const T& v) {
    std::vector<T> result(size_);
    if constexpr (is_container<T>::value) {
      using U = typename T::value_type;
      auto lengths = all_gather<int>(static_cast<int>(v.size()));
      auto max_len = *std::max_element(lengths.begin(), lengths.end());
      std::vector<U> buffer(static_cast<size_t>(max_len) * (size_ + 1));
      std::copy(v.begin(), v.end(), buffer.begin());
      all_gather_fn_(
          reinterpret_cast<const char*>(buffer.data()),
          reinterpret_cast<char*>(buffer.data() + max_len),
          static_cast<size_t>(max_len) * sizeof(U));
      for (int i = 0; i < size_; i++) {
        std::copy(
            buffer.begin() + (i + 1) * max_len,
            buffer.begin() + (i + 1) * max_len + lengths[i],
            std::inserter(result[i], result[i].end()));
      }
    } else {
      all_gather_fn_(
          reinterpret_cast<const char*>(&v),
          reinterpret_cast<char*>(result.data()),
          sizeof(T));
    }
    return result;
  }

  void barrier() {
    all_gather<int>(0);
    all_gather<int>(0);
  }

 private:
  int rank_;
  int size_;
  AllGatherFn all_gather_fn_;
};

} // namespace jaccl
