// JACCL-Fast v3 — Full-Mesh Ultra-Low-Latency Collective Engine
//
// Hardware-limit optimizations for Apple Silicon Thunderbolt 5 RDMA:
//  1. Flat cache-line-aligned PeerLink descriptors (zero std::unordered_map hashing).
//  2. Two contiguous 16KB-page-aligned FastArenas (1 private MR + 1 shared bcast MR/PD).
//  3. Pre-posted 6-deep 1 MiB persistent receive ring (zero post_recv on critical path,
//     mathematically zero RQ overrun on IBV_QPT_UC with PIPELINE=2 -> max 3 in-flight <= 6).
//  4. Exact-length wire transfers (zero power-of-2 padding or tail-fragmentation rounds).
//  5. IBV_SEND_INLINE for payloads <= 256 B (barriers, argmax gathers, control messages).
//  6. Single-register bitmask CQ polling with ARM64 yield + P-core QoS pinning.
//  7. Overlapped local copy while packets fly on Thunderbolt 5 + fused multi-way
//     rank-ordered ARM64 NEON reductions (1 cache pass, bit-exact with stock MLX).
#pragma once

#include <pthread.h>
#include <pthread/qos.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "jaccl/group.h"
#include "jaccl/neon_reduce.h"
#include "jaccl/rdma.h"
#include "jaccl/reduction_ops.h"
#include "jaccl/threadpool.h"

namespace jaccl {

namespace detail {

inline void pin_pcore_qos_once() {
  thread_local bool pinned = false;
  if (__builtin_expect(!pinned, 0)) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    pinned = true;
  }
}

inline std::atomic<int>& global_rdma_profile() {
  static std::atomic<int> profile{0};
  return profile;
}

inline constexpr uint64_t make_wr_id(int peer, int slot, uint32_t kind) noexcept {
  return (static_cast<uint64_t>(kind) << 16) |
         (static_cast<uint64_t>(slot & 0xFF) << 8) |
         static_cast<uint64_t>(peer & 0xFF);
}
inline constexpr int wr_peer(uint64_t id) noexcept { return static_cast<int>(id & 0xFF); }
inline constexpr int wr_slot(uint64_t id) noexcept { return static_cast<int>((id >> 8) & 0xFF); }
inline constexpr uint32_t wr_kind(uint64_t id) noexcept { return static_cast<uint32_t>((id >> 16) & 0xF); }

template <template <typename> class OpTmpl>
struct OpToTag;
template <> struct OpToTag<SumOp> { using type = simd::TagSum; };
template <> struct OpToTag<MaxOp> { using type = simd::TagMax; };
template <> struct OpToTag<MinOp> { using type = simd::TagMin; };

template <typename T, template <typename> class OpTmpl>
inline void reduce_multi_way_maybe_parallel(
    T* __restrict dst,
    const T* const* __restrict srcs,
    int n_ranks,
    size_t count,
    ThreadPool& pool,
    int max_threads) {
  if (count == 0) return;
  using Tag = typename OpToTag<OpTmpl>::type;
  OpTmpl<T> op;

  const size_t total_bytes = count * sizeof(T);
  if (total_bytes < (512u * 1024u) || max_threads <= 1) {
    simd::fused_reduce_multi<T, Tag>(srcs, n_ranks, dst, count, op);
    return;
  }

  const int threads = std::min(4, max_threads);
  const size_t chunk = (((count + threads - 1) / threads) + 63u) & ~size_t(63u);
  pool.run_parallel(threads, [&](int tid) {
    const size_t beg = static_cast<size_t>(tid) * chunk;
    if (beg >= count) return;
    const size_t end = std::min(count, beg + chunk);
    const T* local_srcs[64];
    for (int r = 0; r < n_ranks; ++r) {
      local_srcs[r] = srcs[r] + beg;
    }
    simd::fused_reduce_multi<T, Tag>(local_srcs, n_ranks, dst + beg, end - beg, op);
  });
}

} // namespace detail

class MeshGroupImpl {
 public:
  static constexpr int MAX_RANKS = 64;
  static constexpr int PIPELINE = 2;

  struct alignas(128) PeerLink {
    ibv_qp* qp = nullptr;
    ibv_cq* cq = nullptr;
    uint32_t priv_lkey = 0;
    uint32_t bcast_lkey = 0;
    uint32_t max_inline = 0;
    char* rx_base = nullptr;
    char* tx_base = nullptr;
    int active = 0;
  };

  MeshGroupImpl(
      int rank,
      int size,
      std::vector<Connection> connections,
      SideChannel side_channel)
      : rank_(rank),
        size_(size),
        connections_(std::move(connections)),
        side_channel_(std::move(side_channel)),
        pool_threads_(std::min(4, std::max(1, size))),
        pool_(static_cast<size_t>(std::max(0, pool_threads_ - 1))) {
    if (size_ > MAX_RANKS) {
      throw std::runtime_error("[jaccl-fast] MeshGroup supports up to 64 ranks");
    }

    const auto& tuning = transport_tuning();
    slot_bytes_ = tuning.slot_bytes;
    ring_depth_ = tuning.prepost_depth;
    default_scatter_threshold_ =
        (std::getenv("JACCL_SCATTER_THRESHOLD") != nullptr)
            ? tuning.scatter_threshold
            : ((size_ <= 6) ? size_t(128 * 1024) : size_t(96 * 1024));

    for (int i = 0; i < size_; i++) {
      if (i == rank_ && connections_[i].ctx != nullptr) {
        throw std::runtime_error("[jaccl-fast] Rank should not have a connection to itself");
      }
      if (i != rank_ && connections_[i].ctx == nullptr) {
        throw std::runtime_error("[jaccl-fast] Full mesh requires a connection to every peer");
      }
    }

    initialize();
  }

  ~MeshGroupImpl() {
    peer_arenas_.clear();
    bcast_arena_ = FastArena();
  }

  int rank() const { return rank_; }
  int size() const { return size_; }

  void initialize() {
    for (auto& conn : connections_) {
      if (conn.ctx == nullptr) continue;
      conn.allocate_protection_domain();
      conn.create_completion_queue(MAX_SEND_WR + MAX_RECV_WR);
      conn.create_queue_pair();
    }

    std::vector<Destination> info;
    info.reserve(size_);
    for (auto& conn : connections_) {
      info.emplace_back(conn.info());
    }
    auto all_infos = side_channel_.all_gather(info);

    for (int peer = 0; peer < size_; peer++) {
      if (peer == rank_) continue;
      connections_[peer].queue_pair_init();
      connections_[peer].queue_pair_rtr(all_infos[peer][rank_]);
      connections_[peer].queue_pair_rts();
    }

    const int rx_slots = std::max(ring_depth_, PIPELINE);
    const size_t priv_bytes = static_cast<size_t>(rx_slots + PIPELINE) * slot_bytes_;
    const size_t bcast_bytes = static_cast<size_t>(PIPELINE) * slot_bytes_;

    bcast_arena_ = FastArena(bcast_bytes);
    peer_arenas_.resize(size_);
    peers_.resize(size_);
    all_peers_mask_ = 0;

    for (int p = 0; p < size_; p++) {
      if (p == rank_) {
        peers_[p].active = 0;
        continue;
      }
      auto& conn = connections_[p];
      peer_arenas_[p] = FastArena(priv_bytes);

      PeerLink& link = peers_[p];
      link.qp = conn.queue_pair;
      link.cq = conn.completion_queue;
      link.priv_lkey = peer_arenas_[p].register_pd(conn.protection_domain);
      link.bcast_lkey = bcast_arena_.register_pd(conn.protection_domain);
      link.max_inline = conn.max_inline_data_;
      link.rx_base = peer_arenas_[p].base();
      link.tx_base = peer_arenas_[p].base() + static_cast<size_t>(rx_slots) * slot_bytes_;
      link.active = 1;

      all_peers_mask_ |= (uint64_t(1) << p);
      peer_list_.push_back(p);
    }

    side_channel_.barrier();

    if (ring_depth_ > 0) {
      for (int p : peer_list_) {
        const PeerLink& link = peers_[p];
        for (int s = 0; s < ring_depth_; s++) {
          post_recv_link(
              link,
              reinterpret_cast<uintptr_t>(link.rx_base + static_cast<size_t>(s) * slot_bytes_),
              static_cast<uint32_t>(slot_bytes_),
              link.priv_lkey,
              detail::make_wr_id(p, s, RECV_WR));
        }
      }
      side_channel_.barrier();
    }
  }

  inline void post_send_link(
      const PeerLink& link,
      uintptr_t addr,
      uint32_t len,
      uint32_t lkey,
      uint64_t wr_id) const {
    ibv_sge sge;
    sge.addr = addr;
    sge.length = len;
    sge.lkey = lkey;

    ibv_send_wr wr;
    wr.wr_id = wr_id;
    wr.next = nullptr;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = IBV_WR_SEND;
    wr.send_flags = IBV_SEND_SIGNALED |
        ((len <= link.max_inline) ? IBV_SEND_INLINE : 0u);

    ibv_send_wr* bad = nullptr;
    if (int rc = ibv_post_send(link.qp, &wr, &bad); __builtin_expect(rc != 0, 0)) {
      std::ostringstream msg;
      msg << "[jaccl-fast] ibv_post_send failed rc=" << rc << " len=" << len;
      throw std::runtime_error(msg.str());
    }
  }

  inline void post_recv_link(
      const PeerLink& link,
      uintptr_t addr,
      uint32_t len,
      uint32_t lkey,
      uint64_t wr_id) const {
    ibv_sge sge;
    sge.addr = addr;
    sge.length = len;
    sge.lkey = lkey;

    ibv_recv_wr wr;
    wr.wr_id = wr_id;
    wr.next = nullptr;
    wr.sg_list = &sge;
    wr.num_sge = 1;

    ibv_recv_wr* bad = nullptr;
    if (int rc = ibv_post_recv(link.qp, &wr, &bad); __builtin_expect(rc != 0, 0)) {
      std::ostringstream msg;
      msg << "[jaccl-fast] ibv_post_recv failed rc=" << rc << " len=" << len;
      throw std::runtime_error(msg.str());
    }
  }

  inline void check_wc(const ibv_wc& wc) const {
    if (__builtin_expect(wc.status != IBV_WC_SUCCESS, 0)) {
      std::ostringstream msg;
      msg << "[jaccl-fast] RDMA completion failed: status=" << wc.status
          << " peer=" << detail::wr_peer(wc.wr_id)
          << " slot=" << detail::wr_slot(wc.wr_id)
          << " kind=" << detail::wr_kind(wc.wr_id);
      throw std::runtime_error(msg.str());
    }
  }

  inline char* bcast_slot_ptr(int slot) const noexcept {
    return bcast_arena_.base() + static_cast<size_t>(slot) * slot_bytes_;
  }

  inline char* peer_rx_ptr(int peer, int slot) const noexcept {
    return peers_[peer].rx_base + static_cast<size_t>(slot) * slot_bytes_;
  }

  inline char* peer_tx_ptr(int peer, int slot) const noexcept {
    return peers_[peer].tx_base + static_cast<size_t>(slot) * slot_bytes_;
  }

  inline size_t effective_scatter_threshold() const noexcept {
    int prof = detail::global_rdma_profile().load(std::memory_order_relaxed);
    if (prof == 1) return 256u * 1024u;
    if (prof == 2) return 32u * 1024u;
    return default_scatter_threshold_;
  }

  inline void rearm_rx_slot(int peer, int slot) {
    if (ring_depth_ > 0) {
      const PeerLink& link = peers_[peer];
      post_recv_link(
          link,
          reinterpret_cast<uintptr_t>(peer_rx_ptr(peer, slot)),
          static_cast<uint32_t>(slot_bytes_),
          link.priv_lkey,
          detail::make_wr_id(peer, slot, RECV_WR));
    }
  }

  inline void post_dynamic_recvs_all(int slot, uint32_t len) {
    if (ring_depth_ == 0) {
      for (int p : peer_list_) {
        const PeerLink& link = peers_[p];
        post_recv_link(
            link,
            reinterpret_cast<uintptr_t>(peer_rx_ptr(p, slot)),
            len,
            link.priv_lkey,
            detail::make_wr_id(p, slot, RECV_WR));
      }
    }
  }

  template <typename T, template <typename> class OpTmpl>
  void all_reduce_direct_1phase(const T* in, T* out, size_t count) {
    const uint32_t n_bytes = static_cast<uint32_t>(count * sizeof(T));
    char* tx_buf = bcast_slot_ptr(0);

    post_dynamic_recvs_all(0, n_bytes);
    std::memcpy(tx_buf, in, n_bytes);

    const uintptr_t tx_addr = reinterpret_cast<uintptr_t>(tx_buf);
    for (int p : peer_list_) {
      const PeerLink& link = peers_[p];
      post_send_link(
          link, tx_addr, n_bytes, link.bcast_lkey, detail::make_wr_id(p, 0, SEND_WR));
    }

    uint64_t pending_rx = all_peers_mask_;
    uint64_t pending_tx = all_peers_mask_;
    int completed_rx_slot[MAX_RANKS];
    const T* src_ptrs[MAX_RANKS];
    src_ptrs[rank_] = reinterpret_cast<const T*>(tx_buf);

    ibv_wc wcs[8];

    while (pending_rx != 0) {
      bool progressed = false;
      uint64_t poll_mask = pending_rx | pending_tx;
      while (poll_mask) {
        int p = __builtin_ctzll(poll_mask);
        poll_mask &= (poll_mask - 1);
        int n = ibv_poll_cq(peers_[p].cq, 8, wcs);
        if (n > 0) {
          progressed = true;
          for (int i = 0; i < n; ++i) {
            check_wc(wcs[i]);
            uint32_t kind = detail::wr_kind(wcs[i].wr_id);
            int slot = detail::wr_slot(wcs[i].wr_id);
            if (kind == RECV_WR) {
              completed_rx_slot[p] = slot;
              src_ptrs[p] = reinterpret_cast<const T*>(peer_rx_ptr(p, slot));
              pending_rx &= ~(uint64_t(1) << p);
            } else {
              pending_tx &= ~(uint64_t(1) << p);
            }
          }
        }
      }
      if (!progressed) cpu_pause();
    }

    detail::reduce_multi_way_maybe_parallel<T, OpTmpl>(
        out, src_ptrs, size_, count, pool_, pool_threads_);

    if (ring_depth_ > 0) {
      for (int p : peer_list_) {
        rearm_rx_slot(p, completed_rx_slot[p]);
      }
    }

    while (pending_tx != 0) {
      bool progressed = false;
      uint64_t poll_mask = pending_tx;
      while (poll_mask) {
        int p = __builtin_ctzll(poll_mask);
        poll_mask &= (poll_mask - 1);
        int n = ibv_poll_cq(peers_[p].cq, 8, wcs);
        if (n > 0) {
          progressed = true;
          for (int i = 0; i < n; ++i) {
            check_wc(wcs[i]);
            if (detail::wr_kind(wcs[i].wr_id) == SEND_WR) {
              pending_tx &= ~(uint64_t(1) << p);
            }
          }
        }
      }
      if (!progressed) cpu_pause();
    }
  }

  template <typename T, template <typename> class OpTmpl>
  void all_reduce_scatter_gather_2phase(const T* in, T* out, size_t total_count) {
    size_t stripe_start[MAX_RANKS];
    size_t stripe_len[MAX_RANKS];
    const size_t base_elems = total_count / static_cast<size_t>(size_);
    const size_t rem_elems = total_count % static_cast<size_t>(size_);
    size_t cursor = 0;
    for (int r = 0; r < size_; ++r) {
      stripe_start[r] = cursor;
      stripe_len[r] = base_elems + (static_cast<size_t>(r) < rem_elems ? 1u : 0u);
      cursor += stripe_len[r];
    }

    const size_t max_chunk_elems = slot_bytes_ / sizeof(T);
    const size_t max_stripe_elems = stripe_len[0];
    const size_t num_rounds = (max_stripe_elems + max_chunk_elems - 1) / max_chunk_elems;

    ibv_wc wcs[8];

    for (size_t round = 0; round < num_rounds; ++round) {
      const size_t elem_off = round * max_chunk_elems;

      const size_t my_chunk_elems =
          (elem_off < stripe_len[rank_])
              ? std::min(max_chunk_elems, stripe_len[rank_] - elem_off)
              : 0u;
      const uint32_t my_chunk_bytes = static_cast<uint32_t>(my_chunk_elems * sizeof(T));

      uint64_t p1_rx_mask = 0;
      uint64_t p1_tx_mask = 0;

      if (ring_depth_ == 0 && my_chunk_bytes > 0) {
        for (int p : peer_list_) {
          const PeerLink& link = peers_[p];
          post_recv_link(
              link,
              reinterpret_cast<uintptr_t>(peer_rx_ptr(p, 0)),
              my_chunk_bytes,
              link.priv_lkey,
              detail::make_wr_id(p, 0, RECV_WR));
        }
      }

      if (my_chunk_bytes > 0) {
        p1_rx_mask = all_peers_mask_;
      }

      for (int p : peer_list_) {
        const size_t peer_elems =
            (elem_off < stripe_len[p])
                ? std::min(max_chunk_elems, stripe_len[p] - elem_off)
                : 0u;
        if (peer_elems == 0) continue;
        const uint32_t peer_bytes = static_cast<uint32_t>(peer_elems * sizeof(T));
        char* tx_buf = peer_tx_ptr(p, 0);
        std::memcpy(tx_buf, in + stripe_start[p] + elem_off, peer_bytes);
        const PeerLink& link = peers_[p];
        post_send_link(
            link,
            reinterpret_cast<uintptr_t>(tx_buf),
            peer_bytes,
            link.priv_lkey,
            detail::make_wr_id(p, 0, SEND_WR));
        p1_tx_mask |= (uint64_t(1) << p);
      }

      int p1_rx_slot[MAX_RANKS];
      const T* src_ptrs[MAX_RANKS];
      src_ptrs[rank_] = in + stripe_start[rank_] + elem_off;

      while (p1_rx_mask != 0 || p1_tx_mask != 0) {
        bool progressed = false;
        uint64_t poll_mask = p1_rx_mask | p1_tx_mask;
        while (poll_mask) {
          int p = __builtin_ctzll(poll_mask);
          poll_mask &= (poll_mask - 1);
          int n = ibv_poll_cq(peers_[p].cq, 8, wcs);
          if (n > 0) {
            progressed = true;
            for (int i = 0; i < n; ++i) {
              check_wc(wcs[i]);
              uint32_t kind = detail::wr_kind(wcs[i].wr_id);
              int slot = detail::wr_slot(wcs[i].wr_id);
              if (kind == RECV_WR) {
                p1_rx_slot[p] = slot;
                src_ptrs[p] = reinterpret_cast<const T*>(peer_rx_ptr(p, slot));
                p1_rx_mask &= ~(uint64_t(1) << p);
              } else {
                p1_tx_mask &= ~(uint64_t(1) << p);
              }
            }
          }
        }
        if (!progressed) cpu_pause();
      }

      char* bcast_buf = bcast_slot_ptr(0);
      if (my_chunk_elems > 0) {
        detail::reduce_multi_way_maybe_parallel<T, OpTmpl>(
            reinterpret_cast<T*>(bcast_buf),
            src_ptrs,
            size_,
            my_chunk_elems,
            pool_,
            pool_threads_);
      }

      if (ring_depth_ > 0 && my_chunk_bytes > 0) {
        for (int p : peer_list_) {
          rearm_rx_slot(p, p1_rx_slot[p]);
        }
      }

      uint64_t p2_rx_mask = 0;
      uint64_t p2_tx_mask = 0;

      for (int p : peer_list_) {
        const size_t peer_elems =
            (elem_off < stripe_len[p])
                ? std::min(max_chunk_elems, stripe_len[p] - elem_off)
                : 0u;
        if (peer_elems > 0) {
          p2_rx_mask |= (uint64_t(1) << p);
          if (ring_depth_ == 0) {
            const PeerLink& link = peers_[p];
            post_recv_link(
                link,
                reinterpret_cast<uintptr_t>(peer_rx_ptr(p, 1)),
                static_cast<uint32_t>(peer_elems * sizeof(T)),
                link.priv_lkey,
                detail::make_wr_id(p, 1, RECV_WR));
          }
        }
      }

      if (my_chunk_bytes > 0) {
        const uintptr_t bcast_addr = reinterpret_cast<uintptr_t>(bcast_buf);
        for (int p : peer_list_) {
          const PeerLink& link = peers_[p];
          post_send_link(
              link,
              bcast_addr,
              my_chunk_bytes,
              link.bcast_lkey,
              detail::make_wr_id(p, 1, SEND_WR));
        }
        p2_tx_mask = all_peers_mask_;
        std::memcpy(out + stripe_start[rank_] + elem_off, bcast_buf, my_chunk_bytes);
      }

      while (p2_rx_mask != 0 || p2_tx_mask != 0) {
        bool progressed = false;
        uint64_t poll_mask = p2_rx_mask | p2_tx_mask;
        while (poll_mask) {
          int p = __builtin_ctzll(poll_mask);
          poll_mask &= (poll_mask - 1);
          int n = ibv_poll_cq(peers_[p].cq, 8, wcs);
          if (n > 0) {
            progressed = true;
            for (int i = 0; i < n; ++i) {
              check_wc(wcs[i]);
              uint32_t kind = detail::wr_kind(wcs[i].wr_id);
              int slot = detail::wr_slot(wcs[i].wr_id);
              if (kind == RECV_WR) {
                const size_t peer_elems =
                    std::min(max_chunk_elems, stripe_len[p] - elem_off);
                std::memcpy(
                    out + stripe_start[p] + elem_off,
                    peer_rx_ptr(p, slot),
                    peer_elems * sizeof(T));
                rearm_rx_slot(p, slot);
                p2_rx_mask &= ~(uint64_t(1) << p);
              } else {
                p2_tx_mask &= ~(uint64_t(1) << p);
              }
            }
          }
        }
        if (!progressed) cpu_pause();
      }
    }
  }

  template <typename T, template <typename> class OpTmpl>
  void all_reduce(const T* in, T* out, size_t count) {
    if (count == 0) return;
    if (size_ == 1) {
      if (in != out) std::memcpy(out, in, count * sizeof(T));
      return;
    }
    detail::pin_pcore_qos_once();

    const size_t n_bytes = count * sizeof(T);
    const size_t threshold = std::min(effective_scatter_threshold(), slot_bytes_);
    if (n_bytes <= threshold) {
      all_reduce_direct_1phase<T, OpTmpl>(in, out, count);
    } else {
      all_reduce_scatter_gather_2phase<T, OpTmpl>(in, out, count);
    }
  }

  void all_sum(const void* in, void* out, size_t n_bytes, int dtype) {
    switch (dtype) {
      case Dtype::Bool: all_reduce<bool, SumOp>(static_cast<const bool*>(in), static_cast<bool*>(out), n_bytes); break;
      case Dtype::UInt8: all_reduce<uint8_t, SumOp>(static_cast<const uint8_t*>(in), static_cast<uint8_t*>(out), n_bytes); break;
      case Dtype::UInt16: all_reduce<uint16_t, SumOp>(static_cast<const uint16_t*>(in), static_cast<uint16_t*>(out), n_bytes / 2); break;
      case Dtype::UInt32: all_reduce<uint32_t, SumOp>(static_cast<const uint32_t*>(in), static_cast<uint32_t*>(out), n_bytes / 4); break;
      case Dtype::UInt64: all_reduce<uint64_t, SumOp>(static_cast<const uint64_t*>(in), static_cast<uint64_t*>(out), n_bytes / 8); break;
      case Dtype::Int8: all_reduce<int8_t, SumOp>(static_cast<const int8_t*>(in), static_cast<int8_t*>(out), n_bytes); break;
      case Dtype::Int16: all_reduce<int16_t, SumOp>(static_cast<const int16_t*>(in), static_cast<int16_t*>(out), n_bytes / 2); break;
      case Dtype::Int32: all_reduce<int32_t, SumOp>(static_cast<const int32_t*>(in), static_cast<int32_t*>(out), n_bytes / 4); break;
      case Dtype::Int64: all_reduce<int64_t, SumOp>(static_cast<const int64_t*>(in), static_cast<int64_t*>(out), n_bytes / 8); break;
      case Dtype::Float16: all_reduce<float16_t, SumOp>(static_cast<const float16_t*>(in), static_cast<float16_t*>(out), n_bytes / 2); break;
      case Dtype::BFloat16: all_reduce<bfloat16_t, SumOp>(static_cast<const bfloat16_t*>(in), static_cast<bfloat16_t*>(out), n_bytes / 2); break;
      case Dtype::Float32: all_reduce<float, SumOp>(static_cast<const float*>(in), static_cast<float*>(out), n_bytes / 4); break;
      case Dtype::Float64: all_reduce<double, SumOp>(static_cast<const double*>(in), static_cast<double*>(out), n_bytes / 8); break;
      case Dtype::Complex64: all_reduce<complex64_t, SumOp>(static_cast<const complex64_t*>(in), static_cast<complex64_t*>(out), n_bytes / 8); break;
    }
  }

  void all_max(const void* in, void* out, size_t n_bytes, int dtype) {
    switch (dtype) {
      case Dtype::Bool: all_reduce<bool, MaxOp>(static_cast<const bool*>(in), static_cast<bool*>(out), n_bytes); break;
      case Dtype::UInt8: all_reduce<uint8_t, MaxOp>(static_cast<const uint8_t*>(in), static_cast<uint8_t*>(out), n_bytes); break;
      case Dtype::UInt16: all_reduce<uint16_t, MaxOp>(static_cast<const uint16_t*>(in), static_cast<uint16_t*>(out), n_bytes / 2); break;
      case Dtype::UInt32: all_reduce<uint32_t, MaxOp>(static_cast<const uint32_t*>(in), static_cast<uint32_t*>(out), n_bytes / 4); break;
      case Dtype::UInt64: all_reduce<uint64_t, MaxOp>(static_cast<const uint64_t*>(in), static_cast<uint64_t*>(out), n_bytes / 8); break;
      case Dtype::Int8: all_reduce<int8_t, MaxOp>(static_cast<const int8_t*>(in), static_cast<int8_t*>(out), n_bytes); break;
      case Dtype::Int16: all_reduce<int16_t, MaxOp>(static_cast<const int16_t*>(in), static_cast<int16_t*>(out), n_bytes / 2); break;
      case Dtype::Int32: all_reduce<int32_t, MaxOp>(static_cast<const int32_t*>(in), static_cast<int32_t*>(out), n_bytes / 4); break;
      case Dtype::Int64: all_reduce<int64_t, MaxOp>(static_cast<const int64_t*>(in), static_cast<int64_t*>(out), n_bytes / 8); break;
      case Dtype::Float16: all_reduce<float16_t, MaxOp>(static_cast<const float16_t*>(in), static_cast<float16_t*>(out), n_bytes / 2); break;
      case Dtype::BFloat16: all_reduce<bfloat16_t, MaxOp>(static_cast<const bfloat16_t*>(in), static_cast<bfloat16_t*>(out), n_bytes / 2); break;
      case Dtype::Float32: all_reduce<float, MaxOp>(static_cast<const float*>(in), static_cast<float*>(out), n_bytes / 4); break;
      case Dtype::Float64: all_reduce<double, MaxOp>(static_cast<const double*>(in), static_cast<double*>(out), n_bytes / 8); break;
      case Dtype::Complex64: throw std::runtime_error("[jaccl-fast] all_max not supported for complex64");
    }
  }

  void all_min(const void* in, void* out, size_t n_bytes, int dtype) {
    switch (dtype) {
      case Dtype::Bool: all_reduce<bool, MinOp>(static_cast<const bool*>(in), static_cast<bool*>(out), n_bytes); break;
      case Dtype::UInt8: all_reduce<uint8_t, MinOp>(static_cast<const uint8_t*>(in), static_cast<uint8_t*>(out), n_bytes); break;
      case Dtype::UInt16: all_reduce<uint16_t, MinOp>(static_cast<const uint16_t*>(in), static_cast<uint16_t*>(out), n_bytes / 2); break;
      case Dtype::UInt32: all_reduce<uint32_t, MinOp>(static_cast<const uint32_t*>(in), static_cast<uint32_t*>(out), n_bytes / 4); break;
      case Dtype::UInt64: all_reduce<uint64_t, MinOp>(static_cast<const uint64_t*>(in), static_cast<uint64_t*>(out), n_bytes / 8); break;
      case Dtype::Int8: all_reduce<int8_t, MinOp>(static_cast<const int8_t*>(in), static_cast<int8_t*>(out), n_bytes); break;
      case Dtype::Int16: all_reduce<int16_t, MinOp>(static_cast<const int16_t*>(in), static_cast<int16_t*>(out), n_bytes / 2); break;
      case Dtype::Int32: all_reduce<int32_t, MinOp>(static_cast<const int32_t*>(in), static_cast<int32_t*>(out), n_bytes / 4); break;
      case Dtype::Int64: all_reduce<int64_t, MinOp>(static_cast<const int64_t*>(in), static_cast<int64_t*>(out), n_bytes / 8); break;
      case Dtype::Float16: all_reduce<float16_t, MinOp>(static_cast<const float16_t*>(in), static_cast<float16_t*>(out), n_bytes / 2); break;
      case Dtype::BFloat16: all_reduce<bfloat16_t, MinOp>(static_cast<const bfloat16_t*>(in), static_cast<bfloat16_t*>(out), n_bytes / 2); break;
      case Dtype::Float32: all_reduce<float, MinOp>(static_cast<const float*>(in), static_cast<float*>(out), n_bytes / 4); break;
      case Dtype::Float64: all_reduce<double, MinOp>(static_cast<const double*>(in), static_cast<double*>(out), n_bytes / 8); break;
      case Dtype::Complex64: throw std::runtime_error("[jaccl-fast] all_min not supported for complex64");
    }
  }


  template <typename T>
  void sum_scatter_typed(const T* in, T* out, size_t out_count) {
    if (out_count == 0) return;
    if (size_ == 1) {
      if (in != out) std::memcpy(out, in, out_count * sizeof(T));
      return;
    }
    detail::pin_pcore_qos_once();
    const size_t max_chunk_elems = slot_bytes_ / sizeof(T);
    ibv_wc wcs[8];

    for (size_t off = 0; off < out_count; off += max_chunk_elems) {
      const size_t elems = std::min(max_chunk_elems, out_count - off);
      const uint32_t bytes = static_cast<uint32_t>(elems * sizeof(T));

      if (ring_depth_ == 0) {
        for (int p : peer_list_) {
          const PeerLink& link = peers_[p];
          post_recv_link(
              link,
              reinterpret_cast<uintptr_t>(peer_rx_ptr(p, 0)),
              bytes,
              link.priv_lkey,
              detail::make_wr_id(p, 0, RECV_WR));
        }
      }

      for (int p : peer_list_) {
        char* tx_buf = peer_tx_ptr(p, 0);
        std::memcpy(tx_buf, in + static_cast<size_t>(p) * out_count + off, bytes);
        const PeerLink& link = peers_[p];
        post_send_link(
            link,
            reinterpret_cast<uintptr_t>(tx_buf),
            bytes,
            link.priv_lkey,
            detail::make_wr_id(p, 0, SEND_WR));
      }

      uint64_t pending_rx = all_peers_mask_;
      uint64_t pending_tx = all_peers_mask_;
      int rx_slot[MAX_RANKS];
      const T* src_ptrs[MAX_RANKS];
      src_ptrs[rank_] = in + static_cast<size_t>(rank_) * out_count + off;

      while (pending_rx != 0) {
        bool prog = false;
        uint64_t mask = pending_rx | pending_tx;
        while (mask) {
          int p = __builtin_ctzll(mask);
          mask &= (mask - 1);
          int n = ibv_poll_cq(peers_[p].cq, 8, wcs);
          if (n > 0) {
            prog = true;
            for (int i = 0; i < n; ++i) {
              check_wc(wcs[i]);
              uint32_t kind = detail::wr_kind(wcs[i].wr_id);
              int slot = detail::wr_slot(wcs[i].wr_id);
              if (kind == RECV_WR) {
                rx_slot[p] = slot;
                src_ptrs[p] = reinterpret_cast<const T*>(peer_rx_ptr(p, slot));
                pending_rx &= ~(uint64_t(1) << p);
              } else {
                pending_tx &= ~(uint64_t(1) << p);
              }
            }
          }
        }
        if (!prog) cpu_pause();
      }

      detail::reduce_multi_way_maybe_parallel<T, SumOp>(
          out + off, src_ptrs, size_, elems, pool_, pool_threads_);

      if (ring_depth_ > 0) {
        for (int p : peer_list_) rearm_rx_slot(p, rx_slot[p]);
      }

      while (pending_tx != 0) {
        bool prog = false;
        uint64_t mask = pending_tx;
        while (mask) {
          int p = __builtin_ctzll(mask);
          mask &= (mask - 1);
          int n = ibv_poll_cq(peers_[p].cq, 8, wcs);
          if (n > 0) {
            prog = true;
            for (int i = 0; i < n; ++i) {
              check_wc(wcs[i]);
              if (detail::wr_kind(wcs[i].wr_id) == SEND_WR) {
                pending_tx &= ~(uint64_t(1) << p);
              }
            }
          }
        }
        if (!prog) cpu_pause();
      }
    }
  }

  void sum_scatter(const void* in, void* out, size_t n_bytes, int dtype) {
    switch (dtype) {
      case Dtype::Bool: sum_scatter_typed<bool>(static_cast<const bool*>(in), static_cast<bool*>(out), n_bytes); break;
      case Dtype::UInt8: sum_scatter_typed<uint8_t>(static_cast<const uint8_t*>(in), static_cast<uint8_t*>(out), n_bytes); break;
      case Dtype::UInt16: sum_scatter_typed<uint16_t>(static_cast<const uint16_t*>(in), static_cast<uint16_t*>(out), n_bytes / 2); break;
      case Dtype::UInt32: sum_scatter_typed<uint32_t>(static_cast<const uint32_t*>(in), static_cast<uint32_t*>(out), n_bytes / 4); break;
      case Dtype::UInt64: sum_scatter_typed<uint64_t>(static_cast<const uint64_t*>(in), static_cast<uint64_t*>(out), n_bytes / 8); break;
      case Dtype::Int8: sum_scatter_typed<int8_t>(static_cast<const int8_t*>(in), static_cast<int8_t*>(out), n_bytes); break;
      case Dtype::Int16: sum_scatter_typed<int16_t>(static_cast<const int16_t*>(in), static_cast<int16_t*>(out), n_bytes / 2); break;
      case Dtype::Int32: sum_scatter_typed<int32_t>(static_cast<const int32_t*>(in), static_cast<int32_t*>(out), n_bytes / 4); break;
      case Dtype::Int64: sum_scatter_typed<int64_t>(static_cast<const int64_t*>(in), static_cast<int64_t*>(out), n_bytes / 8); break;
      case Dtype::Float16: sum_scatter_typed<float16_t>(static_cast<const float16_t*>(in), static_cast<float16_t*>(out), n_bytes / 2); break;
      case Dtype::BFloat16: sum_scatter_typed<bfloat16_t>(static_cast<const bfloat16_t*>(in), static_cast<bfloat16_t*>(out), n_bytes / 2); break;
      case Dtype::Float32: sum_scatter_typed<float>(static_cast<const float*>(in), static_cast<float*>(out), n_bytes / 4); break;
      case Dtype::Float64: sum_scatter_typed<double>(static_cast<const double*>(in), static_cast<double*>(out), n_bytes / 8); break;
      case Dtype::Complex64: sum_scatter_typed<complex64_t>(static_cast<const complex64_t*>(in), static_cast<complex64_t*>(out), n_bytes / 8); break;
    }
  }

  void all_gather(const void* in_ptr, void* out_ptr, size_t n_bytes) {
    if (n_bytes == 0) return;
    const char* in = static_cast<const char*>(in_ptr);
    char* out = static_cast<char*>(out_ptr);
    if (size_ == 1) {
      if (in != out) std::memcpy(out, in, n_bytes);
      return;
    }
    detail::pin_pcore_qos_once();

    ibv_wc wcs[8];

    if (n_bytes <= slot_bytes_) {
      const uint32_t len = static_cast<uint32_t>(n_bytes);
      char* tx_buf = bcast_slot_ptr(0);

      post_dynamic_recvs_all(0, len);
      std::memcpy(tx_buf, in, len);

      const uintptr_t tx_addr = reinterpret_cast<uintptr_t>(tx_buf);
      for (int p : peer_list_) {
        const PeerLink& link = peers_[p];
        post_send_link(
            link, tx_addr, len, link.bcast_lkey, detail::make_wr_id(p, 0, SEND_WR));
      }

      char* my_dst = out + static_cast<size_t>(rank_) * n_bytes;
      if (my_dst != in) {
        std::memcpy(my_dst, tx_buf, len);
      }

      uint64_t pending_rx = all_peers_mask_;
      uint64_t pending_tx = all_peers_mask_;

      while (pending_rx != 0 || pending_tx != 0) {
        bool progressed = false;
        uint64_t poll_mask = pending_rx | pending_tx;
        while (poll_mask) {
          int p = __builtin_ctzll(poll_mask);
          poll_mask &= (poll_mask - 1);
          int n = ibv_poll_cq(peers_[p].cq, 8, wcs);
          if (n > 0) {
            progressed = true;
            for (int i = 0; i < n; ++i) {
              check_wc(wcs[i]);
              uint32_t kind = detail::wr_kind(wcs[i].wr_id);
              int slot = detail::wr_slot(wcs[i].wr_id);
              if (kind == RECV_WR) {
                std::memcpy(
                    out + static_cast<size_t>(p) * n_bytes,
                    peer_rx_ptr(p, slot),
                    len);
                rearm_rx_slot(p, slot);
                pending_rx &= ~(uint64_t(1) << p);
              } else {
                pending_tx &= ~(uint64_t(1) << p);
              }
            }
          }
        }
        if (!progressed) cpu_pause();
      }
      return;
    }

    size_t offset = 0;
    while (offset < n_bytes) {
      const uint32_t len = static_cast<uint32_t>(std::min(slot_bytes_, n_bytes - offset));
      char* tx_buf = bcast_slot_ptr(0);

      post_dynamic_recvs_all(0, len);
      std::memcpy(tx_buf, in + offset, len);

      const uintptr_t tx_addr = reinterpret_cast<uintptr_t>(tx_buf);
      for (int p : peer_list_) {
        const PeerLink& link = peers_[p];
        post_send_link(
            link, tx_addr, len, link.bcast_lkey, detail::make_wr_id(p, 0, SEND_WR));
      }

      char* my_dst = out + static_cast<size_t>(rank_) * n_bytes + offset;
      if (my_dst != in + offset) {
        std::memcpy(my_dst, tx_buf, len);
      }

      uint64_t pending_rx = all_peers_mask_;
      uint64_t pending_tx = all_peers_mask_;

      while (pending_rx != 0 || pending_tx != 0) {
        bool progressed = false;
        uint64_t poll_mask = pending_rx | pending_tx;
        while (poll_mask) {
          int p = __builtin_ctzll(poll_mask);
          poll_mask &= (poll_mask - 1);
          int n = ibv_poll_cq(peers_[p].cq, 8, wcs);
          if (n > 0) {
            progressed = true;
            for (int i = 0; i < n; ++i) {
              check_wc(wcs[i]);
              uint32_t kind = detail::wr_kind(wcs[i].wr_id);
              int slot = detail::wr_slot(wcs[i].wr_id);
              if (kind == RECV_WR) {
                std::memcpy(
                    out + static_cast<size_t>(p) * n_bytes + offset,
                    peer_rx_ptr(p, slot),
                    len);
                rearm_rx_slot(p, slot);
                pending_rx &= ~(uint64_t(1) << p);
              } else {
                pending_tx &= ~(uint64_t(1) << p);
              }
            }
          }
        }
        if (!progressed) cpu_pause();
      }
      offset += len;
    }
  }

  void send(const void* in_ptr, size_t n_bytes, int dst) {
    if (n_bytes == 0 || dst == rank_) return;
    detail::pin_pcore_qos_once();

    const char* in = static_cast<const char*>(in_ptr);
    const PeerLink& link = peers_[dst];
    ibv_wc wcs[8];

    size_t offset = 0;
    int in_flight = 0;
    int tx_idx = 0;

    while (offset < n_bytes || in_flight > 0) {
      while (offset < n_bytes && in_flight < PIPELINE) {
        const uint32_t len = static_cast<uint32_t>(std::min(slot_bytes_, n_bytes - offset));
        const int slot = tx_idx % PIPELINE;
        char* tx_buf = peer_tx_ptr(dst, slot);
        std::memcpy(tx_buf, in + offset, len);
        post_send_link(
            link,
            reinterpret_cast<uintptr_t>(tx_buf),
            len,
            link.priv_lkey,
            detail::make_wr_id(dst, slot, SEND_WR));
        offset += len;
        tx_idx++;
        in_flight++;
      }

      int n = ibv_poll_cq(link.cq, 8, wcs);
      if (n > 0) {
        for (int i = 0; i < n; ++i) {
          check_wc(wcs[i]);
          if (detail::wr_kind(wcs[i].wr_id) == SEND_WR) {
            in_flight--;
          }
        }
      } else {
        cpu_pause();
      }
    }
  }

  void recv(void* out_ptr, size_t n_bytes, int src) {
    if (n_bytes == 0 || src == rank_) return;
    detail::pin_pcore_qos_once();

    char* out = static_cast<char*>(out_ptr);
    const PeerLink& link = peers_[src];
    ibv_wc wcs[8];

    size_t rx_posted = 0;
    size_t rx_done = 0;
    int post_idx = 0;

    while (rx_done < n_bytes) {
      if (ring_depth_ == 0) {
        while (rx_posted < n_bytes && (rx_posted - rx_done) < PIPELINE * slot_bytes_) {
          const uint32_t len = static_cast<uint32_t>(std::min(slot_bytes_, n_bytes - rx_posted));
          const int slot = post_idx % PIPELINE;
          post_recv_link(
              link,
              reinterpret_cast<uintptr_t>(peer_rx_ptr(src, slot)),
              len,
              link.priv_lkey,
              detail::make_wr_id(src, slot, RECV_WR));
          rx_posted += len;
          post_idx++;
        }
      }

      int n = ibv_poll_cq(link.cq, 8, wcs);
      if (n > 0) {
        for (int i = 0; i < n; ++i) {
          check_wc(wcs[i]);
          if (detail::wr_kind(wcs[i].wr_id) == RECV_WR) {
            const int slot = detail::wr_slot(wcs[i].wr_id);
            const size_t len = std::min(slot_bytes_, n_bytes - rx_done);
            std::memcpy(out + rx_done, peer_rx_ptr(src, slot), len);
            rearm_rx_slot(src, slot);
            rx_done += len;
          }
        }
      } else {
        cpu_pause();
      }
    }
  }

  void barrier() {
    if (size_ <= 1) return;
    detail::pin_pcore_qos_once();

    char* tx_buf = bcast_slot_ptr(0);
    tx_buf[0] = 0x5A;
    post_dynamic_recvs_all(0, 1);

    const uintptr_t tx_addr = reinterpret_cast<uintptr_t>(tx_buf);
    for (int p : peer_list_) {
      const PeerLink& link = peers_[p];
      post_send_link(
          link, tx_addr, 1u, link.bcast_lkey, detail::make_wr_id(p, 0, SEND_WR));
    }

    uint64_t pending_rx = all_peers_mask_;
    uint64_t pending_tx = all_peers_mask_;
    ibv_wc wcs[8];

    while (pending_rx != 0 || pending_tx != 0) {
      bool progressed = false;
      uint64_t poll_mask = pending_rx | pending_tx;
      while (poll_mask) {
        int p = __builtin_ctzll(poll_mask);
        poll_mask &= (poll_mask - 1);
        int n = ibv_poll_cq(peers_[p].cq, 8, wcs);
        if (n > 0) {
          progressed = true;
          for (int i = 0; i < n; ++i) {
            check_wc(wcs[i]);
            uint32_t kind = detail::wr_kind(wcs[i].wr_id);
            int slot = detail::wr_slot(wcs[i].wr_id);
            if (kind == RECV_WR) {
              rearm_rx_slot(p, slot);
              pending_rx &= ~(uint64_t(1) << p);
            } else {
              pending_tx &= ~(uint64_t(1) << p);
            }
          }
        }
      }
      if (!progressed) cpu_pause();
    }
  }

 private:
  int rank_;
  int size_;
  size_t slot_bytes_;
  int ring_depth_;
  size_t default_scatter_threshold_;
  uint64_t all_peers_mask_ = 0;

  std::vector<Connection> connections_;
  SideChannel side_channel_;
  FastArena bcast_arena_;
  std::vector<FastArena> peer_arenas_;
  std::vector<PeerLink> peers_;
  std::vector<int> peer_list_;
  int pool_threads_;
  ThreadPool pool_;
};

} // namespace jaccl
