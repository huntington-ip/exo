// JACCL-Fast v3 — Bidirectional Multi-Wire Ring Engine (IBV_MTU_4096 + NEON + Exact-Length)
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "jaccl/group.h"
#include "jaccl/neon_reduce.h"
#include "jaccl/rdma.h"
#include "jaccl/reduction_ops.h"
#include "jaccl/threadpool.h"

namespace jaccl {

class RingGroupImpl {
 public:
  struct Wire {
    Connection* left = nullptr;
    Connection* right = nullptr;
    FastArena left_rx_arena;
    FastArena right_rx_arena;
    FastArena left_tx_arena;
    FastArena right_tx_arena;
    uint32_t left_rx_lkey = 0;
    uint32_t right_rx_lkey = 0;
    uint32_t left_tx_lkey = 0;
    uint32_t right_tx_lkey = 0;
  };

  RingGroupImpl(
      int rank,
      int size,
      std::vector<Connection> left,
      std::vector<Connection> right,
      SideChannel side_channel)
      : rank_(rank),
        size_(size),
        left_(std::move(left)),
        right_(std::move(right)),
        side_channel_(std::move(side_channel)),
        n_wires_(static_cast<int>(left_.size())),
        pool_(static_cast<size_t>(std::max(0, n_wires_ - 1))) {
    if (left_.size() != right_.size() || left_.empty()) {
      throw std::runtime_error("[jaccl-fast] RingGroup requires matching non-empty left/right links");
    }
    slot_bytes_ = transport_tuning().slot_bytes;
    initialize();
  }

  ~RingGroupImpl() {
    wires_.clear();
  }

  int rank() const { return rank_; }
  int size() const { return size_; }

  void initialize() {
    for (int w = 0; w < n_wires_; ++w) {
      left_[w].allocate_protection_domain();
      left_[w].create_completion_queue(MAX_SEND_WR + MAX_RECV_WR);
      left_[w].create_queue_pair();

      right_[w].allocate_protection_domain();
      right_[w].create_completion_queue(MAX_SEND_WR + MAX_RECV_WR);
      right_[w].create_queue_pair();
    }

    std::vector<Destination> info;
    info.reserve(2 * n_wires_);
    for (int w = 0; w < n_wires_; ++w) info.emplace_back(left_[w].info());
    for (int w = 0; w < n_wires_; ++w) info.emplace_back(right_[w].info());
    auto all_infos = side_channel_.all_gather(info);

    const int left_rank = (rank_ + size_ - 1) % size_;
    const int right_rank = (rank_ + 1) % size_;

    wires_.resize(n_wires_);
    for (int w = 0; w < n_wires_; ++w) {
      left_[w].queue_pair_init();
      left_[w].queue_pair_rtr(all_infos[left_rank][n_wires_ + w]);
      left_[w].queue_pair_rts();

      right_[w].queue_pair_init();
      right_[w].queue_pair_rtr(all_infos[right_rank][w]);
      right_[w].queue_pair_rts();

      Wire& wire = wires_[w];
      wire.left = &left_[w];
      wire.right = &right_[w];
      wire.left_rx_arena = FastArena(slot_bytes_);
      wire.right_rx_arena = FastArena(slot_bytes_);
      wire.left_tx_arena = FastArena(slot_bytes_);
      wire.right_tx_arena = FastArena(slot_bytes_);
      wire.left_rx_lkey = wire.left_rx_arena.register_pd(left_[w].protection_domain);
      wire.right_rx_lkey = wire.right_rx_arena.register_pd(right_[w].protection_domain);
      wire.left_tx_lkey = wire.left_tx_arena.register_pd(left_[w].protection_domain);
      wire.right_tx_lkey = wire.right_tx_arena.register_pd(right_[w].protection_domain);
    }

    side_channel_.barrier();
  }

  inline void step_wire(
      Wire& wire,
      const void* send_ptr,
      void* recv_ptr,
      uint32_t len,
      bool send_right = true) {
    Connection* tx_conn = send_right ? wire.right : wire.left;
    Connection* rx_conn = send_right ? wire.left : wire.right;
    FastArena& tx_arena = send_right ? wire.right_tx_arena : wire.left_tx_arena;
    FastArena& rx_arena = send_right ? wire.left_rx_arena : wire.right_rx_arena;
    uint32_t tx_lkey = send_right ? wire.right_tx_lkey : wire.left_tx_lkey;
    uint32_t rx_lkey = send_right ? wire.left_rx_lkey : wire.right_rx_lkey;

    rx_conn->post_recv_raw(
        reinterpret_cast<uintptr_t>(rx_arena.base()), len, rx_lkey, RECV_WR);
    std::memcpy(tx_arena.base(), send_ptr, len);
    tx_conn->post_send_raw(
        reinterpret_cast<uintptr_t>(tx_arena.base()), len, tx_lkey, SEND_WR);

    bool rx_done = false;
    bool tx_done = false;
    ibv_wc wcs[4];
    while (!rx_done || !tx_done) {
      bool prog = false;
      if (!rx_done) {
        int n = rx_conn->poll(4, wcs);
        for (int i = 0; i < n; ++i) {
          if (wcs[i].status != IBV_WC_SUCCESS) {
            throw std::runtime_error("[jaccl-fast] Ring recv completion error");
          }
          if (wcs[i].wr_id == RECV_WR) { rx_done = true; prog = true; }
        }
      }
      if (!tx_done) {
        int n = tx_conn->poll(4, wcs);
        for (int i = 0; i < n; ++i) {
          if (wcs[i].status != IBV_WC_SUCCESS) {
            throw std::runtime_error("[jaccl-fast] Ring send completion error");
          }
          if (wcs[i].wr_id == SEND_WR) { tx_done = true; prog = true; }
        }
      }
      if (!prog) cpu_pause();
    }
    std::memcpy(recv_ptr, rx_arena.base(), len);
  }

  template <typename T, typename Op>
  void ring_all_reduce_wire(int w, const T* in, T* out, size_t count) {
    if (count == 0) return;
    Wire& wire = wires_[w];
    Op op;
    if (in != out) std::memcpy(out, in, count * sizeof(T));

    size_t stripe_start[64];
    size_t stripe_len[64];
    const size_t base = count / static_cast<size_t>(size_);
    const size_t rem = count % static_cast<size_t>(size_);
    size_t off = 0;
    for (int r = 0; r < size_; ++r) {
      stripe_start[r] = off;
      stripe_len[r] = base + (static_cast<size_t>(r) < rem ? 1u : 0u);
      off += stripe_len[r];
    }

    const size_t max_chunk = slot_bytes_ / sizeof(T);

    for (int step = 0; step < size_ - 1; ++step) {
      const int send_idx = (rank_ - step + size_) % size_;
      const int recv_idx = (rank_ - step - 1 + size_) % size_;
      const size_t max_elems = std::max(stripe_len[send_idx], stripe_len[recv_idx]);
      for (size_t c = 0; c < max_elems; c += max_chunk) {
        const size_t s_elems = (c < stripe_len[send_idx]) ? std::min(max_chunk, stripe_len[send_idx] - c) : 0u;
        const size_t r_elems = (c < stripe_len[recv_idx]) ? std::min(max_chunk, stripe_len[recv_idx] - c) : 0u;
        if (s_elems == 0 && r_elems == 0) continue;
        const uint32_t s_bytes = static_cast<uint32_t>(s_elems * sizeof(T));
        const uint32_t r_bytes = static_cast<uint32_t>(r_elems * sizeof(T));

        if (r_bytes > 0) {
          wire.left->post_recv_raw(
              reinterpret_cast<uintptr_t>(wire.left_rx_arena.base()), r_bytes, wire.left_rx_lkey, RECV_WR);
        }
        if (s_bytes > 0) {
          std::memcpy(wire.right_tx_arena.base(), out + stripe_start[send_idx] + c, s_bytes);
          wire.right->post_send_raw(
              reinterpret_cast<uintptr_t>(wire.right_tx_arena.base()), s_bytes, wire.right_tx_lkey, SEND_WR);
        }

        bool rx_done = (r_bytes == 0);
        bool tx_done = (s_bytes == 0);
        ibv_wc wcs[4];
        while (!rx_done || !tx_done) {
          bool prog = false;
          if (!rx_done) {
            int n = wire.left->poll(4, wcs);
            for (int i = 0; i < n; ++i) {
              if (wcs[i].status != IBV_WC_SUCCESS) throw std::runtime_error("[jaccl-fast] Ring RS recv failed");
              if (wcs[i].wr_id == RECV_WR) { rx_done = true; prog = true; }
            }
          }
          if (!tx_done) {
            int n = wire.right->poll(4, wcs);
            for (int i = 0; i < n; ++i) {
              if (wcs[i].status != IBV_WC_SUCCESS) throw std::runtime_error("[jaccl-fast] Ring RS send failed");
              if (wcs[i].wr_id == SEND_WR) { tx_done = true; prog = true; }
            }
          }
          if (!prog) cpu_pause();
        }
        if (r_elems > 0) {
          op(reinterpret_cast<const T*>(wire.left_rx_arena.base()), out + stripe_start[recv_idx] + c, r_elems);
        }
      }
    }

    for (int step = 0; step < size_ - 1; ++step) {
      const int send_idx = (rank_ - step + 1 + size_) % size_;
      const int recv_idx = (rank_ - step + size_) % size_;
      const size_t max_elems = std::max(stripe_len[send_idx], stripe_len[recv_idx]);
      for (size_t c = 0; c < max_elems; c += max_chunk) {
        const size_t s_elems = (c < stripe_len[send_idx]) ? std::min(max_chunk, stripe_len[send_idx] - c) : 0u;
        const size_t r_elems = (c < stripe_len[recv_idx]) ? std::min(max_chunk, stripe_len[recv_idx] - c) : 0u;
        if (s_elems == 0 && r_elems == 0) continue;
        const uint32_t s_bytes = static_cast<uint32_t>(s_elems * sizeof(T));
        const uint32_t r_bytes = static_cast<uint32_t>(r_elems * sizeof(T));

        if (r_bytes > 0) {
          wire.left->post_recv_raw(
              reinterpret_cast<uintptr_t>(wire.left_rx_arena.base()), r_bytes, wire.left_rx_lkey, RECV_WR);
        }
        if (s_bytes > 0) {
          std::memcpy(wire.right_tx_arena.base(), out + stripe_start[send_idx] + c, s_bytes);
          wire.right->post_send_raw(
              reinterpret_cast<uintptr_t>(wire.right_tx_arena.base()), s_bytes, wire.right_tx_lkey, SEND_WR);
        }

        bool rx_done = (r_bytes == 0);
        bool tx_done = (s_bytes == 0);
        ibv_wc wcs[4];
        while (!rx_done || !tx_done) {
          bool prog = false;
          if (!rx_done) {
            int n = wire.left->poll(4, wcs);
            for (int i = 0; i < n; ++i) {
              if (wcs[i].status != IBV_WC_SUCCESS) throw std::runtime_error("[jaccl-fast] Ring AG recv failed");
              if (wcs[i].wr_id == RECV_WR) { rx_done = true; prog = true; }
            }
          }
          if (!tx_done) {
            int n = wire.right->poll(4, wcs);
            for (int i = 0; i < n; ++i) {
              if (wcs[i].status != IBV_WC_SUCCESS) throw std::runtime_error("[jaccl-fast] Ring AG send failed");
              if (wcs[i].wr_id == SEND_WR) { tx_done = true; prog = true; }
            }
          }
          if (!prog) cpu_pause();
        }
        if (r_bytes > 0) {
          std::memcpy(out + stripe_start[recv_idx] + c, wire.left_rx_arena.base(), r_bytes);
        }
      }
    }
  }

  template <typename T, typename Op>
  void all_reduce(const T* in, T* out, size_t count) {
    if (count == 0) return;
    if (size_ == 1) {
      if (in != out) std::memcpy(out, in, count * sizeof(T));
      return;
    }
    if (n_wires_ == 1 || count * sizeof(T) < 64u * 1024u) {
      ring_all_reduce_wire<T, Op>(0, in, out, count);
      return;
    }
    const size_t per_wire = (count + n_wires_ - 1) / n_wires_;
    pool_.run_parallel(n_wires_, [&](int w) {
      const size_t beg = static_cast<size_t>(w) * per_wire;
      if (beg >= count) return;
      const size_t len = std::min(per_wire, count - beg);
      ring_all_reduce_wire<T, Op>(w, in + beg, out + beg, len);
    });
  }

  void all_sum(const void* in, void* out, size_t n_bytes, int dtype) {
    switch (dtype) {
      case Dtype::Bool: all_reduce<bool, SumOp<bool>>(static_cast<const bool*>(in), static_cast<bool*>(out), n_bytes); break;
      case Dtype::UInt8: all_reduce<uint8_t, SumOp<uint8_t>>(static_cast<const uint8_t*>(in), static_cast<uint8_t*>(out), n_bytes); break;
      case Dtype::UInt16: all_reduce<uint16_t, SumOp<uint16_t>>(static_cast<const uint16_t*>(in), static_cast<uint16_t*>(out), n_bytes / 2); break;
      case Dtype::UInt32: all_reduce<uint32_t, SumOp<uint32_t>>(static_cast<const uint32_t*>(in), static_cast<uint32_t*>(out), n_bytes / 4); break;
      case Dtype::UInt64: all_reduce<uint64_t, SumOp<uint64_t>>(static_cast<const uint64_t*>(in), static_cast<uint64_t*>(out), n_bytes / 8); break;
      case Dtype::Int8: all_reduce<int8_t, SumOp<int8_t>>(static_cast<const int8_t*>(in), static_cast<int8_t*>(out), n_bytes); break;
      case Dtype::Int16: all_reduce<int16_t, SumOp<int16_t>>(static_cast<const int16_t*>(in), static_cast<int16_t*>(out), n_bytes / 2); break;
      case Dtype::Int32: all_reduce<int32_t, SumOp<int32_t>>(static_cast<const int32_t*>(in), static_cast<int32_t*>(out), n_bytes / 4); break;
      case Dtype::Int64: all_reduce<int64_t, SumOp<int64_t>>(static_cast<const int64_t*>(in), static_cast<int64_t*>(out), n_bytes / 8); break;
      case Dtype::Float16: all_reduce<float16_t, SumOp<float16_t>>(static_cast<const float16_t*>(in), static_cast<float16_t*>(out), n_bytes / 2); break;
      case Dtype::BFloat16: all_reduce<bfloat16_t, SumOp<bfloat16_t>>(static_cast<const bfloat16_t*>(in), static_cast<bfloat16_t*>(out), n_bytes / 2); break;
      case Dtype::Float32: all_reduce<float, SumOp<float>>(static_cast<const float*>(in), static_cast<float*>(out), n_bytes / 4); break;
      case Dtype::Float64: all_reduce<double, SumOp<double>>(static_cast<const double*>(in), static_cast<double*>(out), n_bytes / 8); break;
      case Dtype::Complex64: all_reduce<complex64_t, SumOp<complex64_t>>(static_cast<const complex64_t*>(in), static_cast<complex64_t*>(out), n_bytes / 8); break;
    }
  }

  void all_max(const void* in, void* out, size_t n_bytes, int dtype) {
    switch (dtype) {
      case Dtype::Bool: all_reduce<bool, MaxOp<bool>>(static_cast<const bool*>(in), static_cast<bool*>(out), n_bytes); break;
      case Dtype::UInt8: all_reduce<uint8_t, MaxOp<uint8_t>>(static_cast<const uint8_t*>(in), static_cast<uint8_t*>(out), n_bytes); break;
      case Dtype::UInt16: all_reduce<uint16_t, MaxOp<uint16_t>>(static_cast<const uint16_t*>(in), static_cast<uint16_t*>(out), n_bytes / 2); break;
      case Dtype::UInt32: all_reduce<uint32_t, MaxOp<uint32_t>>(static_cast<const uint32_t*>(in), static_cast<uint32_t*>(out), n_bytes / 4); break;
      case Dtype::UInt64: all_reduce<uint64_t, MaxOp<uint64_t>>(static_cast<const uint64_t*>(in), static_cast<uint64_t*>(out), n_bytes / 8); break;
      case Dtype::Int8: all_reduce<int8_t, MaxOp<int8_t>>(static_cast<const int8_t*>(in), static_cast<int8_t*>(out), n_bytes); break;
      case Dtype::Int16: all_reduce<int16_t, MaxOp<int16_t>>(static_cast<const int16_t*>(in), static_cast<int16_t*>(out), n_bytes / 2); break;
      case Dtype::Int32: all_reduce<int32_t, MaxOp<int32_t>>(static_cast<const int32_t*>(in), static_cast<int32_t*>(out), n_bytes / 4); break;
      case Dtype::Int64: all_reduce<int64_t, MaxOp<int64_t>>(static_cast<const int64_t*>(in), static_cast<int64_t*>(out), n_bytes / 8); break;
      case Dtype::Float16: all_reduce<float16_t, MaxOp<float16_t>>(static_cast<const float16_t*>(in), static_cast<float16_t*>(out), n_bytes / 2); break;
      case Dtype::BFloat16: all_reduce<bfloat16_t, MaxOp<bfloat16_t>>(static_cast<const bfloat16_t*>(in), static_cast<bfloat16_t*>(out), n_bytes / 2); break;
      case Dtype::Float32: all_reduce<float, MaxOp<float>>(static_cast<const float*>(in), static_cast<float*>(out), n_bytes / 4); break;
      case Dtype::Float64: all_reduce<double, MaxOp<double>>(static_cast<const double*>(in), static_cast<double*>(out), n_bytes / 8); break;
      case Dtype::Complex64: throw std::runtime_error("[jaccl-fast] all_max not supported for complex64");
    }
  }

  void all_min(const void* in, void* out, size_t n_bytes, int dtype) {
    switch (dtype) {
      case Dtype::Bool: all_reduce<bool, MinOp<bool>>(static_cast<const bool*>(in), static_cast<bool*>(out), n_bytes); break;
      case Dtype::UInt8: all_reduce<uint8_t, MinOp<uint8_t>>(static_cast<const uint8_t*>(in), static_cast<uint8_t*>(out), n_bytes); break;
      case Dtype::UInt16: all_reduce<uint16_t, MinOp<uint16_t>>(static_cast<const uint16_t*>(in), static_cast<uint16_t*>(out), n_bytes / 2); break;
      case Dtype::UInt32: all_reduce<uint32_t, MinOp<uint32_t>>(static_cast<const uint32_t*>(in), static_cast<uint32_t*>(out), n_bytes / 4); break;
      case Dtype::UInt64: all_reduce<uint64_t, MinOp<uint64_t>>(static_cast<const uint64_t*>(in), static_cast<uint64_t*>(out), n_bytes / 8); break;
      case Dtype::Int8: all_reduce<int8_t, MinOp<int8_t>>(static_cast<const int8_t*>(in), static_cast<int8_t*>(out), n_bytes); break;
      case Dtype::Int16: all_reduce<int16_t, MinOp<int16_t>>(static_cast<const int16_t*>(in), static_cast<int16_t*>(out), n_bytes / 2); break;
      case Dtype::Int32: all_reduce<int32_t, MinOp<int32_t>>(static_cast<const int32_t*>(in), static_cast<int32_t*>(out), n_bytes / 4); break;
      case Dtype::Int64: all_reduce<int64_t, MinOp<int64_t>>(static_cast<const int64_t*>(in), static_cast<int64_t*>(out), n_bytes / 8); break;
      case Dtype::Float16: all_reduce<float16_t, MinOp<float16_t>>(static_cast<const float16_t*>(in), static_cast<float16_t*>(out), n_bytes / 2); break;
      case Dtype::BFloat16: all_reduce<bfloat16_t, MinOp<bfloat16_t>>(static_cast<const bfloat16_t*>(in), static_cast<bfloat16_t*>(out), n_bytes / 2); break;
      case Dtype::Float32: all_reduce<float, MinOp<float>>(static_cast<const float*>(in), static_cast<float*>(out), n_bytes / 4); break;
      case Dtype::Float64: all_reduce<double, MinOp<double>>(static_cast<const double*>(in), static_cast<double*>(out), n_bytes / 8); break;
      case Dtype::Complex64: throw std::runtime_error("[jaccl-fast] all_min not supported for complex64");
    }
  }


  void sum_scatter(const void* in, void* out, size_t n_bytes, int dtype) {
    std::vector<char> tmp(n_bytes * static_cast<size_t>(size_));
    all_sum(in, tmp.data(), tmp.size(), dtype);
    std::memcpy(out, tmp.data() + static_cast<size_t>(rank_) * n_bytes, n_bytes);
  }

  void all_gather(const void* in_ptr, void* out_ptr, size_t n_bytes) {
    if (n_bytes == 0) return;
    const char* in = static_cast<const char*>(in_ptr);
    char* out = static_cast<char*>(out_ptr);
    std::memcpy(out + static_cast<size_t>(rank_) * n_bytes, in, n_bytes);
    if (size_ == 1) return;

    for (int step = 0; step < size_ - 1; ++step) {
      const int send_idx = (rank_ - step + size_) % size_;
      const int recv_idx = (rank_ - step - 1 + size_) % size_;
      for (size_t off = 0; off < n_bytes; off += slot_bytes_) {
        const uint32_t len = static_cast<uint32_t>(std::min(slot_bytes_, n_bytes - off));
        step_wire(
            wires_[0],
            out + static_cast<size_t>(send_idx) * n_bytes + off,
            out + static_cast<size_t>(recv_idx) * n_bytes + off,
            len,
            true);
      }
    }
  }

  void send(const void* in_ptr, size_t n_bytes, int dst) {
    if (n_bytes == 0 || dst == rank_) return;
    const int left_rank = (rank_ + size_ - 1) % size_;
    const int right_rank = (rank_ + 1) % size_;
    if (dst != left_rank && dst != right_rank) {
      throw std::runtime_error("[jaccl-fast] Ring send only supports immediate neighbors");
    }
    const bool to_right = (dst == right_rank);
    Wire& wire = wires_[0];
    Connection* conn = to_right ? wire.right : wire.left;
    FastArena& arena = to_right ? wire.right_tx_arena : wire.left_tx_arena;
    uint32_t lkey = to_right ? wire.right_tx_lkey : wire.left_tx_lkey;

    const char* in = static_cast<const char*>(in_ptr);
    ibv_wc wc;
    for (size_t off = 0; off < n_bytes; off += slot_bytes_) {
      const uint32_t len = static_cast<uint32_t>(std::min(slot_bytes_, n_bytes - off));
      std::memcpy(arena.base(), in + off, len);
      conn->post_send_raw(reinterpret_cast<uintptr_t>(arena.base()), len, lkey, SEND_WR);
      while (conn->poll(1, &wc) == 0) cpu_pause();
      if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error("[jaccl-fast] Ring send failed");
    }
  }

  void recv(void* out_ptr, size_t n_bytes, int src) {
    if (n_bytes == 0 || src == rank_) return;
    const int left_rank = (rank_ + size_ - 1) % size_;
    const int right_rank = (rank_ + 1) % size_;
    if (src != left_rank && src != right_rank) {
      throw std::runtime_error("[jaccl-fast] Ring recv only supports immediate neighbors");
    }
    const bool from_left = (src == left_rank);
    Wire& wire = wires_[0];
    Connection* conn = from_left ? wire.left : wire.right;
    FastArena& arena = from_left ? wire.left_rx_arena : wire.right_rx_arena;
    uint32_t lkey = from_left ? wire.left_rx_lkey : wire.right_rx_lkey;

    char* out = static_cast<char*>(out_ptr);
    ibv_wc wc;
    for (size_t off = 0; off < n_bytes; off += slot_bytes_) {
      const uint32_t len = static_cast<uint32_t>(std::min(slot_bytes_, n_bytes - off));
      conn->post_recv_raw(reinterpret_cast<uintptr_t>(arena.base()), len, lkey, RECV_WR);
      while (conn->poll(1, &wc) == 0) cpu_pause();
      if (wc.status != IBV_WC_SUCCESS) throw std::runtime_error("[jaccl-fast] Ring recv failed");
      std::memcpy(out + off, arena.base(), len);
    }
  }

  void barrier() {
    if (size_ <= 1) return;
    uint8_t tok = 0x5A, rx = 0;
    for (int step = 0; step < size_ - 1; ++step) {
      step_wire(wires_[0], &tok, &rx, 1u, true);
    }
  }

 private:
  int rank_;
  int size_;
  size_t slot_bytes_;
  std::vector<Connection> left_;
  std::vector<Connection> right_;
  SideChannel side_channel_;
  int n_wires_;
  std::vector<Wire> wires_;
  ThreadPool pool_;
};

} // namespace jaccl
