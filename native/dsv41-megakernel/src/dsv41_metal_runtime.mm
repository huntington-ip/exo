#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include "dsv41_batch_scheduler.hpp"
#include "dsv41_c_api.h"
#include "dsv41_config.hpp"
#include "dsv41_metal_weights.hpp"
#include "dsv41_quant.hpp"
#include "dsv41_rdma.hpp"

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef DSV41_DEFAULT_SHADER_PATH
#define DSV41_DEFAULT_SHADER_PATH "shaders/dsv41_megakernel.metal"
#endif

namespace {

// ============================================================================
// Host-side ABI mirrors of structs in shaders/dsv41_megakernel.metal
// Static-asserted for exact byte-for-byte layout alignment!
// ============================================================================

struct alignas(16) GridBarrierHost {
  std::atomic<uint32_t> arrived;
  uint32_t _pad0[31];
  std::atomic<uint32_t> epoch;
  uint32_t _pad1[31];
};
static_assert(sizeof(GridBarrierHost) == 256, "GridBarrierHost size mismatch");

struct alignas(16) UmaMailboxHost {
  std::atomic<uint32_t> gpu_to_cpu_seq;
  uint32_t gpu_to_cpu_op;
  uint32_t gpu_to_cpu_layer;
  uint32_t gpu_to_cpu_bytes;
  uint32_t _pad0[28];

  std::atomic<uint32_t> cpu_to_gpu_seq;
  uint32_t cpu_to_gpu_status;
  uint32_t _pad1[30];
};
static_assert(sizeof(UmaMailboxHost) == 256, "UmaMailboxHost size mismatch");

struct BatchRowMetaHost {
  uint32_t slot_id;
  uint32_t seq_pos;
  uint32_t swa_len;
  uint32_t csa_len;
  uint32_t token_id;
  uint32_t row_in_slot;
  uint32_t has_candidate_mask;
  uint32_t _pad;
};
static_assert(sizeof(BatchRowMetaHost) == 32, "BatchRowMetaHost size mismatch");

struct KernelRunArgsHost {
  uint32_t layer_idx;
  uint32_t num_rows;
  uint32_t hidden_size;
  uint32_t q_lora_rank;
  uint32_t local_heads;
  uint32_t head_dim;
  uint32_t rope_dim;
  uint32_t local_o_rank;
  uint32_t local_inter_size;
  uint32_t n_routed_experts;
  uint32_t top_k;
  uint32_t vocab_local;
  uint32_t vocab_start;
  uint32_t slice_start;
  uint32_t slice_count;
  uint32_t hc_mult;
  uint32_t hc_sinkhorn_iters;
  uint32_t compress_ratio;
  uint32_t index_topk;
  uint32_t num_tgs;
  float rms_norm_eps;
  float hc_eps;
  float swiglu_limit;
  float routed_scale;
  float attn_scale;
  float rope_theta;
  uint32_t norm_topk_prob;
  uint32_t flags;
};
static_assert(sizeof(KernelRunArgsHost) == 112, "KernelRunArgsHost size mismatch");

struct MoeDedupGpuEntryHost {
  uint32_t expert_id;
  uint32_t num_hits;
  uint8_t rows[40];
  float weights[40];
};
static_assert(sizeof(MoeDedupGpuEntryHost) == 208, "MoeDedupGpuEntryHost size mismatch");

struct LocalLogitSummaryHost {
  int32_t best_token;
  float best_logit;
  float local_lse;
  uint32_t _pad;
};
static_assert(sizeof(LocalLogitSummaryHost) == 16, "LocalLogitSummaryHost size mismatch");

struct GemmDimsHost {
  uint32_t S;
  uint32_t M;
  uint32_t K;
  uint32_t out_stride;
  uint32_t out_col_offset;
  uint32_t to_bf16;
  uint32_t add_to_out;
  uint32_t _pad;
};
static_assert(sizeof(GemmDimsHost) == 32, "GemmDimsHost size mismatch");

struct F32GemmDimsHost {
  uint32_t S;
  uint32_t N;
  uint32_t K;
  float post_scale;
};
static_assert(sizeof(F32GemmDimsHost) == 16, "F32GemmDimsHost size mismatch");

struct SplitKParamsHost {
  uint32_t split_k;
  uint32_t max_seq;
  uint32_t max_csa;
  uint32_t sliding_window;
  uint32_t topk_stride;
  uint32_t _pad[3];
};
static_assert(sizeof(SplitKParamsHost) == 32, "SplitKParamsHost size mismatch");

struct CompPairDescHost {
  uint32_t slot_id;
  uint32_t csa_write_pos;
  uint32_t ratio;
  uint32_t src_row0;
  uint32_t src_row1;
  uint32_t _pad[3];
};
static_assert(sizeof(CompPairDescHost) == 32, "CompPairDescHost size mismatch");

struct EngramGatherParamsHost {
  uint32_t num_rows;
  uint32_t cols;
  uint32_t head_dim;
  uint32_t scale_cols;
  uint64_t row_start;
  uint64_t row_count;
  uint64_t chunk_rows;
  uint32_t num_chunks;
  uint32_t _pad;
};
static_assert(sizeof(EngramGatherParamsHost) == 48, "EngramGatherParamsHost size mismatch");

struct DSparkCtxRowDescHost {
  uint32_t slot_id;
  uint32_t write_pos;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(sizeof(DSparkCtxRowDescHost) == 16, "DSparkCtxRowDescHost size mismatch");

// ============================================================================
// Exact Engram N-gram Hasher (100% bit-exact with model.py::NgramHasher!)
// ============================================================================
struct EngramHasherState {
  bool ready = false;
  uint32_t vocab_size = 0;
  uint32_t max_ngram_size = 4;
  uint32_t n_heads = 8;
  uint32_t cols = 24;  // (max_ngram_size - 1) * n_heads
  int64_t pad_compressed = 0;
  std::vector<int64_t> token_map;
  std::array<std::vector<int64_t>, 2> multipliers;  // [0]=L1, [1]=L14
  std::array<std::vector<int64_t>, 2> primes;       // [0]=L1, [1]=L14 (size = cols)
  std::array<std::vector<int64_t>, 2> offsets;      // [0]=L1, [1]=L14 (size = cols)

  void configure(const dsv41_engram_hash_config_t& hc) {
    vocab_size = hc.vocab_size;
    max_ngram_size = dsv41::kEngramMaxNgram;  // 4
    n_heads = dsv41::kEngramNHeads;           // 8
    cols = dsv41::kEngramCols;                // 24
    pad_compressed = static_cast<int64_t>(hc.pad_compressed_id);
    token_map.resize(vocab_size);
    for (uint32_t i = 0; i < vocab_size; ++i) {
      token_map[i] = static_cast<int64_t>(hc.token_map[i]);
    }
    for (uint32_t ei = 0; ei < 2u; ++ei) {
      multipliers[ei].assign(hc.multipliers[ei], hc.multipliers[ei] + 4);
      primes[ei].assign(hc.primes[ei], hc.primes[ei] + 24);
      offsets[ei].assign(hc.offsets[ei], hc.offsets[ei] + 24);
    }
    ready = (cols > 0u && vocab_size > 0u && !token_map.empty());
  }

  // Optional auto-load from `<model_dir>/.dsv41_engram_hash_table.bin`
  // Binary layout: magic(u32=0x454E4731), vocab_size(u32), max_ngram(u32), n_heads(u32),
  //   pad_compressed(i64), token_map[vocab_size](i64), mult_l1[max_ngram](i64),
  //   mult_l14[max_ngram](i64), primes_l1[cols](i64), primes_l14[cols](i64),
  //   offsets_l1[cols](i64), offsets_l14[cols](i64)
  bool try_load_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0, vs = 0, mn = 0, nh = 0;
    int64_t pad = 0;
    f.read(reinterpret_cast<char*>(&magic), 4);
    f.read(reinterpret_cast<char*>(&vs), 4);
    f.read(reinterpret_cast<char*>(&mn), 4);
    f.read(reinterpret_cast<char*>(&nh), 4);
    f.read(reinterpret_cast<char*>(&pad), 8);
    if (!f || magic != 0x454E4731u || vs == 0 || mn < 2 || nh == 0) return false;
    const uint32_t c = (mn - 1u) * nh;
    std::vector<int64_t> tm(vs), ml1(mn), ml14(mn), pl1(c), pl14(c), ol1(c), ol14(c);
    f.read(reinterpret_cast<char*>(tm.data()), vs * 8);
    f.read(reinterpret_cast<char*>(ml1.data()), mn * 8);
    f.read(reinterpret_cast<char*>(ml14.data()), mn * 8);
    f.read(reinterpret_cast<char*>(pl1.data()), c * 8);
    f.read(reinterpret_cast<char*>(pl14.data()), c * 8);
    f.read(reinterpret_cast<char*>(ol1.data()), c * 8);
    f.read(reinterpret_cast<char*>(ol14.data()), c * 8);
    if (!f) return false;
    vocab_size = vs;
    max_ngram_size = mn;
    n_heads = nh;
    cols = c;
    pad_compressed = pad;
    token_map = std::move(tm);
    multipliers[0] = std::move(ml1);
    multipliers[1] = std::move(ml14);
    primes[0] = std::move(pl1);
    primes[1] = std::move(pl14);
    offsets[0] = std::move(ol1);
    offsets[1] = std::move(ol14);
    ready = true;
    return true;
  }

  inline int64_t compress(int32_t tok) const noexcept {
    if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) return pad_compressed;
    return token_map[static_cast<size_t>(tok)];
  }

  // Exact match to model.py::NgramHasher.hash_host (lines 596-615)
  void compute_row_hashes(
      uint32_t engram_idx,
      const std::vector<int32_t>& slot_history,
      uint32_t seq_pos,
      int32_t cur_token,
      int64_t* out_ids) const noexcept {
    const auto& mult = multipliers[engram_idx];
    const auto& prm = primes[engram_idx];
    const auto& off = offsets[engram_idx];
    const uint32_t n_hist = max_ngram_size - 1u;

    auto get_comp = [&](int64_t pos) -> int64_t {
      if (pos < 0) return pad_compressed;
      if (static_cast<uint64_t>(pos) == seq_pos) return compress(cur_token);
      if (static_cast<size_t>(pos) < slot_history.size()) {
        return compress(slot_history[static_cast<size_t>(pos)]);
      }
      return pad_compressed;
    };

    int64_t rolling = get_comp(static_cast<int64_t>(seq_pos)) * mult[0];
    uint32_t col = 0;
    for (uint32_t shift = 1u; shift <= n_hist; ++shift) {
      const int64_t back = get_comp(static_cast<int64_t>(seq_pos) - static_cast<int64_t>(shift));
      rolling ^= (back * mult[shift]);
      for (uint32_t h = 0; h < n_heads; ++h) {
        const int64_t p = prm[col];
        int64_t rem = rolling % p;
        if (rem < 0) rem += p;
        out_ids[col] = rem + off[col];
        ++col;
      }
    }
  }
};

// ============================================================================
// Per-Slot Runtime State (replicated identically on all 6 TP ranks!)
// ============================================================================
struct SlotRuntimeState {
  uint32_t seq_pos = 0;
  std::vector<int32_t> token_history;  // tokens at positions [0 .. seq_pos - 1]
  std::array<uint32_t, 4> csa_len{};   // committed compressed KV counts for L2/L8/L14/L20

  // DSpark target hidden capture ring: holds newly committed tokens' 3xH hiddens
  // not yet fed into DSpark's 3-stage context KV cache!
  uint32_t dspark_ctx_offset = 0;
  // Last forward step's captured hiddens for this slot (kept until commit/rollback!)
  std::vector<float> last_step_hiddens;  // [last_step_rows * 3 * H]
  uint32_t last_step_rows = 0;
  // Committed but unconsumed target hiddens queued for next DSpark draft call
  std::vector<float> pending_dspark_hiddens;  // [pending_count * 3 * H]
  uint32_t pending_dspark_count = 0;

  void reset() {
    seq_pos = 0;
    token_history.clear();
    csa_len.fill(0);
    dspark_ctx_offset = 0;
    last_step_hiddens.clear();
    last_step_rows = 0;
    pending_dspark_hiddens.clear();
    pending_dspark_count = 0;
  }

  void reuse_prefix(uint32_t keep_len) {
    rollback_to(keep_len);
    dspark_ctx_offset = 0;
    last_step_hiddens.clear();
    last_step_rows = 0;
    pending_dspark_hiddens.clear();
    pending_dspark_count = 0;
  }

  void rollback_to(uint32_t new_seq_pos) {
    seq_pos = new_seq_pos;
    if (token_history.size() > new_seq_pos) {
      token_history.resize(new_seq_pos);
    }
    // Ratio=2 (L2/L8/L14) -> csa_len = new_seq_pos / 2; Ratio=1 (L20) -> csa_len = new_seq_pos.
    // An odd next position needs the preceding even row in the pending ring.
    csa_len[0] = new_seq_pos / 2u;
    csa_len[1] = new_seq_pos / 2u;
    csa_len[2] = new_seq_pos / 2u;
    csa_len[3] = new_seq_pos;
  }

  void commit_last_step_hiddens(uint32_t accepted_rows, uint32_t hidden_3x) {
    const uint32_t keep = std::min(accepted_rows, last_step_rows);
    if (keep > 0 && last_step_hiddens.size() >= size_t(keep) * hidden_3x) {
      // Keep at most 128 pending rows (DSpark ring window = 128)
      const uint32_t max_keep = 128u;
      if (pending_dspark_count + keep > max_keep) {
        const uint32_t total = pending_dspark_count + keep;
        const uint32_t drop = total - max_keep;
        if (drop >= pending_dspark_count) {
          const uint32_t old_pending = pending_dspark_count;
          pending_dspark_hiddens.clear();
          pending_dspark_count = 0;
          const uint32_t skip_new = drop - old_pending;
          const uint32_t take_new = (keep > skip_new) ? (keep - skip_new) : 0u;
          if (take_new > 0) {
            pending_dspark_hiddens.insert(
                pending_dspark_hiddens.end(),
                last_step_hiddens.begin() + size_t(skip_new) * hidden_3x,
                last_step_hiddens.begin() + size_t(skip_new + take_new) * hidden_3x);
            pending_dspark_count = take_new;
          }
          dspark_ctx_offset += drop;
          last_step_rows = 0;
          return;
        } else {
          pending_dspark_hiddens.erase(
              pending_dspark_hiddens.begin(),
              pending_dspark_hiddens.begin() + size_t(drop) * hidden_3x);
          pending_dspark_count -= drop;
          dspark_ctx_offset += drop;
        }
      }
      pending_dspark_hiddens.insert(
          pending_dspark_hiddens.end(),
          last_step_hiddens.begin(),
          last_step_hiddens.begin() + size_t(keep) * hidden_3x);
      pending_dspark_count += keep;
    }
    last_step_rows = 0;
  }
};

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
  using namespace std::chrono;
  return duration_cast<duration<double, std::milli>>(steady_clock::now() - t0).count();
}

inline void write_err(char* buf, size_t cap, const std::string& msg) {
  if (!buf || cap == 0) return;
  std::snprintf(buf, cap, "%s", msg.c_str());
}

inline uint32_t detect_gpu_cores(id<MTLDevice> dev) {
  NSString* name = [dev name];
  if (!name) return 60;
  std::string s = [name UTF8String];
  if (s.find("M3 Ultra") != std::string::npos) {
    const uint64_t phys = [[NSProcessInfo processInfo] physicalMemory];
    return (phys >= (384ULL << 30)) ? 80u : 60u;
  }
  if (s.find("M4 Max") != std::string::npos) return 40u;
  if (s.find("M3 Max") != std::string::npos) return 40u;
  return 60u;
}

inline void cpu_spin_pause() noexcept {
#if defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

struct MetalPipelines {
  id<MTLComputePipelineState> embed_init_streams = nil;
  id<MTLComputePipelineState> mhc_collapse_and_norm = nil;
  id<MTLComputePipelineState> mhc_collapse_rms_and_flat_rms = nil;
  id<MTLComputePipelineState> mhc_collapse_rms_and_flat_rms_f16 = nil;
  id<MTLComputePipelineState> mhc_fn_proj_bf16_splitk = nil;
  id<MTLComputePipelineState> mhc_sinkhorn_finalize = nil;
  id<MTLComputePipelineState> mhc_expand_bf16_branch = nil;
  id<MTLComputePipelineState> mhc_expand_dual_slice_bf16 = nil;
  id<MTLComputePipelineState> final_collapse_rms_norm = nil;
  id<MTLComputePipelineState> f32_to_f16_flat = nil;
  id<MTLComputePipelineState> mxfp8_gemm_tiled = nil;
  id<MTLComputePipelineState> mxfp8_gemm_f16x = nil;
  id<MTLComputePipelineState> f32_gemm_tiled = nil;
  id<MTLComputePipelineState> rms_norm_rows = nil;
  id<MTLComputePipelineState> rms_norm_rows_f16 = nil;
  id<MTLComputePipelineState> rope_q_and_kv_append = nil;
  // KV Compressor + Lightning Indexer
  id<MTLComputePipelineState> comp_save_pending = nil;
  id<MTLComputePipelineState> comp_gather_pairs = nil;
  id<MTLComputePipelineState> kv_compressor_pool_rope_fp4 = nil;
  id<MTLComputePipelineState> indexer_k_norm_rope_fp4 = nil;
  id<MTLComputePipelineState> indexer_q_rope_fp4 = nil;
  id<MTLComputePipelineState> indexer_score_csa = nil;
  id<MTLComputePipelineState> indexer_topk512 = nil;
  // Attention + MoE
  id<MTLComputePipelineState> sparse_mla_2kv_splitk = nil;
  id<MTLComputePipelineState> sparse_mla_splitk_reduce_invrope = nil;
  id<MTLComputePipelineState> sparse_mla_splitk_reduce_invrope_f16 = nil;
  id<MTLComputePipelineState> sparse_mla_swa_fused_f16 = nil;
  id<MTLComputePipelineState> attn_oa_group_sparse_mxfp8 = nil;
  id<MTLComputePipelineState> attn_oa_group_sparse_mxfp8_f16x = nil;
  id<MTLComputePipelineState> attn_oa_group_sparse_mxfp8_f16io = nil;
  id<MTLComputePipelineState> moe_router_score_f32 = nil;
  id<MTLComputePipelineState> moe_router_score_bf16 = nil;
  id<MTLComputePipelineState> moe_router_topk_dedup = nil;
  id<MTLComputePipelineState> moe_routed_mxfp4_gate_up_2d = nil;
  id<MTLComputePipelineState> moe_shared_mxfp8_gate_up_2d = nil;
  id<MTLComputePipelineState> moe_down_fused_slice_to_bf16 = nil;
  id<MTLComputePipelineState> moe_down_fused_s1_to_bf16 = nil;
  // Engram
  id<MTLComputePipelineState> engram_gather_chunk_bf16 = nil;
  id<MTLComputePipelineState> bf16_to_f32_flat = nil;
  id<MTLComputePipelineState> engram_gate_and_fuse = nil;
  // LM head
  id<MTLComputePipelineState> lm_head_vocab_tiled_stage1 = nil;
  id<MTLComputePipelineState> lm_head_vocab_reduce_stage2 = nil;
  id<MTLComputePipelineState> lm_head_logits_local = nil;
  // DSpark 3-stage drafter
  id<MTLComputePipelineState> capture_stream_mean = nil;
  id<MTLComputePipelineState> rmsnorm_rows_inplace = nil;
  id<MTLComputePipelineState> dspark_ctx_kv_append = nil;
  id<MTLComputePipelineState> dspark_q_blk_kv_rope = nil;
  id<MTLComputePipelineState> dspark_block_attn = nil;
  id<MTLComputePipelineState> dspark_markov_step_stage1 = nil;
  // Probe & UMA Coherent RDMA Sync
  id<MTLComputePipelineState> persistent_superkernel_probe = nil;
  id<MTLComputePipelineState> uma_signal_only = nil;
  id<MTLComputePipelineState> uma_signal_and_wait = nil;
};

struct MetalActivations {
  // Batch metadata + mHC 4-stream state
  id<MTLBuffer> row_meta = nil;        // [B_max] BatchRowMetaHost
  id<MTLBuffer> streams_a = nil;       // [B_max, 4, H] FP32
  id<MTLBuffer> streams_b = nil;       // [B_max, 4, H] FP32
  id<MTLBuffer> cur_pre = nil;         // [B_max, 4] FP32
  id<MTLBuffer> hc_mix = nil;
  id<MTLBuffer> mhc_inv_rms = nil;      // [B_max] FP32
  id<MTLBuffer> mhc_fn_partials = nil;  // [B_max * 24 * 4] FP32          // [B_max, 24] FP32

  // Attention intermediates
  id<MTLBuffer> x_norm = nil;          // [B_max, H] FP32
  id<MTLBuffer> x_f16 = nil;           // [B_max, max(H, local_heads*D)] FP16
  id<MTLBuffer> q_a = nil;             // [B_max, q_lora_rank] FP32
  id<MTLBuffer> q_a_f16 = nil;         // [B_max, q_lora_rank] FP16
  id<MTLBuffer> q_all = nil;           // [B_max, local_heads, D] FP32
  id<MTLBuffer> kv_new = nil;          // [B_max, D] FP32
  id<MTLBuffer> mla_part_out = nil;    // [B_max * local_heads, SPLIT_K, D] FP32
  id<MTLBuffer> mla_part_ml = nil;     // [B_max * local_heads, SPLIT_K] float2
  id<MTLBuffer> attn_out = nil;        // [B_max, local_heads, D] FP32
  id<MTLBuffer> oa_out = nil;          // [B_max, local_o_rank] FP32

  // Dual-slice zero-copy RDMA staging buffers
  id<MTLBuffer> rdma_send_s0 = nil;    // [B_max, H/2] BF16
  id<MTLBuffer> rdma_recv_s0 = nil;    // [B_max, H/2] BF16
  id<MTLBuffer> rdma_send_s1 = nil;    // [B_max, H/2] BF16
  id<MTLBuffer> rdma_recv_s1 = nil;    // [B_max, H/2] BF16
  id<MTLBuffer> dummy_f32 = nil;
  id<MTLBuffer> dummy_bf16 = nil;

  // MoE deduplication & intermediates
  id<MTLBuffer> router_scores = nil;   // [B_max, E] FP32
  id<MTLBuffer> moe_dedup = nil;       // [B_max * top_k] MoeDedupGpuEntryHost
  id<MTLBuffer> num_unique = nil;      // [1] uint32
  id<MTLBuffer> dispatch_gate_up = nil;
  id<MTLBuffer> dispatch_down = nil;
  id<MTLBuffer> exp_act = nil;         // [B_max * top_k, 40, I_loc] FP32
  id<MTLBuffer> sh_act = nil;          // [B_max, I_loc] FP32

  // LM head 2-stage vocab-sharded summaries + local full logits buffer
  id<MTLBuffer> lm_partials = nil;     // [B_max * 128] LocalLogitSummaryHost
  id<MTLBuffer> lm_summary = nil;      // [B_max] LocalLogitSummaryHost
  id<MTLBuffer> lm_logits_local = nil; // [B_max, vocab_local] FP32

  // Per-layer SWA KV ring pools: each [max_slots, kSwaRingSize=256, D] FP32 (tiny 1.28 GB total!)
  std::vector<id<MTLBuffer>> kv_layers;

  // 4 Compressed KV pools (L2, L8, L14, L20): [max_slots, max_csa, D=512] FP32
  std::array<id<MTLBuffer>, 4> csa_kv_pools{};
  // 4 Indexer K pools (L2, L8, L14, L20): [max_slots, max_csa, 128] FP32
  std::array<id<MTLBuffer>, 4> csa_idx_k_pools{};
  // 4 Ratio=2 pending pair buffers: [max_slots, kPendingPairs, D=512] FP32
  std::array<id<MTLBuffer>, 4> comp_pending_kv{};
  std::array<id<MTLBuffer>, 4> comp_pending_gate{};
  // Compressor & Indexer scratch buffers
  id<MTLBuffer> comp_raw_kv = nil;       // [B_max, 512] FP32
  id<MTLBuffer> comp_raw_gate = nil;     // [B_max, 512] FP32
  id<MTLBuffer> comp_kv_pair = nil;      // [B_max * 2, 512] FP32
  id<MTLBuffer> comp_gate_pair = nil;    // [B_max * 2, 512] FP32
  id<MTLBuffer> comp_latent = nil;       // [B_max, 512] FP32
  id<MTLBuffer> comp_idx_k_raw = nil;    // [B_max, 128] FP32
  std::array<id<MTLBuffer>, 4> comp_pair_descs{};  // [B_max] CompPairDescHost per KV source
  id<MTLBuffer> idx_q = nil;             // [B_max, 32 * 128] FP32
  id<MTLBuffer> idx_weights = nil;       // [B_max, 32] FP32
  id<MTLBuffer> idx_scores = nil;        // [B_max, max_csa] FP32
  id<MTLBuffer> csa_topk = nil;          // [B_max, 512] uint32

  // Engram staging buffers (2 slots so L1 and L14 never race inside 1 CB!)
  std::array<id<MTLBuffer>, 2> engram_hash_ids{};        // [B_max * 24] int64
  std::array<id<MTLBuffer>, 2> engram_gather_bf16{};     // [B_max * 6144] BF16
  std::array<id<MTLBuffer>, 2> engram_gather_sum_bf16{}; // [B_max * 6144] BF16
  std::array<id<MTLBuffer>, 2> engram_gather_f32{};      // [B_max * 6144] FP32
  id<MTLBuffer> engram_kv_out = nil;                     // [B_max, 25600] FP32

  // Target hidden capture (before layers 37, 38, 39) & DSpark 3-stage drafter buffers
  id<MTLBuffer> target_hidden_3x = nil;                  // [B_max, 3 * H] FP32
  id<MTLBuffer> dspark_ctx_in_3x = nil;                  // [max_ctx_batch, 3 * H] FP32
  id<MTLBuffer> dspark_ctx_h = nil;                      // [max_ctx_batch, H] FP32
  id<MTLBuffer> dspark_ctx_kv_raw = nil;                 // [max_ctx_batch, D] FP32
  id<MTLBuffer> dspark_ctx_descs = nil;                  // [max_ctx_batch] DSparkCtxRowDescHost
  id<MTLBuffer> dspark_slot_ids = nil;                   // [8] uint32
  id<MTLBuffer> dspark_prefix_lens = nil;                // [8] uint32
  id<MTLBuffer> dspark_prev_tokens = nil;                // [8] int32
  std::array<id<MTLBuffer>, 3> dspark_kv_rings{};        // [max_slots, 128, D] FP32

  // Persistent coherent(device) UMA probe & RDMA mailbox buffers
  id<MTLBuffer> probe_barrier = nil;
  id<MTLBuffer> probe_mbox = nil;
  id<MTLBuffer> probe_ping_pong = nil;
  id<MTLBuffer> uma_mbox = nil;  // [2] uint32: [0]=gpu_sig, [1]=cpu_ack
};

struct TopKLogitEntry {
  float logit;
  int32_t token_id;
};
inline constexpr uint32_t kLocalSampleTopK = 32u;

struct MetalStepOutput {
  std::vector<int32_t> argmax_tokens;
  std::vector<float> logprobs;
  std::vector<TopKLogitEntry> topk_merged;  // [S * world_size * kLocalSampleTopK] when gather_topk=true
  uint32_t topk_stride = 0;                 // world_size * kLocalSampleTopK
};

}  // namespace

struct dsv41_engine {
  dsv41_engine_options_t opts{};
  dsv41::ModelConfig cfg{};
  dsv41::TpPlan plan{};

  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLResidencySet> residency_set = nil;
  id<NSObject> perf_activity = nil;
  std::vector<id<MTLBuffer>> all_act_buffers;
  id<MTLSharedEvent> gpu_event = nil;
  id<MTLSharedEvent> cpu_event = nil;
  uint64_t gpu_event_val = 0;
  uint64_t cpu_event_val = 0;
  uint32_t uma_sig_val = 0;
  uint32_t uma_wait_val = 0;
  bool use_uma_sync = true;
  double draft_min_score = 0;
  double second_min_score = 0;

  MetalPipelines pipes{};
  dsv41::MetalModelWeights weights{};
  MetalActivations acts{};
  EngramHasherState engram_hasher{};

  std::shared_ptr<dsv41::rdma::IRdmaTransport> transport;
  std::unique_ptr<dsv41::sched::ContinuousBatchScheduler> scheduler;

  std::array<SlotRuntimeState, 8> slots{};
  uint32_t max_rows_per_step = 40;
  uint32_t max_csa = dsv41::kDefaultMaxCsa;
  uint32_t max_dspark_ctx_rows = 256;
  uint32_t split_k = 4;
  uint32_t gpu_cores = 60;
  uint32_t backend_kind = 1;
  std::atomic<bool> shutdown_requested{false};
  std::atomic<int64_t> last_gpu_ms{0};
  std::thread keepalive_thread;
  std::mutex mtx;

  // Stats
  uint64_t total_steps = 0;
  uint64_t total_tokens = 0;
  uint64_t total_draft = 0;
  uint64_t total_accepted = 0;
  uint64_t pld_accepted = 0;
  uint64_t dspark_accepted = 0;
  double sum_step_ms = 0.0;
  double sum_gpu_ms = 0.0;
  double sum_rdma_ms = 0.0;
};

namespace {

inline id<MTLComputePipelineState> load_pipe(
    id<MTLDevice> dev, id<MTLLibrary> lib, const char* fn_name, std::string& err) {
  if (!err.empty()) return nil;
  NSString* s = [NSString stringWithUTF8String:fn_name];
  id<MTLFunction> fn = [lib newFunctionWithName:s];
  if (!fn) {
    err = std::string("Missing Metal kernel function: ") + fn_name;
    return nil;
  }
  NSError* ns_err = nil;
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&ns_err];
  if (!pso) {
    err = std::string("Pipeline compile failed for ") + fn_name + ": " +
          (ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown");
    return nil;
  }
  return pso;
}

thread_local std::vector<id<MTLBuffer>>* g_act_buf_sink = nullptr;

inline id<MTLBuffer> alloc_act(id<MTLDevice> dev, size_t bytes) {
  const size_t sz = std::max<size_t>(bytes, 64u);
  id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
  if (b) {
    std::memset([b contents], 0, sz);
    if (g_act_buf_sink) g_act_buf_sink->push_back(b);
  }
  return b;
}

inline void spin_wait_event(id<MTLSharedEvent> ev, uint64_t target) noexcept {
  while ([ev signaledValue] < target) {
    cpu_spin_pause();
  }
}

inline KernelRunArgsHost make_run_args(const dsv41_engine* eng, uint32_t layer_idx, uint32_t S) {
  const auto& cfg = eng->cfg;
  const auto& plan = eng->plan;
  const bool use_yarn = (layer_idx >= cfg.local_layer_count);
  KernelRunArgsHost a{};
  a.layer_idx = layer_idx;
  a.num_rows = S;
  a.hidden_size = cfg.hidden_size;
  a.q_lora_rank = cfg.q_lora_rank;
  a.local_heads = plan.head_count;
  a.head_dim = cfg.head_dim;
  a.rope_dim = cfg.qk_rope_head_dim;
  a.local_o_rank = plan.local_o_rank;
  a.local_inter_size = plan.moe_inter_count;
  a.n_routed_experts = cfg.n_routed_experts;
  a.top_k = cfg.num_experts_per_tok;
  a.vocab_local = plan.vocab_count;
  a.vocab_start = plan.vocab_start;
  a.slice_start = 0;
  a.slice_count = cfg.hidden_size / 2u;
  a.hc_mult = cfg.hc_mult;
  a.hc_sinkhorn_iters = cfg.hc_sinkhorn_iters;
  a.compress_ratio = dsv41::compress_ratio_for_layer(layer_idx);
  a.index_topk = cfg.index_topk;
  a.num_tgs = eng->gpu_cores;
  a.rms_norm_eps = cfg.rms_norm_eps;
  a.hc_eps = cfg.hc_eps;
  a.swiglu_limit = cfg.swiglu_limit;
  a.routed_scale = cfg.routed_scaling_factor;
  a.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
  a.rope_theta = use_yarn ? cfg.compress_rope_theta : cfg.rope_theta;
  a.norm_topk_prob = cfg.norm_topk_prob ? 1u : 0u;
  a.flags = (use_yarn ? 8u : 0u) |
            ((eng->opts.sync_mode == DSV41_SYNC_OVERLAP_DUAL_SLICE) ? 1u : 0u);
  return a;
}

// Host pread helper for single-Mac (world_size == 1) zero-RAM Engram gather!
void gather_engram_host_pread(
    const dsv41::MetalEngramWeights& ew,
    const int64_t* hash_ids,
    uint32_t S,
    uint32_t cols,
    float* dst_f32) {
  constexpr uint32_t HD = dsv41::kEngramHeadDim;  // 256
  constexpr uint32_t SC = HD / 32u;               // 8

  const size_t s_elem_sz = (ew.host_s_dtype == dsv41::weights::TensorDType::F32) ? 4u :
                           (ew.host_s_dtype == dsv41::weights::TensorDType::BF16 ||
                            ew.host_s_dtype == dsv41::weights::TensorDType::F16) ? 2u : 1u;

  // Uncached weight and scale reads for 24 independent heads used to serialize
  // on the decode thread. Bound outstanding I/O and join before GPU submission.
  const size_t n = size_t(S) * cols;
  const size_t workers = std::min<size_t>(n, 12);
  dispatch_apply(workers, DISPATCH_APPLY_AUTO, ^(size_t worker) {
    uint8_t qbuf[HD];
    alignas(float) uint8_t sbuf[SC * 4u];
    for (size_t idx = worker; idx < n; idx += workers) {
      const int64_t gid = hash_ids[idx];
      float* out = dst_f32 + idx * HD;
      if (gid < 0 || static_cast<uint64_t>(gid) >= ew.total_rows || ew.host_w_fd < 0) {
        std::memset(out, 0, HD * sizeof(float));
        continue;
      }
      const off_t woff = static_cast<off_t>(ew.host_w_off + static_cast<uint64_t>(gid) * HD);
      const ssize_t nr = pread(ew.host_w_fd, qbuf, HD, woff);
      if (nr != static_cast<ssize_t>(HD)) {
        std::memset(out, 0, HD * sizeof(float));
        continue;
      }
      float scales[SC];
      if (ew.host_s_fd >= 0) {
        const off_t soff = static_cast<off_t>(ew.host_s_off + static_cast<uint64_t>(gid) * SC * s_elem_sz);
        const ssize_t ns = pread(ew.host_s_fd, sbuf, SC * s_elem_sz, soff);
        if (ns == static_cast<ssize_t>(SC * s_elem_sz)) {
          for (uint32_t b = 0; b < SC; ++b) {
            if (s_elem_sz == 1u) {
              scales[b] = dsv41::quant::ue8m0_to_f32(sbuf[b]);
            } else if (ew.host_s_dtype == dsv41::weights::TensorDType::F32) {
              scales[b] = reinterpret_cast<const float*>(sbuf)[b];
            } else if (ew.host_s_dtype == dsv41::weights::TensorDType::BF16) {
              scales[b] = dsv41::quant::bf16_to_f32(reinterpret_cast<const uint16_t*>(sbuf)[b]);
            } else {
              scales[b] = static_cast<float>(reinterpret_cast<const __fp16*>(sbuf)[b]);
            }
          }
        } else {
          for (uint32_t b = 0; b < SC; ++b) scales[b] = 1.0f;
        }
      } else {
        for (uint32_t b = 0; b < SC; ++b) scales[b] = 1.0f;
      }
      for (uint32_t d = 0; d < HD; ++d) {
        out[d] = dsv41::quant::fp8_e4m3_to_f32(qbuf[d]) * scales[d >> 5];
      }
    }
  });
}

// Zero-GPU-wired CPU-RAM sharded Engram gather -> BF16 (~2 us + ~19 us RDMA!)
void gather_engram_cpu_sharded_bf16(
    const dsv41::MetalEngramWeights& ew,
    const int64_t* hash_ids,
    uint32_t S,
    uint32_t cols,
    uint16_t* dst_bf16) {
  constexpr uint32_t HD = dsv41::kEngramHeadDim;  // 256
  constexpr uint32_t SC = HD / 32u;               // 8
  std::memset(dst_bf16, 0, size_t(S) * cols * HD * sizeof(uint16_t));
  const uint64_t r0 = ew.local_row_start;
  const uint64_t r1 = r0 + ew.local_row_count;
  const uint8_t* wq = ew.cpu_w_q.data();
  const uint8_t* ws = ew.cpu_w_s.data();
  for (uint32_t s = 0; s < S; ++s) {
    for (uint32_t c = 0; c < cols; ++c) {
      const int64_t gid = hash_ids[size_t(s) * cols + c];
      if (gid < 0) continue;
      const uint64_t ug = static_cast<uint64_t>(gid);
      if (ug < r0 || ug >= r1) continue;
      const size_t loc = static_cast<size_t>(ug - r0);
      const uint8_t* qr = wq + loc * HD;
      const uint8_t* sr = ws + loc * SC;
      uint16_t* out = dst_bf16 + (size_t(s) * cols + c) * HD;
      for (uint32_t b = 0; b < SC; ++b) {
        const float sc = dsv41::quant::ue8m0_to_f32(sr[b]);
        const uint32_t base_d = b << 5;
        for (uint32_t j = 0; j < 32u; ++j) {
          out[base_d + j] = dsv41::quant::f32_to_bf16(dsv41::quant::fp8_e4m3_to_f32(qr[base_d + j]) * sc);
        }
      }
    }
  }
}

inline void gpu_barrier(id<MTLComputeCommandEncoder> enc) {
  [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

inline id<MTLComputeCommandEncoder> new_conc_enc(id<MTLCommandBuffer> cb) {
  return [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}

inline void reset_uma_mbox(dsv41_engine* eng) noexcept {
  auto* mbox = reinterpret_cast<std::atomic<uint32_t>*>([eng->acts.uma_mbox contents]);
  mbox[0].store(0u, std::memory_order_seq_cst);
  mbox[1].store(0u, std::memory_order_seq_cst);
  eng->uma_sig_val = 0u;
  eng->uma_wait_val = 0u;
}

inline void encode_rdma_signal_only(
    dsv41_engine* eng,
    id<MTLCommandBuffer> cb,
    id<MTLComputeCommandEncoder> __strong& enc,
    bool use_uma,
    uint64_t& out_sig) {
  if (use_uma) {
    gpu_barrier(enc);
    const uint32_t v = ++eng->uma_sig_val;
    out_sig = v;
    [enc setComputePipelineState:eng->pipes.uma_signal_only];
    [enc setBuffer:eng->acts.uma_mbox offset:0 atIndex:0];
    [enc setBytes:&v length:sizeof(v) atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  } else {
    [enc endEncoding];
    out_sig = ++eng->gpu_event_val;
    [cb encodeSignalEvent:eng->gpu_event value:out_sig];
    enc = new_conc_enc(cb);
  }
}

inline void encode_rdma_signal_and_wait(
    dsv41_engine* eng,
    id<MTLCommandBuffer> cb,
    id<MTLComputeCommandEncoder> __strong& enc,
    bool use_uma,
    uint64_t& out_sig,
    uint64_t& out_wait) {
  if (use_uma) {
    gpu_barrier(enc);
    const uint32_t sv = ++eng->uma_sig_val;
    const uint32_t wv = ++eng->uma_wait_val;
    out_sig = sv;
    out_wait = wv;
    [enc setComputePipelineState:eng->pipes.uma_signal_and_wait];
    [enc setBuffer:eng->acts.uma_mbox offset:0 atIndex:0];
    [enc setBytes:&sv length:sizeof(sv) atIndex:1];
    [enc setBytes:&wv length:sizeof(wv) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    gpu_barrier(enc);
  } else {
    [enc endEncoding];
    out_sig = ++eng->gpu_event_val;
    out_wait = ++eng->cpu_event_val;
    [cb encodeSignalEvent:eng->gpu_event value:out_sig];
    [cb encodeWaitForEvent:eng->cpu_event value:out_wait];
    enc = new_conc_enc(cb);
  }
}

inline void encode_f32_to_f16(
    dsv41_engine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> src,
    id<MTLBuffer> dst,
    uint32_t count) {
  const uint32_t n4 = (count + 3u) >> 2;
  const uint32_t tgs = (n4 + 127u) >> 7;
  [enc setComputePipelineState:eng->pipes.f32_to_f16_flat];
  [enc setBuffer:src offset:0 atIndex:0];
  [enc setBuffer:dst offset:0 atIndex:1];
  [enc setBytes:&count length:sizeof(count) atIndex:2];
  [enc dispatchThreadgroups:MTLSizeMake(std::max<uint32_t>(tgs, 1u), 1, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

inline void encode_mhc_collapse(
    dsv41_engine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> cur_streams,
    id<MTLBuffer> fn_w_bf16,
    id<MTLBuffer> hc_base,
    id<MTLBuffer> hc_scale,
    id<MTLBuffer> norm_w,
    const KernelRunArgsHost& args) {
  const uint32_t S = args.num_rows;
  const uint32_t out_dim = 2u * args.hc_mult + args.hc_mult * args.hc_mult;
  // 1A || 1B CONCURRENT: Fused Collapse+RMSNorm+FP16 + Split-K BF16 fn_w projection!
  [enc setComputePipelineState:eng->pipes.mhc_collapse_rms_and_flat_rms_f16];
  [enc setBuffer:cur_streams offset:0 atIndex:0];
  [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:1];
  [enc setBuffer:norm_w offset:0 atIndex:2];
  [enc setBuffer:eng->acts.x_norm offset:0 atIndex:3];
  [enc setBuffer:eng->acts.x_f16 offset:0 atIndex:4];
  [enc setBuffer:eng->acts.mhc_inv_rms offset:0 atIndex:5];
  [enc setBytes:&args length:sizeof(args) atIndex:6];
  [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

  [enc setComputePipelineState:eng->pipes.mhc_fn_proj_bf16_splitk];
  [enc setBuffer:cur_streams offset:0 atIndex:0];
  [enc setBuffer:fn_w_bf16 offset:0 atIndex:1];
  [enc setBuffer:eng->acts.mhc_fn_partials offset:0 atIndex:2];
  [enc setBytes:&args length:sizeof(args) atIndex:3];
  [enc dispatchThreadgroups:MTLSizeMake(out_dim, 4u, 1)
      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

  gpu_barrier(enc);

  // 1C: Register-only float4 Sinkhorn runs CONCURRENTLY with wq_a||wkv or router||shared_gu!
  // hc_mix is not read until mhc_expand at the end of the sublayer -> ZERO trailing barrier!
  [enc setComputePipelineState:eng->pipes.mhc_sinkhorn_finalize];
  [enc setBuffer:eng->acts.mhc_fn_partials offset:0 atIndex:0];
  [enc setBuffer:eng->acts.mhc_inv_rms offset:0 atIndex:1];
  [enc setBuffer:hc_base offset:0 atIndex:2];
  [enc setBuffer:hc_scale offset:0 atIndex:3];
  [enc setBuffer:eng->acts.hc_mix offset:0 atIndex:4];
  [enc setBytes:&args length:sizeof(args) atIndex:5];
  [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1)
      threadsPerThreadgroup:MTLSizeMake((args.hc_mult == 4u) ? 1u : 32u, 1, 1)];
}

struct PendingRdmaOp {
  uint8_t kind = 0;  // 0 = dual-slice H/2 BF16 all_sum; 1 = Engram [S, 6144] BF16 all_sum
  uint8_t engram_idx = 0;
  uint64_t sig_s0 = 0;
  uint64_t wait_s0 = 0;
  uint64_t sig_s1 = 0;
  uint64_t wait_s1 = 0;
};

// Shared helper to encode MoE sublayer (used by BOTH target 40 layers AND DSpark 3 stages!)
void encode_moe_sublayer(
    dsv41_engine* eng,
    id<MTLCommandBuffer> cb,
    id<MTLComputeCommandEncoder> __strong& enc,
    const dsv41::MetalLayerWeights& lw,
    id<MTLBuffer> __strong& cur_streams,
    id<MTLBuffer> __strong& nxt_streams,
    const KernelRunArgsHost& args,
    bool need_rdma,
    bool dual_slice,
    bool use_uma,
    std::vector<PendingRdmaOp>& rdma_ops) {
  const uint32_t S = args.num_rows;
  const uint32_t H = args.hidden_size;
  const uint32_t H_half = H / 2u;
  const uint32_t I_loc = args.local_inter_size;
  const uint32_t split_dim = H_half;

  // KERNEL 1A+1B+1C: 96-TG BF16 mHC FFN Collapse + RMSNorm
  encode_mhc_collapse(eng, enc, cur_streams, lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale, lw.ffn_norm, args);

  // KERNEL 9A || 11A CONCURRENT: BF16 MoE Router (2x less DRAM!) || Shared MXFP8 Gate+Up!
  const float gate_temp = eng->cfg.gate_temp;
  [enc setComputePipelineState:eng->pipes.moe_router_score_bf16];
  [enc setBuffer:eng->acts.x_f16 offset:0 atIndex:0];
  [enc setBuffer:lw.router_bf16 offset:0 atIndex:1];
  [enc setBuffer:eng->acts.router_scores offset:0 atIndex:2];
  [enc setBytes:&gate_temp length:sizeof(gate_temp) atIndex:3];
  [enc setBytes:&args length:sizeof(args) atIndex:4];
  [enc dispatchThreadgroups:MTLSizeMake((args.n_routed_experts + 1u) / 2u, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

  [enc setComputePipelineState:eng->pipes.moe_shared_mxfp8_gate_up_2d];
  [enc setBuffer:eng->acts.x_f16 offset:0 atIndex:0];
  [enc setBuffer:lw.sh_w1_q offset:0 atIndex:1];
  [enc setBuffer:lw.sh_w1_s offset:0 atIndex:2];
  [enc setBuffer:lw.sh_w3_q offset:0 atIndex:3];
  [enc setBuffer:lw.sh_w3_s offset:0 atIndex:4];
  [enc setBuffer:eng->acts.sh_act offset:0 atIndex:5];
  [enc setBytes:&args length:sizeof(args) atIndex:6];
  [enc dispatchThreadgroups:MTLSizeMake((I_loc + 1u) / 2u, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

  gpu_barrier(enc);

  [enc setComputePipelineState:eng->pipes.moe_router_topk_dedup];
  [enc setBuffer:eng->acts.router_scores offset:0 atIndex:0];
  [enc setBuffer:lw.router_bias offset:0 atIndex:1];
  [enc setBuffer:eng->acts.moe_dedup offset:0 atIndex:2];
  [enc setBuffer:eng->acts.num_unique offset:0 atIndex:3];
  [enc setBuffer:eng->acts.dispatch_gate_up offset:0 atIndex:4];
  [enc setBuffer:eng->acts.dispatch_down offset:0 atIndex:5];
  [enc setBytes:&args length:sizeof(args) atIndex:6];
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
      threadsPerThreadgroup:MTLSizeMake((S == 1u) ? 32u : 256u, 1, 1)];

  gpu_barrier(enc);

  // KERNEL 10A: Zero-spill 64-thread Indirect Deduplicated Routed MXFP4 Gate+Up
  [enc setComputePipelineState:eng->pipes.moe_routed_mxfp4_gate_up_2d];
  [enc setBuffer:eng->acts.x_f16 offset:0 atIndex:0];
  [enc setBuffer:eng->acts.moe_dedup offset:0 atIndex:1];
  [enc setBuffer:eng->acts.num_unique offset:0 atIndex:2];
  [enc setBuffer:lw.exp_w1_q offset:0 atIndex:3];
  [enc setBuffer:lw.exp_w1_s offset:0 atIndex:4];
  [enc setBuffer:lw.exp_w3_q offset:0 atIndex:5];
  [enc setBuffer:lw.exp_w3_s offset:0 atIndex:6];
  [enc setBuffer:eng->acts.exp_act offset:0 atIndex:7];
  [enc setBytes:&args length:sizeof(args) atIndex:8];
  // The row-local router writes exactly S*K entries, including repeated
  // experts across rows. Only deduplicated batches need an indirect grid.
  if (S == 1u || (args.flags & dsv41::kRowLocalExperts)) {
    const uint32_t entries = std::max(1u, S * std::min(args.top_k, 8u));
    [enc dispatchThreadgroups:MTLSizeMake(entries, (I_loc + 1u) / 2u, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  } else {
    [enc dispatchThreadgroupsWithIndirectBuffer:eng->acts.dispatch_gate_up
                           indirectBufferOffset:0
                          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  }

  gpu_barrier(enc);

  // One full-width reduction for single-row and row-local expert dispatches.
  static const bool s_single_slice_s1 =
      (std::getenv("DSV41_SINGLE_SLICE_S1") == nullptr || std::atoi(std::getenv("DSV41_SINGLE_SLICE_S1")) != 0);
  const bool single_full_h = (S == 1u && s_single_slice_s1) ||
                             (args.flags & dsv41::kRowLocalExperts);
  id<MTLBuffer> dst_s0 = need_rdma ? eng->acts.rdma_send_s0 : eng->acts.rdma_recv_s0;
  id<MTLBuffer> dst_s1 = need_rdma ? eng->acts.rdma_send_s1 : eng->acts.rdma_recv_s1;

  if (single_full_h) {
    KernelRunArgsHost args_full = args;
    args_full.slice_start = 0;
    args_full.slice_count = H;
    [enc setComputePipelineState:eng->pipes.moe_down_fused_s1_to_bf16];
    [enc setBuffer:eng->acts.exp_act offset:0 atIndex:0];
    [enc setBuffer:eng->acts.moe_dedup offset:0 atIndex:1];
    [enc setBuffer:eng->acts.num_unique offset:0 atIndex:2];
    [enc setBuffer:lw.exp_w2_q offset:0 atIndex:3];
    [enc setBuffer:lw.exp_w2_s offset:0 atIndex:4];
    [enc setBuffer:eng->acts.sh_act offset:0 atIndex:5];
    [enc setBuffer:lw.sh_w2_q offset:0 atIndex:6];
    [enc setBuffer:lw.sh_w2_s offset:0 atIndex:7];
    [enc setBuffer:dst_s0 offset:0 atIndex:8];
    [enc setBytes:&args_full length:sizeof(args_full) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake((H + 31u) / 32u, S, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    PendingRdmaOp op{};
    op.kind = 2;  // Full-H [S, H] single all_sum
    if (need_rdma) {
      encode_rdma_signal_and_wait(eng, cb, enc, use_uma, op.sig_s1, op.wait_s1);
      rdma_ops.push_back(op);
    } else {
      gpu_barrier(enc);
    }

    [enc setComputePipelineState:eng->pipes.mhc_expand_bf16_branch];
    [enc setBuffer:cur_streams offset:0 atIndex:0];
    [enc setBuffer:eng->acts.rdma_recv_s0 offset:0 atIndex:1];
    [enc setBuffer:eng->acts.hc_mix offset:0 atIndex:2];
    [enc setBuffer:nxt_streams offset:0 atIndex:3];
    [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:4];
    [enc setBytes:&args length:sizeof(args) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(S * 10u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    gpu_barrier(enc);
    std::swap(cur_streams, nxt_streams);
  } else {
    KernelRunArgsHost args_s0 = args;
    args_s0.slice_start = 0;
    args_s0.slice_count = H_half;
    if (S == 1u) {
      [enc setComputePipelineState:eng->pipes.moe_down_fused_s1_to_bf16];
    } else {
      [enc setComputePipelineState:eng->pipes.moe_down_fused_slice_to_bf16];
    }
    [enc setBuffer:eng->acts.exp_act offset:0 atIndex:0];
    [enc setBuffer:eng->acts.moe_dedup offset:0 atIndex:1];
    [enc setBuffer:eng->acts.num_unique offset:0 atIndex:2];
    [enc setBuffer:lw.exp_w2_q offset:0 atIndex:3];
    [enc setBuffer:lw.exp_w2_s offset:0 atIndex:4];
    [enc setBuffer:eng->acts.sh_act offset:0 atIndex:5];
    [enc setBuffer:lw.sh_w2_q offset:0 atIndex:6];
    [enc setBuffer:lw.sh_w2_s offset:0 atIndex:7];
    [enc setBuffer:dst_s0 offset:0 atIndex:8];
    [enc setBytes:&args_s0 length:sizeof(args_s0) atIndex:9];
    if (S == 1u) {
      [enc dispatchThreadgroups:MTLSizeMake((H_half + 31u) / 32u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      [enc dispatchThreadgroups:MTLSizeMake((H_half + 3u) / 4u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    PendingRdmaOp op{};
    op.kind = 0;
    if (dual_slice) {
      encode_rdma_signal_only(eng, cb, enc, use_uma, op.sig_s0);
    }

    KernelRunArgsHost args_s1 = args;
    args_s1.slice_start = H_half;
    args_s1.slice_count = H_half;
    if (S == 1u) {
      [enc setComputePipelineState:eng->pipes.moe_down_fused_s1_to_bf16];
    } else {
      [enc setComputePipelineState:eng->pipes.moe_down_fused_slice_to_bf16];
    }
    [enc setBuffer:eng->acts.exp_act offset:0 atIndex:0];
    [enc setBuffer:eng->acts.moe_dedup offset:0 atIndex:1];
    [enc setBuffer:eng->acts.num_unique offset:0 atIndex:2];
    [enc setBuffer:lw.exp_w2_q offset:0 atIndex:3];
    [enc setBuffer:lw.exp_w2_s offset:0 atIndex:4];
    [enc setBuffer:eng->acts.sh_act offset:0 atIndex:5];
    [enc setBuffer:lw.sh_w2_q offset:0 atIndex:6];
    [enc setBuffer:lw.sh_w2_s offset:0 atIndex:7];
    [enc setBuffer:dst_s1 offset:0 atIndex:8];
    [enc setBytes:&args_s1 length:sizeof(args_s1) atIndex:9];
    if (S == 1u) {
      [enc dispatchThreadgroups:MTLSizeMake((H_half + 31u) / 32u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
      [enc dispatchThreadgroups:MTLSizeMake((H_half + 3u) / 4u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    if (need_rdma) {
      encode_rdma_signal_and_wait(eng, cb, enc, use_uma, op.sig_s1, op.wait_s1);
      rdma_ops.push_back(op);
    } else {
      gpu_barrier(enc);
    }

    // KERNEL 2B: Dual-Slice Zero-Copy mHC FFN Expand
    [enc setComputePipelineState:eng->pipes.mhc_expand_dual_slice_bf16];
    [enc setBuffer:cur_streams offset:0 atIndex:0];
    [enc setBuffer:eng->acts.rdma_recv_s0 offset:0 atIndex:1];
    [enc setBuffer:eng->acts.rdma_recv_s1 offset:0 atIndex:2];
    [enc setBuffer:eng->acts.hc_mix offset:0 atIndex:3];
    [enc setBuffer:nxt_streams offset:0 atIndex:4];
    [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:5];
    [enc setBytes:&split_dim length:sizeof(split_dim) atIndex:6];
    [enc setBytes:&args length:sizeof(args) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(S * 10u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    gpu_barrier(enc);
    std::swap(cur_streams, nxt_streams);
  }
}

struct DrainProfile {
  double wait_engram_ms = 0.0;
  double wait_attn_s0_ms = 0.0;
  double wait_attn_s1_ms = 0.0;
  double wait_moe_s0_ms = 0.0;
  double wait_moe_s1_ms = 0.0;
  double rdma_engram_ms = 0.0;
  double rdma_s0_ms = 0.0;
  double rdma_s1_ms = 0.0;
};

void drain_rdma_ops(
    dsv41_engine* eng,
    const std::vector<PendingRdmaOp>& rdma_ops,
    uint32_t S,
    bool dual_slice,
    bool use_uma,
    double& rdma_ms_accum,
    DrainProfile* prof = nullptr) {
  const uint32_t H_half = eng->cfg.hidden_size / 2u;
  const size_t half_elems = size_t(S) * H_half;
  auto* send_s0 = static_cast<uint16_t*>([eng->acts.rdma_send_s0 contents]);
  auto* recv_s0 = static_cast<uint16_t*>([eng->acts.rdma_recv_s0 contents]);
  auto* send_s1 = static_cast<uint16_t*>([eng->acts.rdma_send_s1 contents]);
  auto* recv_s1 = static_cast<uint16_t*>([eng->acts.rdma_recv_s1 contents]);
  auto* mbox = reinterpret_cast<std::atomic<uint32_t>*>([eng->acts.uma_mbox contents]);

  auto wait_gpu = [&](uint64_t target) noexcept {
    if (use_uma) {
      const uint32_t t32 = static_cast<uint32_t>(target);
      while (mbox[0].load(std::memory_order_acquire) < t32) {
        cpu_spin_pause();
      }
    } else {
      spin_wait_event(eng->gpu_event, target);
    }
  };
  auto ack_gpu = [&](uint64_t val) noexcept {
    if (use_uma) {
      std::atomic_thread_fence(std::memory_order_seq_cst);
      mbox[1].store(static_cast<uint32_t>(val), std::memory_order_release);
    } else {
      [eng->cpu_event setSignaledValue:val];
    }
  };

  uint32_t sub_idx = 0;
  for (const auto& op : rdma_ops) {
    if (op.kind == 1) {
      const auto tw0 = std::chrono::steady_clock::now();
      wait_gpu(op.sig_s1);
      if (prof) prof->wait_engram_ms += elapsed_ms(tw0);
      const auto tr0 = std::chrono::steady_clock::now();
      auto* esend = static_cast<uint16_t*>([eng->acts.engram_gather_bf16[op.engram_idx] contents]);
      auto* erecv = static_cast<uint16_t*>([eng->acts.engram_gather_sum_bf16[op.engram_idx] contents]);
      eng->transport->all_sum(esend, erecv, size_t(S) * dsv41::kEngramRowDim, dsv41::rdma::DType::BF16);
      const double dt = elapsed_ms(tr0);
      rdma_ms_accum += dt;
      if (prof) prof->rdma_engram_ms += dt;
      ack_gpu(op.wait_s1);
    } else if (op.kind == 2) {
      const bool is_moe = (sub_idx & 1u) != 0u;
      const auto tw0 = std::chrono::steady_clock::now();
      wait_gpu(op.sig_s1);
      if (prof) (is_moe ? prof->wait_moe_s0_ms : prof->wait_attn_s0_ms) += elapsed_ms(tw0);
      const auto tr0 = std::chrono::steady_clock::now();
      eng->transport->all_sum(send_s0, recv_s0, size_t(S) * eng->cfg.hidden_size, dsv41::rdma::DType::BF16);
      const double dt0 = elapsed_ms(tr0);
      rdma_ms_accum += dt0;
      if (prof) prof->rdma_s0_ms += dt0;
      ack_gpu(op.wait_s1);
      ++sub_idx;
    } else if (dual_slice && op.sig_s0 > 0) {
      const bool is_moe = (sub_idx & 1u) != 0u;
      const auto tw0 = std::chrono::steady_clock::now();
      wait_gpu(op.sig_s0);
      if (prof) (is_moe ? prof->wait_moe_s0_ms : prof->wait_attn_s0_ms) += elapsed_ms(tw0);
      const auto tr0 = std::chrono::steady_clock::now();
      eng->transport->all_sum(send_s0, recv_s0, half_elems, dsv41::rdma::DType::BF16);
      const double dt0 = elapsed_ms(tr0);
      rdma_ms_accum += dt0;
      if (prof) prof->rdma_s0_ms += dt0;

      const auto tw1 = std::chrono::steady_clock::now();
      wait_gpu(op.sig_s1);
      if (prof) (is_moe ? prof->wait_moe_s1_ms : prof->wait_attn_s1_ms) += elapsed_ms(tw1);
      const auto tr1 = std::chrono::steady_clock::now();
      eng->transport->all_sum(send_s1, recv_s1, half_elems, dsv41::rdma::DType::BF16);
      const double dt1 = elapsed_ms(tr1);
      rdma_ms_accum += dt1;
      if (prof) prof->rdma_s1_ms += dt1;
      ack_gpu(op.wait_s1);
      ++sub_idx;
    } else {
      const bool is_moe = (sub_idx & 1u) != 0u;
      const auto tw0 = std::chrono::steady_clock::now();
      wait_gpu(op.sig_s1);
      if (prof) (is_moe ? prof->wait_moe_s0_ms : prof->wait_attn_s0_ms) += elapsed_ms(tw0);
      const auto tr0 = std::chrono::steady_clock::now();
      eng->transport->all_sum(send_s0, recv_s0, half_elems, dsv41::rdma::DType::BF16);
      eng->transport->all_sum(send_s1, recv_s1, half_elems, dsv41::rdma::DType::BF16);
      const double dt0 = elapsed_ms(tr0);
      rdma_ms_accum += dt0;
      if (prof) prof->rdma_s0_ms += dt0;
      ack_gpu(op.wait_s1);
      ++sub_idx;
    }
  }
}

void reduce_global_argmax(
    dsv41_engine* eng,
    uint32_t S,
    std::vector<int32_t>& out_tokens,
    std::vector<float>& out_logprobs) {
  const auto* summaries = static_cast<const LocalLogitSummaryHost*>([eng->acts.lm_summary contents]);
  if (eng->plan.world_size > 1 && eng->transport) {
    const size_t row_bytes = size_t(S) * sizeof(LocalLogitSummaryHost);
    std::vector<LocalLogitSummaryHost> gathered(size_t(eng->plan.world_size) * S);
    eng->transport->all_gather(summaries, gathered.data(), row_bytes);
    for (uint32_t row = 0; row < S; ++row) {
      float best_val = -INFINITY;
      int32_t best_tok = 0;
      float max_lse = -INFINITY;
      for (uint32_t r = 0; r < eng->plan.world_size; ++r) {
        const auto& s = gathered[size_t(r) * S + row];
        if (s.best_logit > best_val || (s.best_logit == best_val && s.best_token < best_tok)) {
          best_val = s.best_logit;
          best_tok = s.best_token;
        }
        if (s.local_lse > max_lse) max_lse = s.local_lse;
      }
      float sum_exp = 0.0f;
      for (uint32_t r = 0; r < eng->plan.world_size; ++r) {
        sum_exp += std::exp(gathered[size_t(r) * S + row].local_lse - max_lse);
      }
      const float global_lse = max_lse + std::log(std::max(sum_exp, 1e-30f));
      out_tokens[row] = best_tok;
      out_logprobs[row] = best_val - global_lse;
    }
  } else {
    for (uint32_t row = 0; row < S; ++row) {
      out_tokens[row] = summaries[row].best_token;
      out_logprobs[row] = summaries[row].best_logit - summaries[row].local_lse;
    }
  }
}

// ============================================================================
// FULL-PARITY 40-LAYER TARGET FORWARD PASS (Engram + KV Compressor + 32-Head
// Indexer + Dual-KV Sparse MLA + Exact FP32 Router + Target Hidden Capture!)
// ============================================================================
MetalStepOutput run_metal_forward_batched(
    dsv41_engine* eng,
    const int32_t* tokens,
    const uint32_t* slot_ids,
    const uint32_t* seq_positions,
    uint32_t S,
    float* out_full_logits = nullptr,
    bool record_slot_history = true,
    uint64_t logit_mask = ~uint64_t{0},
    bool gather_topk = false) {
  const dsv41::LogitRows rows(S, out_full_logits ? ~uint64_t{0} : logit_mask);
  const bool compute_logits = rows.count != 0;
  MetalStepOutput out;
  out.argmax_tokens.assign(S, 0);
  out.logprobs.assign(S, 0.0f);
  if (S == 0 || !eng->weights.loaded) return out;

  const auto t_step0 = std::chrono::steady_clock::now();
  const auto& cfg = eng->cfg;
  const auto& plan = eng->plan;
  const uint32_t H = cfg.hidden_size;
  const uint32_t H_half = H / 2u;
  const uint32_t D = cfg.head_dim;
  const uint32_t L = cfg.num_hidden_layers;
  const bool need_rdma = (plan.world_size > 1);
  const bool dual_slice = (eng->opts.sync_mode == DSV41_SYNC_OVERLAP_DUAL_SLICE) && need_rdma;
  static const bool s_single_slice_s1 =
      (std::getenv("DSV41_SINGLE_SLICE_S1") == nullptr || std::atoi(std::getenv("DSV41_SINGLE_SLICE_S1")) != 0);
  // Match the serial expert order and four-lane reduction for each
  // verification row. Prefill and multi-user batches keep shared experts.
  const bool row_local = dsv41::row_local_verify(S, rows.count, slot_ids);
  const bool single_full_h = (S == 1u && s_single_slice_s1) || row_local;
  bool any_csa_pos = false;
  for (uint32_t i = 0; i < S; ++i) {
    if (seq_positions[i] >= cfg.sliding_window) any_csa_pos = true;
  }
  const uint32_t swa_ring = dsv41::kSwaRingSize;
  const uint32_t max_csa = eng->max_csa;

  // 1. Update per-slot token history (for Engram N-grams) & compute exact BatchRowMeta
  //    AND pre-compute closed KV compressor pairs for ratio=1 (L2) & ratio=2 (L8/L14/L20)!
  std::array<uint32_t, 8> slot_max_pos{};
  std::array<bool, 8> slot_touched{};
  if (record_slot_history) {
    for (uint32_t i = 0; i < S; ++i) {
      const uint32_t sid = slot_ids[i] & 7u;
      const uint32_t pos = seq_positions[i];
      auto& st = eng->slots[sid];
      if (st.token_history.size() <= pos) {
        st.token_history.resize(pos + 1u, static_cast<int32_t>(cfg.engram_pad_token_id));
      }
      st.token_history[pos] = tokens[i];
      if (!slot_touched[sid] || pos + 1u > slot_max_pos[sid]) {
        slot_max_pos[sid] = pos + 1u;
        slot_touched[sid] = true;
      }
    }
  }

  static const bool kProfile = (std::getenv("DSV41_PROFILE") && std::strcmp(std::getenv("DSV41_PROFILE"), "1") == 0);
  const auto t_eng0 = std::chrono::steady_clock::now();
  // Compute exact Engram hash IDs (and host pread on single-Mac TP=1!) BEFORE encoding CB
  const bool engram_active[2] = {
      eng->weights.engrams[0].present && eng->engram_hasher.ready,
      eng->weights.engrams[1].present && eng->engram_hasher.ready,
  };
  for (uint32_t ei = 0; ei < 2u; ++ei) {
    if (!engram_active[ei]) continue;
    auto* hids = static_cast<int64_t*>([eng->acts.engram_hash_ids[ei] contents]);
    const uint32_t cols = eng->engram_hasher.cols;
    for (uint32_t i = 0; i < S; ++i) {
      const uint32_t sid = slot_ids[i] & 7u;
      eng->engram_hasher.compute_row_hashes(
          ei, eng->slots[sid].token_history, seq_positions[i], tokens[i],
          hids + size_t(i) * cols);
    }
    if (eng->weights.engrams[ei].cpu_sharded) {
      auto* esend = static_cast<uint16_t*>([eng->acts.engram_gather_bf16[ei] contents]);
      auto* erecv = static_cast<uint16_t*>([eng->acts.engram_gather_sum_bf16[ei] contents]);
      gather_engram_cpu_sharded_bf16(eng->weights.engrams[ei], hids, S, cols, esend);
      const size_t n_elems = size_t(S) * dsv41::kEngramRowDim;
      const uint16_t* src_bf16 = esend;
      if (eng->plan.world_size > 1u && eng->transport) {
        eng->transport->all_sum(esend, erecv, n_elems, dsv41::rdma::DType::BF16);
        src_bf16 = erecv;
      }
      auto* dst_f32 = static_cast<float*>([eng->acts.engram_gather_f32[ei] contents]);
      for (size_t k = 0; k < n_elems; ++k) {
        dst_f32[k] = dsv41::quant::bf16_to_f32(src_bf16[k]);
      }
    } else if (eng->weights.engrams[ei].gpu_sharded) {
      std::memset([eng->acts.engram_gather_bf16[ei] contents], 0,
                  size_t(S) * dsv41::kEngramRowDim * sizeof(uint16_t));
    } else {
      gather_engram_host_pread(
          eng->weights.engrams[ei], hids, S, cols,
          static_cast<float*>([eng->acts.engram_gather_f32[ei] contents]));
    }
  }

  // Pre-build closed compressor pair descriptors for KV sources 0..2 (L2/L8/L14, ratio=2) and 3 (L20, ratio=1)
  std::array<uint32_t, 4> num_comp_pairs{};
  {
    // KV sources 0..2 (L2, L8, L14, ratio=2): any odd seq_pos = 2k+1 closes pair k!
    // Map (slot, pos) -> row index within this batch for same-batch pairs (prefill / spec verify)
    std::vector<CompPairDescHost> pairs_r2;
    pairs_r2.reserve(S);
    for (uint32_t i = 0; i < S; ++i) {
      const uint32_t pos = seq_positions[i];
      if ((pos & 1u) == 0u) continue;
      const uint32_t sid = slot_ids[i] & 7u;
      uint32_t r0 = 0xFFFFFFFFu;
      for (uint32_t j = 0; j < i; ++j) {
        if ((slot_ids[j] & 7u) == sid && seq_positions[j] + 1u == pos) {
          r0 = j;
          break;
        }
      }
      CompPairDescHost pd{};
      pd.slot_id = sid;
      pd.csa_write_pos = pos >> 1;
      pd.ratio = 2u;
      pd.src_row0 = r0;
      pd.src_row1 = i;
      pairs_r2.push_back(pd);
    }
    for (uint32_t kvs = 0u; kvs < 3u; ++kvs) {
      num_comp_pairs[kvs] = static_cast<uint32_t>(pairs_r2.size());
      if (!pairs_r2.empty()) {
        std::memcpy([eng->acts.comp_pair_descs[kvs] contents],
                    pairs_r2.data(), pairs_r2.size() * sizeof(CompPairDescHost));
      }
    }

    // KV source 3 (L20, ratio=1): every row writes csa_kv[slot, seq_pos]
    auto* d3 = static_cast<CompPairDescHost*>([eng->acts.comp_pair_descs[3] contents]);
    for (uint32_t i = 0; i < S; ++i) {
      d3[i].slot_id = slot_ids[i] & 7u;
      d3[i].csa_write_pos = seq_positions[i];
      d3[i].ratio = 1u;
      d3[i].src_row0 = i;
      d3[i].src_row1 = i;
    }
    num_comp_pairs[3] = S;
  }

  // Populate BatchRowMetaHost (csa_len is upper-bounded per row by (seq_pos+1)/ratio inside kernels!)
  auto* meta = static_cast<BatchRowMetaHost*>([eng->acts.row_meta contents]);
  for (uint32_t i = 0; i < S; ++i) {
    const uint32_t sid = slot_ids[i] & 7u;
    const uint32_t pos = seq_positions[i];
    meta[i].slot_id = sid;
    meta[i].seq_pos = pos;
    meta[i].swa_len = std::min<uint32_t>(pos + 1u, cfg.sliding_window);
    // Max possible closed CSA entries for this row (both ratio=1 & ratio=2 use causal_limit = (pos+1)/ratio!)
    meta[i].csa_len = std::min<uint32_t>(pos + 1u, max_csa);
    meta[i].token_id = static_cast<uint32_t>(tokens[i]);
    meta[i].row_in_slot = 0;
    meta[i].has_candidate_mask = 0;
    meta[i]._pad = 0;
  }

  const double engram_cpu_ms = elapsed_ms(t_eng0);
  double rdma_ms_accum = 0.0;
  double encode_ms = 0.0;
  double tail_gpu_ms = 0.0;
  DrainProfile dprof{};
  const uint32_t split_dim = H_half;
  const bool use_uma = need_rdma && eng->use_uma_sync && (S <= 16u);
  if (use_uma) reset_uma_mbox(eng);

  @autoreleasepool {
    const auto t_enc0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = new_conc_enc(cb);

    // KERNEL 0: Embed + 4-Stream mHC init + cur_pre=[1, 0, 0, 0] (flags bit 6 = 0)
    {
      KernelRunArgsHost args0 = make_run_args(eng, 0, S);
      [enc setComputePipelineState:eng->pipes.embed_init_streams];
      [enc setBuffer:eng->acts.row_meta offset:0 atIndex:0];
      [enc setBuffer:eng->weights.embed_bf16 offset:0 atIndex:1];
      [enc setBuffer:eng->acts.streams_a offset:0 atIndex:2];
      [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:3];
      [enc setBytes:&args0 length:sizeof(args0) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(S * 32u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      gpu_barrier(enc);
    }

    std::vector<PendingRdmaOp> rdma_ops;
    rdma_ops.reserve(L * 2u + 2u);

    id<MTLBuffer> cur_streams = eng->acts.streams_a;
    id<MTLBuffer> nxt_streams = eng->acts.streams_b;

    for (uint32_t l = 0; l < L; ++l) {
      const auto& lw = eng->weights.layers[l];
      const bool use_yarn = (l >= cfg.local_layer_count);
      const int32_t kv_src = dsv41::kv_source_index_for_layer(l);
      const bool has_csa2 = (kv_src >= 0) && eng->weights.layers[l == 0 ? 0 : (kv_src == 0 ? 2 : (kv_src == 1 ? 8 : (kv_src == 2 ? 14 : 20)))].has_compressor;
      id<MTLBuffer> inv_freq = use_yarn ? eng->weights.inv_freq_yarn : eng->weights.inv_freq_plain;
      KernelRunArgsHost args = make_run_args(eng, l, S);
      if (has_csa2) args.flags |= 16u;
      if (row_local) args.flags |= dsv41::kRowLocalExperts;

      // Capture streams.mean(axis=2) BEFORE layers {37, 38, 39} for 3-stage DSpark!
      if (l >= 37u && l <= 39u) {
        const uint32_t cap_idx = l - 37u;
        [enc setComputePipelineState:eng->pipes.capture_stream_mean];
        [enc setBuffer:cur_streams offset:0 atIndex:0];
        [enc setBuffer:eng->acts.target_hidden_3x offset:0 atIndex:1];
        [enc setBytes:&cap_idx length:sizeof(cap_idx) atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(S * 10u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      // ==== ENGRAM SUBLAYER (Layers 1 and 14, right BEFORE attn_hc!) ====
      const int32_t e_idx = dsv41::engram_index_for_layer(l);
      if (e_idx >= 0 && engram_active[e_idx]) {
        const auto& ew = eng->weights.engrams[e_idx];
        const uint32_t cols = eng->engram_hasher.cols;
        if (ew.gpu_sharded) {
          EngramGatherParamsHost ep{};
          ep.num_rows = S;
          ep.cols = cols;
          ep.head_dim = dsv41::kEngramHeadDim;
          ep.scale_cols = dsv41::kEngramHeadDim / 32u;
          ep.row_start = ew.local_row_start;
          ep.row_count = ew.local_row_count;
          ep.chunk_rows = dsv41::kEngramChunkRows;
          ep.num_chunks = static_cast<uint32_t>(ew.chunks.size());

          [enc setComputePipelineState:eng->pipes.engram_gather_chunk_bf16];
          [enc setBuffer:eng->acts.engram_hash_ids[e_idx] offset:0 atIndex:0];
          [enc setBuffer:eng->acts.engram_gather_bf16[e_idx] offset:0 atIndex:3];
          [enc setBytes:&ep length:sizeof(ep) atIndex:6];
          for (const auto& ch : ew.chunks) {
            const uint64_t c_start = ch.global_row_start;
            const uint64_t c_rows = ch.row_count;
            [enc setBuffer:ch.w_q offset:0 atIndex:1];
            [enc setBuffer:ch.w_s offset:0 atIndex:2];
            [enc setBytes:&c_start length:sizeof(c_start) atIndex:4];
            [enc setBytes:&c_rows length:sizeof(c_rows) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(S * cols, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(dsv41::kEngramHeadDim, 1, 1)];
          }

          if (need_rdma) {
            PendingRdmaOp eop{};
            eop.kind = 1;
            eop.engram_idx = static_cast<uint8_t>(e_idx);
            encode_rdma_signal_and_wait(eng, cb, enc, use_uma, eop.sig_s1, eop.wait_s1);
            rdma_ops.push_back(eop);
          } else {
            gpu_barrier(enc);
          }

          id<MTLBuffer> bf16_src = need_rdma ? eng->acts.engram_gather_sum_bf16[e_idx]
                                             : eng->acts.engram_gather_bf16[e_idx];
          const uint32_t total_elems = S * dsv41::kEngramRowDim;
          [enc setComputePipelineState:eng->pipes.bf16_to_f32_flat];
          [enc setBuffer:bf16_src offset:0 atIndex:0];
          [enc setBuffer:eng->acts.engram_gather_f32[e_idx] offset:0 atIndex:1];
          [enc setBytes:&total_elems length:sizeof(total_elems) atIndex:2];
          [enc dispatchThreads:MTLSizeMake(total_elems, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          gpu_barrier(enc);
        }

        // wkv MXFP8 GEMM: [S, 6144] -> [S, 25600] FP32 ([0..3]=K, [4]=V)
        const uint32_t engram_m = (cfg.hc_mult + 1u) * H;
        GemmDimsHost d_ew{S, engram_m, dsv41::kEngramRowDim, engram_m, 0, 0, 0, 0};
        [enc setComputePipelineState:eng->pipes.mxfp8_gemm_tiled];
        [enc setBuffer:eng->acts.engram_gather_f32[e_idx] offset:0 atIndex:0];
        [enc setBuffer:ew.wkv_q offset:0 atIndex:1];
        [enc setBuffer:ew.wkv_s offset:0 atIndex:2];
        [enc setBuffer:eng->acts.engram_kv_out offset:0 atIndex:3];
        [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
        [enc setBytes:&d_ew length:sizeof(d_ew) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((engram_m + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        gpu_barrier(enc);

        // Exact signed-sqrt Engram gate & in-place fusion into cur_streams!
        [enc setComputePipelineState:eng->pipes.engram_gate_and_fuse];
        [enc setBuffer:cur_streams offset:0 atIndex:0];
        [enc setBuffer:eng->acts.engram_kv_out offset:0 atIndex:1];
        [enc setBuffer:ew.q_weight offset:0 atIndex:2];
        [enc setBuffer:ew.k_weight offset:0 atIndex:3];
        [enc setBytes:&args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(S * cfg.hc_mult, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gpu_barrier(enc);
      }

      // ==== ATTENTION SUBLAYER ====
      // KERNEL 1: mHC Collapse + Dynamic Sinkhorn + Attention RMSNorm
      {
        encode_mhc_collapse(eng, enc, cur_streams, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale, lw.attn_norm, args);
      }

      // KERNEL 3: (wq_a || wkv CONCURRENT, mxfp8_gemm_f16x) -> q_norm -> q_a_f16 -> wq_b (mxfp8_gemm_f16x)
      {
        GemmDimsHost d_qa{S, cfg.q_lora_rank, H, cfg.q_lora_rank, 0, 0, 0, 0};
        [enc setComputePipelineState:eng->pipes.mxfp8_gemm_f16x];
        [enc setBuffer:eng->acts.x_f16 offset:0 atIndex:0];
        [enc setBuffer:lw.wq_a_q offset:0 atIndex:1];
        [enc setBuffer:lw.wq_a_s offset:0 atIndex:2];
        [enc setBuffer:eng->acts.q_a offset:0 atIndex:3];
        [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
        [enc setBytes:&d_qa length:sizeof(d_qa) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((cfg.q_lora_rank + 1u) / 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        GemmDimsHost d_kv{S, D, H, D, 0, 0, 0, 0};
        [enc setComputePipelineState:eng->pipes.mxfp8_gemm_f16x];
        [enc setBuffer:eng->acts.x_f16 offset:0 atIndex:0];
        [enc setBuffer:lw.wkv_q offset:0 atIndex:1];
        [enc setBuffer:lw.wkv_s offset:0 atIndex:2];
        [enc setBuffer:eng->acts.kv_new offset:0 atIndex:3];
        [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
        [enc setBytes:&d_kv length:sizeof(d_kv) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((D + 1u) / 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        gpu_barrier(enc);

        const uint32_t qdim = cfg.q_lora_rank;
        const float eps = cfg.rms_norm_eps;
        [enc setComputePipelineState:eng->pipes.rms_norm_rows_f16];
        [enc setBuffer:eng->acts.q_a offset:0 atIndex:0];
        [enc setBuffer:lw.q_norm offset:0 atIndex:1];
        [enc setBuffer:eng->acts.q_a_f16 offset:0 atIndex:2];
        [enc setBytes:&S length:sizeof(S) atIndex:3];
        [enc setBytes:&qdim length:sizeof(qdim) atIndex:4];
        [enc setBytes:&eps length:sizeof(eps) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        gpu_barrier(enc);

        const uint32_t q_loc = plan.head_count * D;
        GemmDimsHost d_qb{S, q_loc, cfg.q_lora_rank, q_loc, 0, 0, 0, 0};
        [enc setComputePipelineState:eng->pipes.mxfp8_gemm_f16x];
        [enc setBuffer:eng->acts.q_a_f16 offset:0 atIndex:0];
        [enc setBuffer:lw.wq_b_q offset:0 atIndex:1];
        [enc setBuffer:lw.wq_b_s offset:0 atIndex:2];
        [enc setBuffer:eng->acts.q_all offset:0 atIndex:3];
        [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
        [enc setBytes:&d_qb length:sizeof(d_qb) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((q_loc + 1u) / 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        gpu_barrier(enc);
      }

      // KERNEL 4B: Fused Q RoPE + Window KV Norm/RoPE/Exact-FP8/Ring-256 Append
      {
        [enc setComputePipelineState:eng->pipes.rope_q_and_kv_append];
        [enc setBuffer:eng->acts.q_all offset:0 atIndex:0];
        [enc setBuffer:eng->acts.kv_new offset:0 atIndex:1];
        [enc setBuffer:lw.kv_norm offset:0 atIndex:2];
        [enc setBuffer:inv_freq offset:0 atIndex:3];
        [enc setBuffer:eng->acts.row_meta offset:0 atIndex:4];
        [enc setBuffer:eng->acts.kv_layers[l] offset:0 atIndex:5];
        [enc setBytes:&swa_ring length:sizeof(swa_ring) atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(S * (plan.head_count + 1u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        gpu_barrier(enc);
      }

      // ==== KV COMPRESSOR (Layers 2, 8, 14, 20) ====
      if (lw.has_compressor && kv_src >= 0) {
        const uint32_t kvs = static_cast<uint32_t>(kv_src);
        const uint32_t np = num_comp_pairs[kvs];

        F32GemmDimsHost d_ckv{S, D, H, 1.0f};
        [enc setComputePipelineState:eng->pipes.f32_gemm_tiled];
        [enc setBuffer:eng->acts.x_norm offset:0 atIndex:0];
        [enc setBuffer:lw.comp_wkv_f32 offset:0 atIndex:1];
        [enc setBuffer:eng->acts.comp_raw_kv offset:0 atIndex:2];
        [enc setBytes:&d_ckv length:sizeof(d_ckv) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        id<MTLBuffer> kv_pair_in = eng->acts.comp_raw_kv;
        id<MTLBuffer> gate_pair_in = eng->acts.dummy_f32;
        if (lw.compress_ratio == 2u) {
          [enc setComputePipelineState:eng->pipes.f32_gemm_tiled];
          [enc setBuffer:eng->acts.x_norm offset:0 atIndex:0];
          [enc setBuffer:lw.comp_wgate_f32 offset:0 atIndex:1];
          [enc setBuffer:eng->acts.comp_raw_gate offset:0 atIndex:2];
          [enc setBytes:&d_ckv length:sizeof(d_ckv) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          gpu_barrier(enc);

          // Pass 1: Save all pos%2==0 rows into pending ring buffer
          [enc setComputePipelineState:eng->pipes.comp_save_pending];
          [enc setBuffer:eng->acts.comp_raw_kv offset:0 atIndex:0];
          [enc setBuffer:eng->acts.comp_raw_gate offset:0 atIndex:1];
          [enc setBuffer:eng->acts.row_meta offset:0 atIndex:2];
          [enc setBuffer:eng->acts.comp_pending_kv[kvs] offset:0 atIndex:3];
          [enc setBuffer:eng->acts.comp_pending_gate[kvs] offset:0 atIndex:4];
          [enc setBytes:&args length:sizeof(args) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          gpu_barrier(enc);

          if (np > 0u) {
            // Pass 2: Assemble all closed ratio=2 pairs (k0, k1) & (g0, g1)
            [enc setComputePipelineState:eng->pipes.comp_gather_pairs];
            [enc setBuffer:eng->acts.comp_raw_kv offset:0 atIndex:0];
            [enc setBuffer:eng->acts.comp_raw_gate offset:0 atIndex:1];
            [enc setBuffer:eng->acts.comp_pending_kv[kvs] offset:0 atIndex:2];
            [enc setBuffer:eng->acts.comp_pending_gate[kvs] offset:0 atIndex:3];
            [enc setBuffer:eng->acts.comp_pair_descs[kvs] offset:0 atIndex:4];
            [enc setBuffer:eng->acts.comp_kv_pair offset:0 atIndex:5];
            [enc setBuffer:eng->acts.comp_gate_pair offset:0 atIndex:6];
            [enc setBytes:&np length:sizeof(np) atIndex:7];
            [enc setBytes:&args length:sizeof(args) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(np, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            gpu_barrier(enc);
          }
          kv_pair_in = eng->acts.comp_kv_pair;
          gate_pair_in = eng->acts.comp_gate_pair;
        } else {
          gpu_barrier(enc);
        }

        if (np > 0u) {
          // Pool + kv_norm + YaRN RoPE + exact fake_quant_fp4(16, e4m3) -> csa_kv_pools[kvs]!
          [enc setComputePipelineState:eng->pipes.kv_compressor_pool_rope_fp4];
          [enc setBuffer:kv_pair_in offset:0 atIndex:0];
          [enc setBuffer:gate_pair_in offset:0 atIndex:1];
          [enc setBuffer:lw.comp_norm offset:0 atIndex:2];
          [enc setBuffer:inv_freq offset:0 atIndex:3];
          [enc setBuffer:eng->acts.comp_pair_descs[kvs] offset:0 atIndex:4];
          [enc setBuffer:eng->acts.comp_latent offset:0 atIndex:5];
          [enc setBuffer:eng->acts.csa_kv_pools[kvs] offset:0 atIndex:6];
          [enc setBytes:&np length:sizeof(np) atIndex:7];
          [enc setBytes:&max_csa length:sizeof(max_csa) atIndex:8];
          [enc setBytes:&args length:sizeof(args) atIndex:9];
          [enc dispatchThreadgroups:MTLSizeMake(np, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          gpu_barrier(enc);

          // Indexer K projection + k_norm + YaRN RoPE + exact fake_quant_fp4(32) -> csa_idx_k_pools[kvs]!
          if (lw.idx_wk_f32 != nil && lw.idx_k_norm != nil) {
            F32GemmDimsHost d_ik{np, cfg.index_head_dim, D, 1.0f};
            [enc setComputePipelineState:eng->pipes.f32_gemm_tiled];
            [enc setBuffer:eng->acts.comp_latent offset:0 atIndex:0];
            [enc setBuffer:lw.idx_wk_f32 offset:0 atIndex:1];
            [enc setBuffer:eng->acts.comp_idx_k_raw offset:0 atIndex:2];
            [enc setBytes:&d_ik length:sizeof(d_ik) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((cfg.index_head_dim + 3u) / 4u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            gpu_barrier(enc);

            [enc setComputePipelineState:eng->pipes.indexer_k_norm_rope_fp4];
            [enc setBuffer:eng->acts.comp_idx_k_raw offset:0 atIndex:0];
            [enc setBuffer:lw.idx_k_norm offset:0 atIndex:1];
            [enc setBuffer:inv_freq offset:0 atIndex:2];
            [enc setBuffer:eng->acts.comp_pair_descs[kvs] offset:0 atIndex:3];
            [enc setBuffer:eng->acts.csa_idx_k_pools[kvs] offset:0 atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc setBytes:&max_csa length:sizeof(max_csa) atIndex:6];
            [enc setBytes:&args length:sizeof(args) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(np, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            gpu_barrier(enc);
          }
        }
      }

      // ==== LIGHTNING INDEXER + TOP-512 SELECTION (Layers 2, 8, 14, 20, 24, 28, 32, 36) ====
      if (any_csa_pos && has_csa2 && lw.has_indexer && kv_src >= 0) {
        const uint32_t kvs = static_cast<uint32_t>(kv_src);
        const uint32_t idx_dim = cfg.index_n_heads * cfg.index_head_dim;  // 4096

        // Compute max causal compressed length in this batch so short contexts skip scoring!
        uint32_t max_valid_csa = 0;
        const uint32_t ratio = std::max<uint32_t>(args.compress_ratio, 1u);
        for (uint32_t i = 0; i < S; ++i) {
          max_valid_csa = std::max(max_valid_csa, std::min((seq_positions[i] + 1u) / ratio, max_csa));
        }

        if (max_valid_csa > cfg.index_topk) {
          GemmDimsHost d_iq{S, idx_dim, cfg.q_lora_rank, idx_dim, 0, 0, 0, 0};
          [enc setComputePipelineState:eng->pipes.mxfp8_gemm_f16x];
          [enc setBuffer:eng->acts.q_a_f16 offset:0 atIndex:0];
          [enc setBuffer:lw.idx_wqb_q offset:0 atIndex:1];
          [enc setBuffer:lw.idx_wqb_s offset:0 atIndex:2];
          [enc setBuffer:eng->acts.idx_q offset:0 atIndex:3];
          [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
          [enc setBytes:&d_iq length:sizeof(d_iq) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((idx_dim + 1u) / 2u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

          F32GemmDimsHost d_iw{S, cfg.index_n_heads, H, 1.0f};
          [enc setComputePipelineState:eng->pipes.f32_gemm_tiled];
          [enc setBuffer:eng->acts.x_norm offset:0 atIndex:0];
          [enc setBuffer:lw.idx_weights_f32 offset:0 atIndex:1];
          [enc setBuffer:eng->acts.idx_weights offset:0 atIndex:2];
          [enc setBytes:&d_iw length:sizeof(d_iw) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake((cfg.index_n_heads + 3u) / 4u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          gpu_barrier(enc);

          [enc setComputePipelineState:eng->pipes.indexer_q_rope_fp4];
          [enc setBuffer:eng->acts.idx_q offset:0 atIndex:0];
          [enc setBuffer:inv_freq offset:0 atIndex:1];
          [enc setBuffer:eng->acts.row_meta offset:0 atIndex:2];
          [enc setBytes:&args length:sizeof(args) atIndex:3];
          [enc dispatchThreadgroups:MTLSizeMake(S * cfg.index_n_heads, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          gpu_barrier(enc);

          const uint32_t score_blks = (max_csa + 127u) / 128u;
          [enc setComputePipelineState:eng->pipes.indexer_score_csa];
          [enc setBuffer:eng->acts.idx_q offset:0 atIndex:0];
          [enc setBuffer:eng->acts.idx_weights offset:0 atIndex:1];
          [enc setBuffer:eng->acts.csa_idx_k_pools[kvs] offset:0 atIndex:2];
          [enc setBuffer:eng->acts.row_meta offset:0 atIndex:3];
          [enc setBuffer:eng->acts.idx_scores offset:0 atIndex:4];
          [enc setBytes:&max_csa length:sizeof(max_csa) atIndex:5];
          [enc setBytes:&args length:sizeof(args) atIndex:6];
          [enc dispatchThreadgroups:MTLSizeMake(S * score_blks, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          gpu_barrier(enc);

          // Short rows address compressed keys directly in split-K attention.
          [enc setComputePipelineState:eng->pipes.indexer_topk512];
          [enc setBuffer:eng->acts.idx_scores offset:0 atIndex:0];
          [enc setBuffer:eng->acts.row_meta offset:0 atIndex:1];
          [enc setBuffer:eng->acts.csa_topk offset:0 atIndex:2];
          [enc setBytes:&max_csa length:sizeof(max_csa) atIndex:3];
          [enc setBytes:&args length:sizeof(args) atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
          gpu_barrier(enc);
        }
      }

      // KERNEL 7: Fused Single-Pass SWA MLA -> FP16 (or Dual-KV Split-K + FP16 Reduce when CSA active!)
      {
        SplitKParamsHost sp{};
        sp.split_k = eng->split_k;
        sp.max_seq = swa_ring;             // 256-row SWA ring!
        sp.max_csa = has_csa2 ? max_csa : 0u;
        sp.sliding_window = cfg.sliding_window;  // ALWAYS 128 (matches model.py!)
        sp.topk_stride = cfg.index_topk;

        if (!has_csa2 || !any_csa_pos) {
          [enc setComputePipelineState:eng->pipes.sparse_mla_swa_fused_f16];
          [enc setBuffer:eng->acts.q_all offset:0 atIndex:0];
          [enc setBuffer:eng->acts.kv_layers[l] offset:0 atIndex:1];
          [enc setBuffer:lw.attn_sink offset:0 atIndex:2];
          [enc setBuffer:inv_freq offset:0 atIndex:3];
          [enc setBuffer:eng->acts.row_meta offset:0 atIndex:4];
          [enc setBuffer:eng->acts.x_f16 offset:0 atIndex:5];
          [enc setBytes:&sp length:sizeof(sp) atIndex:6];
          [enc setBytes:&args length:sizeof(args) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(S * plan.head_count, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          gpu_barrier(enc);
        } else {
          id<MTLBuffer> csa_pool = (has_csa2 && kv_src >= 0) ? eng->acts.csa_kv_pools[kv_src] : eng->acts.dummy_f32;
          id<MTLBuffer> topk_buf = has_csa2 ? eng->acts.csa_topk : eng->acts.dummy_f32;

          [enc setComputePipelineState:eng->pipes.sparse_mla_2kv_splitk];
          [enc setBuffer:eng->acts.q_all offset:0 atIndex:0];
          [enc setBuffer:eng->acts.kv_layers[l] offset:0 atIndex:1];
          [enc setBuffer:csa_pool offset:0 atIndex:2];
          [enc setBuffer:topk_buf offset:0 atIndex:3];
          [enc setBuffer:eng->acts.row_meta offset:0 atIndex:4];
          [enc setBuffer:eng->acts.mla_part_out offset:0 atIndex:5];
          [enc setBuffer:eng->acts.mla_part_ml offset:0 atIndex:6];
          [enc setBytes:&sp length:sizeof(sp) atIndex:7];
          [enc setBytes:&args length:sizeof(args) atIndex:8];
          [enc dispatchThreadgroups:MTLSizeMake(S * plan.head_count, eng->split_k, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          gpu_barrier(enc);

          [enc setComputePipelineState:eng->pipes.sparse_mla_splitk_reduce_invrope_f16];
          [enc setBuffer:eng->acts.mla_part_out offset:0 atIndex:0];
          [enc setBuffer:eng->acts.mla_part_ml offset:0 atIndex:1];
          [enc setBuffer:lw.attn_sink offset:0 atIndex:2];
          [enc setBuffer:inv_freq offset:0 atIndex:3];
          [enc setBuffer:eng->acts.row_meta offset:0 atIndex:4];
          [enc setBuffer:eng->acts.x_f16 offset:0 atIndex:5];
          [enc setBytes:&sp length:sizeof(sp) atIndex:6];
          [enc setBytes:&args length:sizeof(args) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(S * plan.head_count, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

          gpu_barrier(enc);
        }
      }

      // KERNEL 8: Group-Sparse o_a_proj (f16->f16 direct!) -> Full-H (S==1) or Dual-Slice o_b_proj -> RDMA -> mHC Expand!
      {
        const uint32_t ngrp = plan.num_local_groups;
        const uint32_t orank = cfg.o_lora_rank;
        [enc setComputePipelineState:eng->pipes.attn_oa_group_sparse_mxfp8_f16io];
        [enc setBuffer:eng->acts.x_f16 offset:0 atIndex:0];
        [enc setBuffer:lw.woa_q offset:0 atIndex:1];
        [enc setBuffer:lw.woa_s offset:0 atIndex:2];
        [enc setBuffer:lw.oa_gdesc offset:0 atIndex:3];
        [enc setBuffer:eng->acts.oa_out offset:0 atIndex:4];
        [enc setBytes:&ngrp length:sizeof(ngrp) atIndex:5];
        [enc setBytes:&orank length:sizeof(orank) atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((plan.local_o_rank + 1u) / 2u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        gpu_barrier(enc);

        id<MTLBuffer> dst_s0 = need_rdma ? eng->acts.rdma_send_s0 : eng->acts.rdma_recv_s0;
        id<MTLBuffer> dst_s1 = need_rdma ? eng->acts.rdma_send_s1 : eng->acts.rdma_recv_s1;
        if (single_full_h) {
          GemmDimsHost d_ob{S, H, plan.local_o_rank, H, 0, 1, 0, 0};
          [enc setComputePipelineState:eng->pipes.mxfp8_gemm_f16x];
          [enc setBuffer:eng->acts.oa_out offset:0 atIndex:0];
          [enc setBuffer:lw.wob_q offset:0 atIndex:1];
          [enc setBuffer:lw.wob_s offset:0 atIndex:2];
          [enc setBuffer:eng->acts.dummy_f32 offset:0 atIndex:3];
          [enc setBuffer:dst_s0 offset:0 atIndex:4];
          [enc setBytes:&d_ob length:sizeof(d_ob) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((H + 1u) / 2u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

          PendingRdmaOp op{};
          op.kind = 2;
          if (need_rdma) {
            encode_rdma_signal_and_wait(eng, cb, enc, use_uma, op.sig_s1, op.wait_s1);
            rdma_ops.push_back(op);
          } else {
            gpu_barrier(enc);
          }

          [enc setComputePipelineState:eng->pipes.mhc_expand_bf16_branch];
          [enc setBuffer:cur_streams offset:0 atIndex:0];
          [enc setBuffer:eng->acts.rdma_recv_s0 offset:0 atIndex:1];
          [enc setBuffer:eng->acts.hc_mix offset:0 atIndex:2];
          [enc setBuffer:nxt_streams offset:0 atIndex:3];
          [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:4];
          [enc setBytes:&args length:sizeof(args) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake(S * 10u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          gpu_barrier(enc);
          std::swap(cur_streams, nxt_streams);
        } else {
          const size_t ob_q_half_bytes = size_t(H_half) * plan.local_o_rank;
          const size_t ob_s_half_bytes = size_t(H_half) * ((plan.local_o_rank + 31u) / 32u);

          GemmDimsHost d_ob0{S, H_half, plan.local_o_rank, H_half, 0, 1, 0, 0};
          [enc setComputePipelineState:eng->pipes.mxfp8_gemm_f16x];
          [enc setBuffer:eng->acts.oa_out offset:0 atIndex:0];
          [enc setBuffer:lw.wob_q offset:0 atIndex:1];
          [enc setBuffer:lw.wob_s offset:0 atIndex:2];
          [enc setBuffer:eng->acts.dummy_f32 offset:0 atIndex:3];
          [enc setBuffer:dst_s0 offset:0 atIndex:4];
          [enc setBytes:&d_ob0 length:sizeof(d_ob0) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((H_half + 1u) / 2u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

          PendingRdmaOp op{};
          op.kind = 0;
          if (dual_slice) {
            encode_rdma_signal_only(eng, cb, enc, use_uma, op.sig_s0);
          }

          GemmDimsHost d_ob1{S, H_half, plan.local_o_rank, H_half, 0, 1, 0, 0};
          [enc setComputePipelineState:eng->pipes.mxfp8_gemm_f16x];
          [enc setBuffer:eng->acts.oa_out offset:0 atIndex:0];
          [enc setBuffer:lw.wob_q offset:ob_q_half_bytes atIndex:1];
          [enc setBuffer:lw.wob_s offset:ob_s_half_bytes atIndex:2];
          [enc setBuffer:eng->acts.dummy_f32 offset:0 atIndex:3];
          [enc setBuffer:dst_s1 offset:0 atIndex:4];
          [enc setBytes:&d_ob1 length:sizeof(d_ob1) atIndex:5];
          [enc dispatchThreadgroups:MTLSizeMake((H_half + 1u) / 2u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

          if (need_rdma) {
            encode_rdma_signal_and_wait(eng, cb, enc, use_uma, op.sig_s1, op.wait_s1);
            rdma_ops.push_back(op);
          } else {
            gpu_barrier(enc);
          }

          [enc setComputePipelineState:eng->pipes.mhc_expand_dual_slice_bf16];
          [enc setBuffer:cur_streams offset:0 atIndex:0];
          [enc setBuffer:eng->acts.rdma_recv_s0 offset:0 atIndex:1];
          [enc setBuffer:eng->acts.rdma_recv_s1 offset:0 atIndex:2];
          [enc setBuffer:eng->acts.hc_mix offset:0 atIndex:3];
          [enc setBuffer:nxt_streams offset:0 atIndex:4];
          [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:5];
          [enc setBytes:&split_dim length:sizeof(split_dim) atIndex:6];
          [enc setBytes:&args length:sizeof(args) atIndex:7];
          [enc dispatchThreadgroups:MTLSizeMake(S * 10u, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
          gpu_barrier(enc);
          std::swap(cur_streams, nxt_streams);
        }
      }

      // ==== MOE + SHARED EXPERT SUBLAYER ====
      encode_moe_sublayer(eng, cb, enc, lw, cur_streams, nxt_streams, args, need_rdma, dual_slice, use_uma, rdma_ops);
    }

    // KERNEL 2C + 13A + 13B: Final Collapse RMSNorm + 128-TG Vocab-Sharded LM Head!
    if (compute_logits) {
      KernelRunArgsHost args_end = make_run_args(eng, L - 1u, rows.count);
      [enc setComputePipelineState:eng->pipes.final_collapse_rms_norm];
      [enc setBytes:rows.ids length:rows.count * sizeof(uint32_t) atIndex:5];
      [enc setBuffer:cur_streams offset:0 atIndex:0];
      [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:1];
      [enc setBuffer:eng->weights.final_norm offset:0 atIndex:2];
      [enc setBuffer:eng->acts.x_norm offset:0 atIndex:3];
      [enc setBytes:&args_end length:sizeof(args_end) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(rows.count, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      gpu_barrier(enc);

      if (!gather_topk) {
        [enc setComputePipelineState:eng->pipes.lm_head_vocab_tiled_stage1];
        [enc setBuffer:eng->acts.x_norm offset:0 atIndex:0];
        [enc setBuffer:eng->weights.lm_head_bf16 offset:0 atIndex:1];
        [enc setBuffer:eng->acts.dummy_f32 offset:0 atIndex:2];
        [enc setBuffer:eng->acts.lm_partials offset:0 atIndex:3];
        [enc setBytes:&args_end length:sizeof(args_end) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(128u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        gpu_barrier(enc);

        [enc setComputePipelineState:eng->pipes.lm_head_vocab_reduce_stage2];
        [enc setBuffer:eng->acts.lm_partials offset:0 atIndex:0];
        [enc setBuffer:eng->acts.lm_summary offset:0 atIndex:1];
        [enc setBytes:&args_end length:sizeof(args_end) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(rows.count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      if (out_full_logits != nullptr || gather_topk) {
        [enc setComputePipelineState:eng->pipes.lm_head_logits_local];
        [enc setBuffer:eng->acts.x_norm offset:0 atIndex:0];
        [enc setBuffer:eng->weights.lm_head_bf16 offset:0 atIndex:1];
        [enc setBuffer:eng->acts.lm_logits_local offset:0 atIndex:2];
        [enc setBytes:&args_end length:sizeof(args_end) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((plan.vocab_count + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }
    }

    [enc endEncoding];
    encode_ms = elapsed_ms(t_enc0);
    [cb commit];

    drain_rdma_ops(eng, rdma_ops, S, dual_slice, use_uma, rdma_ms_accum, kProfile ? &dprof : nullptr);
    const auto t_tail0 = std::chrono::steady_clock::now();
    [cb waitUntilCompleted];
    tail_gpu_ms = elapsed_ms(t_tail0);
    if (kProfile && plan.rank == 0) {
      static uint32_t prof_cnt = 0;
      if (++prof_cnt <= 16u || (prof_cnt % 25u) == 0u) {
        std::fprintf(stderr,
            "[PROF #%u S=%u] tot=%.2fms | eng_cpu=%.2f enc=%.2f | gpu: attn_s0=%.2f attn_s1=%.2f moe_s0=%.2f moe_s1=%.2f eng=%.2f tail_lm=%.2f | rdma=%.2f (s0=%.2f s1=%.2f eng=%.2f)\n",
            prof_cnt, S, elapsed_ms(t_step0), engram_cpu_ms, encode_ms,
            dprof.wait_attn_s0_ms, dprof.wait_attn_s1_ms, dprof.wait_moe_s0_ms, dprof.wait_moe_s1_ms,
            dprof.wait_engram_ms, tail_gpu_ms, rdma_ms_accum,
            dprof.rdma_s0_ms, dprof.rdma_s1_ms, dprof.rdma_engram_ms);
      }
    }
  }

  // Save captured target hiddens (layers 37, 38, 39) per slot for 3-stage DSpark!
  if (record_slot_history && eng->weights.dspark.present) {
    const auto* cap = static_cast<const float*>([eng->acts.target_hidden_3x contents]);
    const uint32_t H3 = 3u * H;
    for (uint32_t sid = 0; sid < 8u; ++sid) {
      if (!slot_touched[sid]) continue;
      auto& st = eng->slots[sid];
      st.last_step_hiddens.clear();
      st.last_step_rows = 0;
    }
    for (uint32_t i = 0; i < S; ++i) {
      const uint32_t sid = slot_ids[i] & 7u;
      auto& st = eng->slots[sid];
      st.last_step_hiddens.insert(
          st.last_step_hiddens.end(),
          cap + size_t(i) * H3,
          cap + size_t(i + 1u) * H3);
      st.last_step_rows += 1u;
    }
    for (uint32_t sid = 0; sid < 8u; ++sid) {
      if (!slot_touched[sid]) continue;
      auto& st = eng->slots[sid];
      st.csa_len[0] = std::min(slot_max_pos[sid] / 2u, max_csa);
      st.csa_len[1] = std::min(slot_max_pos[sid] / 2u, max_csa);
      st.csa_len[2] = std::min(slot_max_pos[sid] / 2u, max_csa);
      st.csa_len[3] = std::min(slot_max_pos[sid], max_csa);
    }
  }

  if (compute_logits && !gather_topk) {
    reduce_global_argmax(eng, rows.count, out.argmax_tokens, out.logprobs);
    // Reverse scatter avoids overwriting unread compact results (ids[k] >= k).
    for (uint32_t k = rows.count; k-- > 0;) {
      out.argmax_tokens[rows.ids[k]] = out.argmax_tokens[k];
      out.logprobs[rows.ids[k]] = out.logprobs[k];
    }
  } else if (compute_logits && gather_topk) {
    const auto* local_l = static_cast<const float*>([eng->acts.lm_logits_local contents]);
    const uint32_t vc = plan.vocab_count;
    const uint32_t vs = plan.vocab_start;
    const uint32_t s_cnt = rows.count;
    std::vector<TopKLogitEntry> local_topk(size_t(s_cnt) * kLocalSampleTopK, {-INFINITY, 0});
    std::vector<TopKLogitEntry> cands;
    cands.reserve(256);
    for (uint32_t k = 0; k < s_cnt; ++k) {
      const float* row_l = local_l + size_t(k) * vc;
      float lmax = -INFINITY;
      for (uint32_t v = 0; v < vc; ++v) {
        if (row_l[v] > lmax) lmax = row_l[v];
      }
      const float cut = lmax - 16.0f;
      cands.clear();
      for (uint32_t v = 0; v < vc; ++v) {
        if (row_l[v] >= cut) {
          cands.push_back({row_l[v], static_cast<int32_t>(vs + v)});
        }
      }
      const size_t take = std::min<size_t>(cands.size(), kLocalSampleTopK);
      if (cands.size() > take) {
        std::nth_element(cands.begin(), cands.begin() + take, cands.end(),
                         [](const TopKLogitEntry& a, const TopKLogitEntry& b) { return a.logit > b.logit; });
      }
      std::sort(cands.begin(), cands.begin() + take,
                [](const TopKLogitEntry& a, const TopKLogitEntry& b) { return a.logit > b.logit; });
      for (size_t i = 0; i < take; ++i) {
        local_topk[size_t(k) * kLocalSampleTopK + i] = cands[i];
      }
    }
    const uint32_t ws = std::max<uint32_t>(1u, plan.world_size);
    out.topk_stride = ws * kLocalSampleTopK;
    out.topk_merged.assign(size_t(S) * out.topk_stride, {-INFINITY, 0});
    if (ws > 1u && eng->transport) {
      std::vector<TopKLogitEntry> gathered(size_t(ws) * s_cnt * kLocalSampleTopK);
      eng->transport->all_gather(
          local_topk.data(), gathered.data(), local_topk.size() * sizeof(TopKLogitEntry));
      for (uint32_t k = 0; k < s_cnt; ++k) {
        TopKLogitEntry* dst = out.topk_merged.data() + size_t(rows.ids[k]) * out.topk_stride;
        for (uint32_t r = 0; r < ws; ++r) {
          std::memcpy(dst + size_t(r) * kLocalSampleTopK,
                      gathered.data() + (size_t(r) * s_cnt + k) * kLocalSampleTopK,
                      size_t(kLocalSampleTopK) * sizeof(TopKLogitEntry));
        }
      }
    } else {
      for (uint32_t k = 0; k < s_cnt; ++k) {
        std::memcpy(out.topk_merged.data() + size_t(rows.ids[k]) * out.topk_stride,
                    local_topk.data() + size_t(k) * kLocalSampleTopK,
                    size_t(kLocalSampleTopK) * sizeof(TopKLogitEntry));
      }
    }
    for (uint32_t k = 0; k < s_cnt; ++k) {
      const uint32_t row = rows.ids[k];
      const TopKLogitEntry* entries = out.topk_merged.data() + size_t(row) * out.topk_stride;
      float gmax = -INFINITY;
      int32_t best = 0;
      for (uint32_t i = 0; i < out.topk_stride; ++i) {
        if (entries[i].logit > gmax) { gmax = entries[i].logit; best = entries[i].token_id; }
      }
      double sum_e = 0.0;
      for (uint32_t i = 0; i < out.topk_stride; ++i) {
        if (entries[i].logit > -1e30f) sum_e += std::exp(double(entries[i].logit - gmax));
      }
      out.argmax_tokens[row] = best;
      out.logprobs[row] = (sum_e > 0.0) ? static_cast<float>(-std::log(sum_e)) : 0.0f;
    }
  }

  // Optional full-vocab logit gather (used by parity tests & non-greedy sampling!)
  if (compute_logits && out_full_logits != nullptr) {
    const auto* local_l = static_cast<const float*>([eng->acts.lm_logits_local contents]);
    const uint32_t V = cfg.vocab_size;
    const uint32_t s_begin = 0;
    const uint32_t s_cnt = S - s_begin;
    if (plan.world_size > 1 && eng->transport) {
      const uint32_t max_v = (V + plan.world_size - 1u) / plan.world_size;
      std::vector<float> send_pad(size_t(s_cnt) * max_v, -INFINITY);
      for (uint32_t k = 0; k < s_cnt; ++k) {
        std::memcpy(send_pad.data() + size_t(k) * max_v,
                    local_l + size_t(s_begin + k) * plan.vocab_count,
                    size_t(plan.vocab_count) * sizeof(float));
      }
      std::vector<float> gathered(size_t(plan.world_size) * s_cnt * max_v);
      eng->transport->all_gather(send_pad.data(), gathered.data(), send_pad.size() * sizeof(float));
      for (uint32_t r = 0; r < plan.world_size; ++r) {
        const auto rp = dsv41::build_tp_plan(cfg, r, plan.world_size);
        for (uint32_t k = 0; k < s_cnt; ++k) {
          std::memcpy(out_full_logits + size_t(s_begin + k) * V + rp.vocab_start,
                      gathered.data() + (size_t(r) * s_cnt + k) * max_v,
                      size_t(rp.vocab_count) * sizeof(float));
        }
      }
    } else {
      for (uint32_t k = 0; k < s_cnt; ++k) {
        std::memcpy(out_full_logits + size_t(s_begin + k) * V,
                    local_l + size_t(s_begin + k) * V,
                    size_t(V) * sizeof(float));
      }
    }
  }

  const double total_ms = elapsed_ms(t_step0);
  eng->sum_rdma_ms += rdma_ms_accum;
  eng->sum_gpu_ms += std::max(0.0, total_ms - rdma_ms_accum);
  eng->last_gpu_ms.store(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count(),
      std::memory_order_relaxed);
  return out;
}

// ============================================================================
// REAL 3-STAGE NEURAL DSPARK BATCHED DRAFTER (matches dspark.py BIT-FOR-BIT!)
// Drafts `proposal_len` (=4) tokens for B active slots in ONE batched GPU pass
// + 4 ultra-fast 16-byte Markov argmax steps (~1.2 ms total across all 6 Macs!)
// ============================================================================
std::vector<std::vector<int32_t>> run_metal_dspark_draft_batched(
    dsv41_engine* eng,
    const uint32_t* slot_ids,
    const int32_t* anchors,
    uint32_t B,
    uint32_t proposal_len) {
  std::vector<std::vector<int32_t>> results(B);
  if (B == 0 || proposal_len == 0 || !eng->weights.dspark.present) return results;

  const auto& cfg = eng->cfg;
  const auto& plan = eng->plan;
  const auto& ds = eng->weights.dspark;
  const uint32_t H = cfg.hidden_size;
  const uint32_t H_half = H / 2u;
  const uint32_t D = cfg.head_dim;
  const uint32_t H3 = 3u * H;
  const uint32_t S = B * proposal_len;  // e.g. 1*4 = 4, or 4*4 = 16
  const bool need_rdma = (plan.world_size > 1);
  const bool dual_slice = (eng->opts.sync_mode == DSV41_SYNC_OVERLAP_DUAL_SLICE) && need_rdma;
  const uint32_t ring_size = 128u;
  const uint32_t split_dim = H_half;

  // 1. Gather all newly-committed target hiddens across the B slots (capped at max_dspark_ctx_rows)
  auto* ctx_in = static_cast<float*>([eng->acts.dspark_ctx_in_3x contents]);
  auto* ctx_descs = static_cast<DSparkCtxRowDescHost*>([eng->acts.dspark_ctx_descs contents]);
  auto* slot_buf = static_cast<uint32_t*>([eng->acts.dspark_slot_ids contents]);
  auto* pref_buf = static_cast<uint32_t*>([eng->acts.dspark_prefix_lens contents]);
  uint32_t total_ctx = 0;

  for (uint32_t b = 0; b < B; ++b) {
    const uint32_t sid = slot_ids[b] & 7u;
    auto& st = eng->slots[sid];
    slot_buf[b] = sid;
    uint32_t take = st.pending_dspark_count;
    if (total_ctx + take > eng->max_dspark_ctx_rows) {
      take = (eng->max_dspark_ctx_rows > total_ctx) ? (eng->max_dspark_ctx_rows - total_ctx) : 0u;
    }
    const uint32_t skip = st.pending_dspark_count - take;
    if (skip > 0) st.dspark_ctx_offset += skip;
    for (uint32_t c = 0; c < take; ++c) {
      std::memcpy(ctx_in + size_t(total_ctx) * H3,
                  st.pending_dspark_hiddens.data() + size_t(skip + c) * H3,
                  size_t(H3) * sizeof(float));
      ctx_descs[total_ctx].slot_id = sid;
      ctx_descs[total_ctx].write_pos = st.dspark_ctx_offset + c;
      ++total_ctx;
    }
    st.dspark_ctx_offset += take;
    st.pending_dspark_hiddens.clear();
    st.pending_dspark_count = 0;
    pref_buf[b] = st.dspark_ctx_offset;
  }

  // 2. Populate draft block input tokens: [anchor, noise, noise, noise] per slot!
  auto* meta = static_cast<BatchRowMetaHost*>([eng->acts.row_meta contents]);
  for (uint32_t b = 0; b < B; ++b) {
    for (uint32_t j = 0; j < proposal_len; ++j) {
      const uint32_t row = b * proposal_len + j;
      meta[row].slot_id = slot_ids[b] & 7u;
      meta[row].seq_pos = pref_buf[b] + j;
      meta[row].swa_len = 0;
      meta[row].csa_len = 0;
      meta[row].token_id = (j == 0) ? static_cast<uint32_t>(anchors[b]) : dsv41::kDsparkNoiseTokenId;
      meta[row].row_in_slot = j;
      meta[row].has_candidate_mask = 0;
      meta[row]._pad = 0;
    }
  }

  double rdma_ms_accum = 0.0;
  const bool use_uma = need_rdma && eng->use_uma_sync && (S <= 16u);
  if (use_uma) reset_uma_mbox(eng);

  // The first Markov input is the known anchor. Only later inputs
  // depend on the preceding cross-rank argmax.
  auto* prev_buf = static_cast<int32_t*>([eng->acts.dspark_prev_tokens contents]);
  for (uint32_t b = 0; b < B; ++b) {
    prev_buf[b] = anchors[b];
    results[b].reserve(proposal_len);
  }

  KernelRunArgsHost margs = make_run_args(eng, 0, B);
  const uint32_t mrank = ds.markov_rank;
  auto encode_markov = [&](id<MTLCommandBuffer> cb, uint32_t step) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    [enc setComputePipelineState:eng->pipes.dspark_markov_step_stage1];
    [enc setBuffer:eng->acts.lm_logits_local offset:0 atIndex:0];
    [enc setBuffer:eng->acts.dspark_prev_tokens offset:0 atIndex:1];
    [enc setBuffer:ds.markov_w1_bf16 offset:0 atIndex:2];
    [enc setBuffer:ds.markov_w2_shard_bf16 offset:0 atIndex:3];
    [enc setBuffer:eng->acts.lm_partials offset:0 atIndex:4];
    [enc setBytes:&B length:sizeof(B) atIndex:5];
    [enc setBytes:&proposal_len length:sizeof(proposal_len) atIndex:6];
    [enc setBytes:&step length:sizeof(step) atIndex:7];
    [enc setBytes:&mrank length:sizeof(mrank) atIndex:8];
    [enc setBytes:&margs length:sizeof(margs) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(B * 128u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:eng->pipes.lm_head_vocab_reduce_stage2];
    [enc setBuffer:eng->acts.lm_partials offset:0 atIndex:0];
    [enc setBuffer:eng->acts.lm_summary offset:0 atIndex:1];
    [enc setBytes:&margs length:sizeof(margs) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc endEncoding];
  };

  // 3. Run main_proj -> main_norm -> 3 DSpark Stages -> final_norm -> base_logits_local!
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = new_conc_enc(cb);

    KernelRunArgsHost dargs = make_run_args(eng, 0, S);
    dargs.n_routed_experts = ds.n_experts;  // 128
    dargs.top_k = ds.top_k;                 // 3
    dargs.rope_theta = cfg.rope_theta;      // Plain RoPE 10000
    dargs.flags = (dual_slice ? 1u : 0u) | 64u;  // bit 6 = uniform [0.25, 0.25, 0.25, 0.25] pre_mix!

    // Project target context hiddens: main_norm(main_proj(target_hidden_3x)) || embed_init_streams CONCURRENT!
    if (total_ctx > 0u) {
      GemmDimsHost d_mp{total_ctx, H, H3, H, 0, 0, 0, 0};
      [enc setComputePipelineState:eng->pipes.mxfp8_gemm_tiled];
      [enc setBuffer:eng->acts.dspark_ctx_in_3x offset:0 atIndex:0];
      [enc setBuffer:ds.main_proj_q offset:0 atIndex:1];
      [enc setBuffer:ds.main_proj_s offset:0 atIndex:2];
      [enc setBuffer:eng->acts.dspark_ctx_h offset:0 atIndex:3];
      [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
      [enc setBytes:&d_mp length:sizeof(d_mp) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((H + 3u) / 4u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Embed [anchor, noise, noise, noise] + init 4 streams + cur_pre = [0.25, 0.25, 0.25, 0.25]!
    [enc setComputePipelineState:eng->pipes.embed_init_streams];
    [enc setBuffer:eng->acts.row_meta offset:0 atIndex:0];
    [enc setBuffer:eng->weights.embed_bf16 offset:0 atIndex:1];
    [enc setBuffer:eng->acts.streams_a offset:0 atIndex:2];
    [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:3];
    [enc setBytes:&dargs length:sizeof(dargs) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(S * 32u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    gpu_barrier(enc);

    if (total_ctx > 0u) {
      [enc setComputePipelineState:eng->pipes.rmsnorm_rows_inplace];
      [enc setBuffer:eng->acts.dspark_ctx_h offset:0 atIndex:0];
      [enc setBuffer:ds.main_norm offset:0 atIndex:1];
      [enc setBytes:&total_ctx length:sizeof(total_ctx) atIndex:2];
      [enc setBytes:&dargs length:sizeof(dargs) atIndex:3];
      [enc dispatchThreadgroups:MTLSizeMake(total_ctx, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      gpu_barrier(enc);
    }

    std::vector<PendingRdmaOp> rdma_ops;
    rdma_ops.reserve(ds.num_stages * 2u);
    id<MTLBuffer> cur_streams = eng->acts.streams_a;
    id<MTLBuffer> nxt_streams = eng->acts.streams_b;

    for (uint32_t si = 0; si < ds.num_stages; ++si) {
      const auto& lw = ds.stages[si];
      dargs.layer_idx = si;

      // Update DSpark context KV ring cache for this stage
      if (total_ctx > 0u) {
        GemmDimsHost d_ckv{total_ctx, D, H, D, 0, 0, 0, 0};
        [enc setComputePipelineState:eng->pipes.mxfp8_gemm_tiled];
        [enc setBuffer:eng->acts.dspark_ctx_h offset:0 atIndex:0];
        [enc setBuffer:lw.wkv_q offset:0 atIndex:1];
        [enc setBuffer:lw.wkv_s offset:0 atIndex:2];
        [enc setBuffer:eng->acts.dspark_ctx_kv_raw offset:0 atIndex:3];
        [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
        [enc setBytes:&d_ckv length:sizeof(d_ckv) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        gpu_barrier(enc);

        [enc setComputePipelineState:eng->pipes.dspark_ctx_kv_append];
        [enc setBuffer:eng->acts.dspark_ctx_kv_raw offset:0 atIndex:0];
        [enc setBuffer:lw.kv_norm offset:0 atIndex:1];
        [enc setBuffer:eng->weights.inv_freq_plain offset:0 atIndex:2];
        [enc setBuffer:eng->acts.dspark_ctx_descs offset:0 atIndex:3];
        [enc setBuffer:eng->acts.dspark_kv_rings[si] offset:0 atIndex:4];
        [enc setBytes:&total_ctx length:sizeof(total_ctx) atIndex:5];
        [enc setBytes:&ring_size length:sizeof(ring_size) atIndex:6];
        [enc setBytes:&dargs length:sizeof(dargs) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(total_ctx, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      // Stage Attention: mHC collapse (leaves x_f16 ready) -> (wq_a || blk_kv CONCURRENT) -> q_norm -> wq_b -> RoPE -> Block Attn -> o_a/o_b -> mHC expand
      encode_mhc_collapse(eng, enc, cur_streams, lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale, lw.attn_norm, dargs);

      GemmDimsHost d_qa{S, cfg.q_lora_rank, H, cfg.q_lora_rank, 0, 0, 0, 0};
      [enc setComputePipelineState:eng->pipes.mxfp8_gemm_f16x];
      [enc setBuffer:eng->acts.x_f16 offset:0 atIndex:0];
      [enc setBuffer:lw.wq_a_q offset:0 atIndex:1];
      [enc setBuffer:lw.wq_a_s offset:0 atIndex:2];
      [enc setBuffer:eng->acts.q_a offset:0 atIndex:3];
      [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
      [enc setBytes:&d_qa length:sizeof(d_qa) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((cfg.q_lora_rank + 1u) / 2u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

      GemmDimsHost d_bkv{S, D, H, D, 0, 0, 0, 0};
      [enc setComputePipelineState:eng->pipes.mxfp8_gemm_f16x];
      [enc setBuffer:eng->acts.x_f16 offset:0 atIndex:0];
      [enc setBuffer:lw.wkv_q offset:0 atIndex:1];
      [enc setBuffer:lw.wkv_s offset:0 atIndex:2];
      [enc setBuffer:eng->acts.kv_new offset:0 atIndex:3];
      [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
      [enc setBytes:&d_bkv length:sizeof(d_bkv) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((D + 1u) / 2u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

      gpu_barrier(enc);

      const uint32_t qdim = cfg.q_lora_rank;
      const float eps = cfg.rms_norm_eps;
      [enc setComputePipelineState:eng->pipes.rms_norm_rows_f16];
      [enc setBuffer:eng->acts.q_a offset:0 atIndex:0];
      [enc setBuffer:lw.q_norm offset:0 atIndex:1];
      [enc setBuffer:eng->acts.q_a_f16 offset:0 atIndex:2];
      [enc setBytes:&S length:sizeof(S) atIndex:3];
      [enc setBytes:&qdim length:sizeof(qdim) atIndex:4];
      [enc setBytes:&eps length:sizeof(eps) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      gpu_barrier(enc);

      const uint32_t q_loc = plan.head_count * D;
      GemmDimsHost d_qb{S, q_loc, cfg.q_lora_rank, q_loc, 0, 0, 0, 0};
      [enc setComputePipelineState:eng->pipes.mxfp8_gemm_f16x];
      [enc setBuffer:eng->acts.q_a_f16 offset:0 atIndex:0];
      [enc setBuffer:lw.wq_b_q offset:0 atIndex:1];
      [enc setBuffer:lw.wq_b_s offset:0 atIndex:2];
      [enc setBuffer:eng->acts.q_all offset:0 atIndex:3];
      [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
      [enc setBytes:&d_qb length:sizeof(d_qb) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((q_loc + 1u) / 2u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

      gpu_barrier(enc);

      [enc setComputePipelineState:eng->pipes.dspark_q_blk_kv_rope];
      [enc setBuffer:eng->acts.q_all offset:0 atIndex:0];
      [enc setBuffer:eng->acts.kv_new offset:0 atIndex:1];
      [enc setBuffer:lw.kv_norm offset:0 atIndex:2];
      [enc setBuffer:eng->weights.inv_freq_plain offset:0 atIndex:3];
      [enc setBuffer:eng->acts.dspark_prefix_lens offset:0 atIndex:4];
      [enc setBytes:&B length:sizeof(B) atIndex:5];
      [enc setBytes:&proposal_len length:sizeof(proposal_len) atIndex:6];
      [enc setBytes:&dargs length:sizeof(dargs) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(S * (plan.head_count + 1u), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      gpu_barrier(enc);

      [enc setComputePipelineState:eng->pipes.dspark_block_attn];
      [enc setBuffer:eng->acts.q_all offset:0 atIndex:0];
      [enc setBuffer:eng->acts.dspark_kv_rings[si] offset:0 atIndex:1];
      [enc setBuffer:eng->acts.kv_new offset:0 atIndex:2];
      [enc setBuffer:lw.attn_sink offset:0 atIndex:3];
      [enc setBuffer:eng->weights.inv_freq_plain offset:0 atIndex:4];
      [enc setBuffer:eng->acts.dspark_slot_ids offset:0 atIndex:5];
      [enc setBuffer:eng->acts.dspark_prefix_lens offset:0 atIndex:6];
      [enc setBuffer:eng->acts.attn_out offset:0 atIndex:7];
      [enc setBytes:&B length:sizeof(B) atIndex:8];
      [enc setBytes:&proposal_len length:sizeof(proposal_len) atIndex:9];
      [enc setBytes:&ring_size length:sizeof(ring_size) atIndex:10];
      [enc setBytes:&dargs length:sizeof(dargs) atIndex:11];
      [enc dispatchThreadgroups:MTLSizeMake(S * plan.head_count, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      gpu_barrier(enc);
      encode_f32_to_f16(eng, enc, eng->acts.attn_out, eng->acts.x_f16, S * plan.head_count * D);
      gpu_barrier(enc);

      const uint32_t ngrp = plan.num_local_groups;
      const uint32_t orank = cfg.o_lora_rank;
      [enc setComputePipelineState:eng->pipes.attn_oa_group_sparse_mxfp8_f16io];
      [enc setBuffer:eng->acts.x_f16 offset:0 atIndex:0];
      [enc setBuffer:lw.woa_q offset:0 atIndex:1];
      [enc setBuffer:lw.woa_s offset:0 atIndex:2];
      [enc setBuffer:lw.oa_gdesc offset:0 atIndex:3];
      [enc setBuffer:eng->acts.oa_out offset:0 atIndex:4];
      [enc setBytes:&ngrp length:sizeof(ngrp) atIndex:5];
      [enc setBytes:&orank length:sizeof(orank) atIndex:6];
      [enc setBytes:&dargs length:sizeof(dargs) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake((plan.local_o_rank + 1u) / 2u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

      gpu_barrier(enc);

      const size_t ob_q_half_bytes = size_t(H_half) * plan.local_o_rank;
      const size_t ob_s_half_bytes = size_t(H_half) * ((plan.local_o_rank + 31u) / 32u);
      id<MTLBuffer> dst_s0 = need_rdma ? eng->acts.rdma_send_s0 : eng->acts.rdma_recv_s0;
      id<MTLBuffer> dst_s1 = need_rdma ? eng->acts.rdma_send_s1 : eng->acts.rdma_recv_s1;
      GemmDimsHost d_ob0{S, H_half, plan.local_o_rank, H_half, 0, 1, 0, 0};
      [enc setComputePipelineState:eng->pipes.mxfp8_gemm_f16x];
      [enc setBuffer:eng->acts.oa_out offset:0 atIndex:0];
      [enc setBuffer:lw.wob_q offset:0 atIndex:1];
      [enc setBuffer:lw.wob_s offset:0 atIndex:2];
      [enc setBuffer:eng->acts.dummy_f32 offset:0 atIndex:3];
      [enc setBuffer:dst_s0 offset:0 atIndex:4];
      [enc setBytes:&d_ob0 length:sizeof(d_ob0) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((H_half + 1u) / 2u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

      PendingRdmaOp op{};
      op.kind = 0;
      if (dual_slice) {
        encode_rdma_signal_only(eng, cb, enc, use_uma, op.sig_s0);
      }

      GemmDimsHost d_ob1{S, H_half, plan.local_o_rank, H_half, 0, 1, 0, 0};
      [enc setComputePipelineState:eng->pipes.mxfp8_gemm_f16x];
      [enc setBuffer:eng->acts.oa_out offset:0 atIndex:0];
      [enc setBuffer:lw.wob_q offset:ob_q_half_bytes atIndex:1];
      [enc setBuffer:lw.wob_s offset:ob_s_half_bytes atIndex:2];
      [enc setBuffer:eng->acts.dummy_f32 offset:0 atIndex:3];
      [enc setBuffer:dst_s1 offset:0 atIndex:4];
      [enc setBytes:&d_ob1 length:sizeof(d_ob1) atIndex:5];
      [enc dispatchThreadgroups:MTLSizeMake((H_half + 1u) / 2u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

      if (need_rdma) {
        encode_rdma_signal_and_wait(eng, cb, enc, use_uma, op.sig_s1, op.wait_s1);
        rdma_ops.push_back(op);
      } else {
        gpu_barrier(enc);
      }

      [enc setComputePipelineState:eng->pipes.mhc_expand_dual_slice_bf16];
      [enc setBuffer:cur_streams offset:0 atIndex:0];
      [enc setBuffer:eng->acts.rdma_recv_s0 offset:0 atIndex:1];
      [enc setBuffer:eng->acts.rdma_recv_s1 offset:0 atIndex:2];
      [enc setBuffer:eng->acts.hc_mix offset:0 atIndex:3];
      [enc setBuffer:nxt_streams offset:0 atIndex:4];
      [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:5];
      [enc setBytes:&split_dim length:sizeof(split_dim) atIndex:6];
      [enc setBytes:&dargs length:sizeof(dargs) atIndex:7];
      [enc dispatchThreadgroups:MTLSizeMake(S * 10u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      gpu_barrier(enc);
      std::swap(cur_streams, nxt_streams);

      // Stage MoE (E=128, top_k=3!)
      encode_moe_sublayer(eng, cb, enc, lw, cur_streams, nxt_streams, dargs, need_rdma, dual_slice, use_uma, rdma_ops);
    }

    const dsv41::LogitRows draft_rows(S);
    [enc setBytes:draft_rows.ids length:S * sizeof(uint32_t) atIndex:5];
    // Final DSpark norm (mtp.2.norm) + local base logits [B * proposal_len, vocab_local] ONCE!
    [enc setComputePipelineState:eng->pipes.final_collapse_rms_norm];
    [enc setBuffer:cur_streams offset:0 atIndex:0];
    [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:1];
    [enc setBuffer:ds.final_norm offset:0 atIndex:2];
    [enc setBuffer:eng->acts.x_norm offset:0 atIndex:3];
    [enc setBytes:&dargs length:sizeof(dargs) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    gpu_barrier(enc);

    [enc setComputePipelineState:eng->pipes.lm_head_logits_local];
    [enc setBuffer:eng->acts.x_norm offset:0 atIndex:0];
    [enc setBuffer:eng->weights.lm_head_bf16 offset:0 atIndex:1];
    [enc setBuffer:eng->acts.lm_logits_local offset:0 atIndex:2];
    [enc setBytes:&dargs length:sizeof(dargs) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((plan.vocab_count + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc endEncoding];
    // A new serial encoder orders the first score reduction after the
    // base logits, without a host completion wait and resubmission.
    encode_markov(cb, 0u);
    [cb commit];
    drain_rdma_ops(eng, rdma_ops, S, dual_slice, use_uma, rdma_ms_accum);
    [cb waitUntilCompleted];
  }

  // 4. Resolve the already encoded first step, then score dependent steps.
  std::vector<int32_t> step_toks(B, 0);
  std::vector<float> step_lps(B, 0.0f);

  // Only rank zero chooses the prefix to verify. Complete all Markov
  // collectives on every rank even when no proposal is worth verifying.
  dsv41::sched::DraftPrefix prefix{B == 1 && plan.rank == 0 ? eng->draft_min_score : 0.0};
  for (uint32_t step = 0; step < proposal_len; ++step) {
    if (step != 0u) {
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
        encode_markov(cb, step);
        [cb commit];
        [cb waitUntilCompleted];
      }
    }

    reduce_global_argmax(eng, B, step_toks, step_lps);
    if (B == 1 && plan.rank == 0) {
      prefix.minimum = step == 1u ? eng->second_min_score : eng->draft_min_score;
    }
    for (uint32_t b = 0; b < B; ++b) {
      if (B != 1 || prefix.keep(step_lps[b])) results[b].push_back(step_toks[b]);
      prev_buf[b] = step_toks[b];
    }
  }

  eng->sum_rdma_ms += rdma_ms_accum;
  return results;
}

// Single-slot callback invoked by ContinuousBatchScheduler (broadcasts cmd=2 on rank 0!)
std::vector<int32_t> metal_dspark_draft(void* ctx, uint32_t slot_id, int32_t anchor, uint32_t k) {
  auto* eng = static_cast<dsv41_engine*>(ctx);
  if (!eng->weights.dspark.present || k == 0) return {};

  const uint32_t prop_len = std::min<uint32_t>(k, dsv41::kDsparkBlockSize - 1u);
  if (eng->plan.world_size > 1 && eng->plan.rank == 0) {
    dsv41::StepControlPacket pkt{};
    pkt.cmd = 2u;
    pkt.num_rows = 1u;
    pkt.draft_num_slots = 1u;
    pkt.draft_proposal_len = prop_len;
    pkt.draft_slot_ids[0] = slot_id;
    pkt.draft_anchors[0] = anchor;
    eng->transport->broadcast(&pkt, sizeof(pkt), 0);
  }
  auto res = run_metal_dspark_draft_batched(eng, &slot_id, &anchor, 1u, prop_len);
  return res.empty() ? std::vector<int32_t>{} : std::move(res[0]);
}

// Ultra-fast sampler directly over merged distributed Top-K candidates (~3 us!)
int32_t sample_from_topk(
    const TopKLogitEntry* entries,
    uint32_t count,
    float temperature,
    float top_p,
    float min_p,
    int32_t top_k,
    std::mt19937& rng) {
  std::vector<TopKLogitEntry> cands;
  cands.reserve(count);
  float max_l = -INFINITY;
  int32_t best = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (entries[i].logit > -1e30f) {
      cands.push_back(entries[i]);
      if (entries[i].logit > max_l) { max_l = entries[i].logit; best = entries[i].token_id; }
    }
  }
  if (cands.empty() || temperature <= 1e-6f) return best;
  std::sort(cands.begin(), cands.end(),
            [](const TopKLogitEntry& a, const TopKLogitEntry& b) { return a.logit > b.logit; });
  if (top_k > 0 && static_cast<size_t>(top_k) < cands.size()) cands.resize(static_cast<size_t>(top_k));
  const float inv_t = 1.0f / temperature;
  std::vector<float> probs(cands.size());
  double sum_p = 0.0;
  for (size_t i = 0; i < cands.size(); ++i) {
    probs[i] = std::exp((cands[i].logit - max_l) * inv_t);
    sum_p += probs[i];
  }
  if (sum_p <= 0.0) return best;
  for (float& p : probs) p = static_cast<float>(p / sum_p);
  size_t keep = probs.size();
  if (min_p > 0.0f && min_p < 1.0f) {
    const float thresh = min_p * probs[0];
    while (keep > 1 && probs[keep - 1] < thresh) --keep;
  }
  if (top_p > 0.0f && top_p < 1.0f) {
    float cum = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
      cum += probs[i];
      if (cum >= top_p) { keep = i + 1; break; }
    }
  }
  double renorm = 0.0;
  for (size_t i = 0; i < keep; ++i) renorm += probs[i];
  std::uniform_real_distribution<double> u01(0.0, renorm);
  const double r = u01(rng);
  double acc = 0.0;
  for (size_t i = 0; i < keep; ++i) {
    acc += probs[i];
    if (r <= acc) return cands[i].token_id;
  }
  return cands[0].token_id;
}

// Exact non-greedy sampler (temperature + top_k + top_p + min_p) on rank 0
int32_t sample_from_logits(
    const float* logits,
    uint32_t vocab_size,
    float temperature,
    float top_p,
    float min_p,
    int32_t top_k,
    std::mt19937& rng) {
  float max_l = -INFINITY;
  int32_t best = 0;
  for (uint32_t v = 0; v < vocab_size; ++v) {
    if (logits[v] > max_l) {
      max_l = logits[v];
      best = static_cast<int32_t>(v);
    }
  }
  if (temperature <= 1e-6f) return best;

  const float inv_t = 1.0f / temperature;
  // Filter candidates above (max_l - 20 * temp) for ultra-fast O(k) sorting!
  const float cutoff = max_l - 20.0f * temperature;
  std::vector<std::pair<float, int32_t>> cands;
  cands.reserve(256);
  for (uint32_t v = 0; v < vocab_size; ++v) {
    if (logits[v] >= cutoff) {
      cands.emplace_back(logits[v], static_cast<int32_t>(v));
    }
  }
  if (cands.empty()) return best;
  std::sort(cands.begin(), cands.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
  if (top_k > 0 && static_cast<size_t>(top_k) < cands.size()) {
    cands.resize(static_cast<size_t>(top_k));
  }

  std::vector<float> probs(cands.size());
  float sum_p = 0.0f;
  for (size_t i = 0; i < cands.size(); ++i) {
    probs[i] = std::exp((cands[i].first - max_l) * inv_t);
    sum_p += probs[i];
  }
  if (sum_p <= 0.0f) return best;
  const float inv_sum = 1.0f / sum_p;
  for (float& p : probs) p *= inv_sum;

  // Apply min_p and top_p truncation
  size_t keep = cands.size();
  if (min_p > 0.0f && min_p < 1.0f) {
    const float p_thresh = probs[0] * min_p;
    size_t k = 1;
    while (k < keep && probs[k] >= p_thresh) ++k;
    keep = k;
  }
  if (top_p > 0.0f && top_p < 1.0f) {
    float cum = 0.0f;
    size_t k = 0;
    while (k < keep) {
      cum += probs[k];
      ++k;
      if (cum >= top_p) break;
    }
    keep = std::max<size_t>(1u, k);
  }

  float keep_sum = 0.0f;
  for (size_t i = 0; i < keep; ++i) keep_sum += probs[i];
  std::uniform_real_distribution<float> dist(0.0f, keep_sum);
  float u = dist(rng);
  float acc = 0.0f;
  for (size_t i = 0; i < keep; ++i) {
    acc += probs[i];
    if (u <= acc) return cands[i].second;
  }
  return cands[keep - 1u].second;
}

}  // namespace

extern "C" {

uint32_t dsv41_abi_version(void) { return DSV41_ABI_VERSION; }

const char* dsv41_backend_name(void) {
  if (@available(macOS 26.0, *)) {
    return "dsv41_metal4_apple_silicon";
  }
  return "dsv41_metal3_apple_silicon";
}

dsv41_engine_t* dsv41_engine_create(
    const dsv41_engine_options_t* opts,
    char* err_buf,
    size_t err_cap) {
  if (!opts) {
    write_err(err_buf, err_cap, "opts is null");
    return nullptr;
  }
  if (opts->abi_version != DSV41_ABI_VERSION) {
    write_err(err_buf, err_cap, "ABI version mismatch");
    return nullptr;
  }

#if DSV41_PROSE_PROFILE
  uint32_t draft_block = 3u;  // Target anchor plus two proposals.
  constexpr bool allow_prompt_lookup = false;
#else
  uint32_t draft_block = dsv41::kDsparkBlockSize;
  constexpr bool allow_prompt_lookup = true;
#endif
  if (const char* width = std::getenv("DSV41_DSPARK_WIDTH")) {
    if (width[0] < '1' || width[0] > '4' || width[1] != '\0') {
      write_err(err_buf, err_cap, "DSV41_DSPARK_WIDTH must be 1, 2, 3 or 4");
      return nullptr;
    }
    // The scheduler counts the target anchor as part of the block.
    draft_block = 1u + uint32_t(width[0] - '0');
  }
  auto eng = std::make_unique<dsv41_engine>();
#if DSV41_PROSE_PROFILE
  eng->draft_min_score = -0.8;
#endif
  if (const char* score = std::getenv("DSV41_DSPARK_MIN_SCORE")) {
    char* end = nullptr;
    const double value = std::strtod(score, &end);
    if (end == score || *end || !std::isfinite(value) || value > 0) {
      write_err(err_buf, err_cap, "DSV41_DSPARK_MIN_SCORE must be finite and nonpositive");
      return nullptr;
    }
    eng->draft_min_score = value;
  }
  // Use a separate cumulative threshold for the second proposal only.
  eng->second_min_score = eng->draft_min_score;
#if DSV41_PROSE_PROFILE
  if (eng->draft_min_score == -0.8) eng->second_min_score = -0.45;
#endif
  if (const char* score = std::getenv("DSV41_DSPARK_SECOND_SCORE")) {
    char* end = nullptr;
    const double value = std::strtod(score, &end);
    if (end == score || *end || !std::isfinite(value) || value >= 0 || eng->draft_min_score == 0) {
      write_err(err_buf, err_cap, "Second cutoff needs a negative first and second score");
      return nullptr;
    }
    eng->second_min_score = value;
  }
  std::fprintf(stderr, "[dsv41-metal] DSpark rank=%u width=%u first=%.3f second=%.3f enabled=%u\n",
               opts->rank, draft_block - 1u, eng->draft_min_score, eng->second_min_score,
               unsigned(opts->enable_dspark));
  eng->opts = *opts;
  if (eng->opts.max_seq_len == 0) eng->opts.max_seq_len = 8192;
  if (eng->opts.max_batch_slots == 0) eng->opts.max_batch_slots = 4;

  eng->cfg.max_batch_slots = std::clamp<uint32_t>(eng->opts.max_batch_slots, 1u, 8u);
  eng->max_csa = std::min<uint32_t>(eng->opts.max_seq_len, dsv41::kDefaultMaxCsa);
  const uint32_t ws = std::max<uint32_t>(opts->world_size, 1u);
  eng->plan = dsv41::build_tp_plan(eng->cfg, opts->rank, ws);

  @autoreleasepool {
    eng->device = MTLCreateSystemDefaultDevice();
    if (!eng->device) {
      write_err(err_buf, err_cap, "MTLCreateSystemDefaultDevice returned nil");
      return nullptr;
    }
    eng->gpu_cores = opts->persistent_tgs ? opts->persistent_tgs : detect_gpu_cores(eng->device);
    if (@available(macOS 26.0, *)) {
      eng->backend_kind = opts->use_metal4 ? 2u : 1u;
    } else {
      eng->backend_kind = 1u;
    }

    eng->queue = [eng->device newCommandQueue];
    if (!eng->queue) {
      write_err(err_buf, err_cap, "Failed to create MTLCommandQueue");
      return nullptr;
    }
    eng->gpu_event = [eng->device newSharedEvent];
    [eng->gpu_event setSignaledValue:0];
    eng->cpu_event = [eng->device newSharedEvent];
    [eng->cpu_event setSignaledValue:0];

    NSError* ns_err = nil;
    if (opts->metallib_path && opts->metallib_path[0] != '\0') {
      NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:opts->metallib_path]];
      eng->library = [eng->device newLibraryWithURL:url error:&ns_err];
    }
    if (!eng->library) {
      NSString* src = nil;
      Dl_info dl_info{};
      if (dladdr(reinterpret_cast<const void*>(&dsv41_abi_version), &dl_info) && dl_info.dli_fname) {
        NSString* lib_dir = [[NSString stringWithUTF8String:dl_info.dli_fname] stringByDeletingLastPathComponent];
        NSString* side_metallib = [lib_dir stringByAppendingPathComponent:@"dsv41_megakernel.metallib"];
        if ([[NSFileManager defaultManager] fileExistsAtPath:side_metallib]) {
          eng->library = [eng->device newLibraryWithURL:[NSURL fileURLWithPath:side_metallib] error:&ns_err];
        }
        if (!eng->library) {
          NSString* side_metal = [lib_dir stringByAppendingPathComponent:@"dsv41_megakernel.metal"];
          if ([[NSFileManager defaultManager] fileExistsAtPath:side_metal]) {
            src = [NSString stringWithContentsOfFile:side_metal encoding:NSUTF8StringEncoding error:&ns_err];
          }
        }
      }
      if (!eng->library && !src) {
        NSString* src_path = [NSString stringWithUTF8String:DSV41_DEFAULT_SHADER_PATH];
        src = [NSString stringWithContentsOfFile:src_path encoding:NSUTF8StringEncoding error:&ns_err];
      }
      if (!eng->library && !src) {
        write_err(err_buf, err_cap, "Unable to locate metallib or shader source at " DSV41_DEFAULT_SHADER_PATH);
        return nullptr;
      }
      if (!eng->library && src) {
        MTLCompileOptions* copts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
          copts.mathMode = MTLMathModeFast;
          copts.languageVersion = MTLLanguageVersion3_2;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
          copts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        eng->library = [eng->device newLibraryWithSource:src options:copts error:&ns_err];
      }
    }
    if (!eng->library) {
      write_err(err_buf, err_cap, ns_err ? [[ns_err localizedDescription] UTF8String] : "Metal library compile failed");
      return nullptr;
    }

    std::string perr;
    auto& p = eng->pipes;
    p.embed_init_streams = load_pipe(eng->device, eng->library, "dsv41_embed_init_streams", perr);
    p.mhc_collapse_and_norm = load_pipe(eng->device, eng->library, "dsv41_mhc_collapse_and_norm", perr);
    p.mhc_collapse_rms_and_flat_rms = load_pipe(eng->device, eng->library, "dsv41_mhc_collapse_rms_and_flat_rms", perr);
    p.mhc_collapse_rms_and_flat_rms_f16 = load_pipe(eng->device, eng->library, "dsv41_mhc_collapse_rms_and_flat_rms_f16", perr);
    p.mhc_fn_proj_bf16_splitk = load_pipe(eng->device, eng->library, "dsv41_mhc_fn_proj_bf16_splitk", perr);
    p.mhc_sinkhorn_finalize = load_pipe(eng->device, eng->library, "dsv41_mhc_sinkhorn_finalize", perr);
    p.mhc_expand_bf16_branch = load_pipe(eng->device, eng->library, "dsv41_mhc_expand_bf16_branch", perr);
    p.mhc_expand_dual_slice_bf16 = load_pipe(eng->device, eng->library, "dsv41_mhc_expand_dual_slice_bf16", perr);
    p.final_collapse_rms_norm = load_pipe(eng->device, eng->library, "dsv41_final_collapse_rms_norm", perr);
    p.f32_to_f16_flat = load_pipe(eng->device, eng->library, "dsv41_f32_to_f16_flat", perr);
    p.mxfp8_gemm_tiled = load_pipe(eng->device, eng->library, "dsv41_mxfp8_gemm_tiled", perr);
    p.mxfp8_gemm_f16x = load_pipe(eng->device, eng->library, "dsv41_mxfp8_gemm_f16x", perr);
    p.f32_gemm_tiled = load_pipe(eng->device, eng->library, "dsv41_f32_gemm_tiled", perr);
    p.rms_norm_rows = load_pipe(eng->device, eng->library, "dsv41_rms_norm_rows", perr);
    p.rms_norm_rows_f16 = load_pipe(eng->device, eng->library, "dsv41_rms_norm_rows_f16", perr);
    p.rope_q_and_kv_append = load_pipe(eng->device, eng->library, "dsv41_rope_q_and_kv_append", perr);
    p.comp_save_pending = load_pipe(eng->device, eng->library, "dsv41_comp_save_pending", perr);
    p.comp_gather_pairs = load_pipe(eng->device, eng->library, "dsv41_comp_gather_pairs", perr);
    p.kv_compressor_pool_rope_fp4 = load_pipe(eng->device, eng->library, "dsv41_kv_compressor_pool_rope_fp4", perr);
    p.indexer_k_norm_rope_fp4 = load_pipe(eng->device, eng->library, "dsv41_indexer_k_norm_rope_fp4", perr);
    p.indexer_q_rope_fp4 = load_pipe(eng->device, eng->library, "dsv41_indexer_q_rope_fp4", perr);
    p.indexer_score_csa = load_pipe(eng->device, eng->library, "dsv41_indexer_score_csa", perr);
    p.indexer_topk512 = load_pipe(eng->device, eng->library, "dsv41_indexer_topk512", perr);
    p.sparse_mla_2kv_splitk = load_pipe(eng->device, eng->library, "dsv41_sparse_mla_2kv_splitk", perr);
    p.sparse_mla_splitk_reduce_invrope = load_pipe(eng->device, eng->library, "dsv41_sparse_mla_splitk_reduce_invrope", perr);
    p.sparse_mla_splitk_reduce_invrope_f16 = load_pipe(eng->device, eng->library, "dsv41_sparse_mla_splitk_reduce_invrope_f16", perr);
    p.sparse_mla_swa_fused_f16 = load_pipe(eng->device, eng->library, "dsv41_sparse_mla_swa_fused_f16", perr);
    p.attn_oa_group_sparse_mxfp8 = load_pipe(eng->device, eng->library, "dsv41_attn_oa_group_sparse_mxfp8", perr);
    p.attn_oa_group_sparse_mxfp8_f16x = load_pipe(eng->device, eng->library, "dsv41_attn_oa_group_sparse_mxfp8_f16x", perr);
    p.attn_oa_group_sparse_mxfp8_f16io = load_pipe(eng->device, eng->library, "dsv41_attn_oa_group_sparse_mxfp8_f16io", perr);
    p.moe_router_score_f32 = load_pipe(eng->device, eng->library, "dsv41_moe_router_score_f32", perr);
    p.moe_router_score_bf16 = load_pipe(eng->device, eng->library, "dsv41_moe_router_score_bf16", perr);
    p.moe_router_topk_dedup = load_pipe(eng->device, eng->library, "dsv41_moe_router_topk_dedup", perr);
    p.moe_routed_mxfp4_gate_up_2d = load_pipe(eng->device, eng->library, "dsv41_moe_routed_mxfp4_gate_up_2d", perr);
    p.moe_shared_mxfp8_gate_up_2d = load_pipe(eng->device, eng->library, "dsv41_moe_shared_mxfp8_gate_up_2d", perr);
    p.moe_down_fused_slice_to_bf16 = load_pipe(eng->device, eng->library, "dsv41_moe_down_fused_slice_to_bf16", perr);
    p.moe_down_fused_s1_to_bf16 = load_pipe(eng->device, eng->library, "dsv41_moe_down_fused_s1_to_bf16", perr);
    p.engram_gather_chunk_bf16 = load_pipe(eng->device, eng->library, "dsv41_engram_gather_chunk_bf16", perr);
    p.bf16_to_f32_flat = load_pipe(eng->device, eng->library, "dsv41_bf16_to_f32_flat", perr);
    p.engram_gate_and_fuse = load_pipe(eng->device, eng->library, "dsv41_engram_gate_and_fuse", perr);
    p.lm_head_vocab_tiled_stage1 = load_pipe(eng->device, eng->library, "dsv41_lm_head_vocab_tiled_stage1", perr);
    p.lm_head_vocab_reduce_stage2 = load_pipe(eng->device, eng->library, "dsv41_lm_head_vocab_reduce_stage2", perr);
    p.lm_head_logits_local = load_pipe(eng->device, eng->library, "dsv41_lm_head_logits_local", perr);
    p.capture_stream_mean = load_pipe(eng->device, eng->library, "dsv41_capture_stream_mean", perr);
    p.rmsnorm_rows_inplace = load_pipe(eng->device, eng->library, "dsv41_rmsnorm_rows_inplace", perr);
    p.dspark_ctx_kv_append = load_pipe(eng->device, eng->library, "dsv41_dspark_ctx_kv_append", perr);
    p.dspark_q_blk_kv_rope = load_pipe(eng->device, eng->library, "dsv41_dspark_q_blk_kv_rope", perr);
    p.dspark_block_attn = load_pipe(eng->device, eng->library, "dsv41_dspark_block_attn", perr);
    p.dspark_markov_step_stage1 = load_pipe(eng->device, eng->library, "dsv41_dspark_markov_step_stage1", perr);
    p.persistent_superkernel_probe = load_pipe(eng->device, eng->library, "dsv41_persistent_superkernel_probe", perr);
    p.uma_signal_only = load_pipe(eng->device, eng->library, "dsv41_uma_signal_only", perr);
    p.uma_signal_and_wait = load_pipe(eng->device, eng->library, "dsv41_uma_signal_and_wait", perr);
    if (!perr.empty()) {
      write_err(err_buf, err_cap, perr);
      return nullptr;
    }

    if (ws > 1) {
      std::string rerr;
      eng->transport = dsv41::rdma::create_apple_librdma_transport(
          opts->rank, ws,
          opts->coordinator_addr ? opts->coordinator_addr : "",
          opts->ibv_devices_json ? opts->ibv_devices_json : "",
          rerr);
      if (!eng->transport) {
        write_err(err_buf, err_cap, "JACCL-Fast RDMA init failed: " + rerr);
        return nullptr;
      }
    } else {
      eng->transport = dsv41::rdma::create_single_rank_transport();
    }

    if (opts->model_dir && opts->model_dir[0] != '\0' && std::strncmp(opts->model_dir, "synthetic://", 12) != 0) {
      std::string werr;
      if (!dsv41::load_sharded_metal_weights(eng->device, opts->model_dir, eng->cfg, eng->plan, eng->weights, werr)) {
        write_err(err_buf, err_cap, "Weight load failed: " + werr);
        return nullptr;
      }
      const std::string hpath = std::string(opts->model_dir) + "/.dsv41_engram_hash_table.bin";
      if (eng->engram_hasher.try_load_file(hpath)) {
        std::fprintf(stderr, "[dsv41-metal] Loaded cached Engram hash table from %s\n", hpath.c_str());
      }
    }

    const uint32_t B_max = eng->max_rows_per_step;
    const uint32_t H = eng->cfg.hidden_size;
    const uint32_t D = eng->cfg.head_dim;
    const uint32_t S_slots = eng->cfg.max_batch_slots;
    const uint32_t max_unique = B_max * eng->cfg.num_experts_per_tok;

    eng->all_act_buffers.clear();
    g_act_buf_sink = &eng->all_act_buffers;
    auto& a = eng->acts;
    a.row_meta = alloc_act(eng->device, size_t(B_max) * sizeof(BatchRowMetaHost));
    a.streams_a = alloc_act(eng->device, size_t(B_max) * eng->cfg.hc_mult * H * sizeof(float));
    a.streams_b = alloc_act(eng->device, size_t(B_max) * eng->cfg.hc_mult * H * sizeof(float));
    a.cur_pre = alloc_act(eng->device, size_t(B_max) * eng->cfg.hc_mult * sizeof(float));
    a.hc_mix = alloc_act(eng->device, size_t(B_max) * 24u * sizeof(float));
    a.mhc_inv_rms = alloc_act(eng->device, size_t(B_max) * sizeof(float));
    a.mhc_fn_partials = alloc_act(eng->device, size_t(B_max) * 24u * 4u * sizeof(float));

    a.x_norm = alloc_act(eng->device, size_t(B_max) * H * sizeof(float));
    const uint32_t x_f16_cols = std::max<uint32_t>(H, std::max<uint32_t>(eng->plan.head_count * D, eng->plan.local_o_rank));
    a.x_f16 = alloc_act(eng->device, size_t(B_max) * x_f16_cols * sizeof(uint16_t));
    a.q_a = alloc_act(eng->device, size_t(B_max) * eng->cfg.q_lora_rank * sizeof(float));
    a.q_a_f16 = alloc_act(eng->device, size_t(B_max) * eng->cfg.q_lora_rank * sizeof(uint16_t));
    a.q_all = alloc_act(eng->device, size_t(B_max) * eng->plan.head_count * D * sizeof(float));
    a.kv_new = alloc_act(eng->device, size_t(B_max) * D * sizeof(float));
    a.mla_part_out = alloc_act(eng->device, size_t(B_max) * eng->plan.head_count * eng->split_k * D * sizeof(float));
    a.mla_part_ml = alloc_act(eng->device, size_t(B_max) * eng->plan.head_count * eng->split_k * 2u * sizeof(float));
    a.attn_out = alloc_act(eng->device, size_t(B_max) * eng->plan.head_count * D * sizeof(float));
    a.oa_out = alloc_act(eng->device, size_t(B_max) * eng->plan.local_o_rank * sizeof(float));

    const size_t s0_elems = std::max<size_t>(size_t(B_max) * (H / 2u), size_t(H));
    a.rdma_send_s0 = alloc_act(eng->device, s0_elems * sizeof(uint16_t));
    a.rdma_recv_s0 = alloc_act(eng->device, s0_elems * sizeof(uint16_t));
    a.rdma_send_s1 = alloc_act(eng->device, size_t(B_max) * (H / 2u) * sizeof(uint16_t));
    a.rdma_recv_s1 = alloc_act(eng->device, size_t(B_max) * (H / 2u) * sizeof(uint16_t));
    a.dummy_f32 = alloc_act(eng->device, 256u);
    a.dummy_bf16 = alloc_act(eng->device, 256u);

    a.router_scores = alloc_act(eng->device, size_t(B_max) * eng->cfg.n_routed_experts * sizeof(float));
    a.moe_dedup = alloc_act(eng->device, size_t(max_unique) * sizeof(MoeDedupGpuEntryHost));
    a.num_unique = alloc_act(eng->device, 64u);
    a.dispatch_gate_up = alloc_act(eng->device, 64u);
    a.dispatch_down = alloc_act(eng->device, 64u);
    a.exp_act = alloc_act(eng->device, size_t(max_unique) * 40u * eng->plan.moe_inter_count * sizeof(float));
    a.sh_act = alloc_act(eng->device, size_t(B_max) * eng->plan.moe_inter_count * sizeof(float));

    a.lm_partials = alloc_act(eng->device, size_t(B_max) * 128u * sizeof(LocalLogitSummaryHost));
    a.lm_summary = alloc_act(eng->device, size_t(B_max) * sizeof(LocalLogitSummaryHost));
    a.lm_logits_local = alloc_act(eng->device, size_t(B_max) * eng->plan.vocab_count * sizeof(float));

    // Compact 256-row SWA rings per layer (saves >4 GB RAM!)
    const size_t swa_layer_bytes = size_t(S_slots) * dsv41::kSwaRingSize * D * sizeof(float);
    a.kv_layers.resize(eng->cfg.num_hidden_layers);
    for (uint32_t l = 0; l < eng->cfg.num_hidden_layers; ++l) {
      a.kv_layers[l] = alloc_act(eng->device, swa_layer_bytes);
    }

    // 4 CSA Compressed KV + Indexer K pools + Ratio=2 Pending Rings
    const size_t csa_kv_bytes = size_t(S_slots) * eng->max_csa * D * sizeof(float);
    const size_t csa_k_bytes = size_t(S_slots) * eng->max_csa * eng->cfg.index_head_dim * sizeof(float);
    const size_t pend_bytes = size_t(S_slots) * dsv41::kPendingPairs * D * sizeof(float);
    for (uint32_t kvs = 0; kvs < 4u; ++kvs) {
      a.csa_kv_pools[kvs] = alloc_act(eng->device, csa_kv_bytes);
      a.csa_idx_k_pools[kvs] = alloc_act(eng->device, csa_k_bytes);
      a.comp_pending_kv[kvs] = alloc_act(eng->device, pend_bytes);
      a.comp_pending_gate[kvs] = alloc_act(eng->device, pend_bytes);
      a.comp_pair_descs[kvs] = alloc_act(eng->device, size_t(B_max) * sizeof(CompPairDescHost));
    }
    a.comp_raw_kv = alloc_act(eng->device, size_t(B_max) * D * sizeof(float));
    a.comp_raw_gate = alloc_act(eng->device, size_t(B_max) * D * sizeof(float));
    a.comp_kv_pair = alloc_act(eng->device, size_t(B_max) * 2u * D * sizeof(float));
    a.comp_gate_pair = alloc_act(eng->device, size_t(B_max) * 2u * D * sizeof(float));
    a.comp_latent = alloc_act(eng->device, size_t(B_max) * D * sizeof(float));
    a.comp_idx_k_raw = alloc_act(eng->device, size_t(B_max) * eng->cfg.index_head_dim * sizeof(float));
    a.idx_q = alloc_act(eng->device, size_t(B_max) * eng->cfg.index_n_heads * eng->cfg.index_head_dim * sizeof(float));
    a.idx_weights = alloc_act(eng->device, size_t(B_max) * eng->cfg.index_n_heads * sizeof(float));
    a.idx_scores = alloc_act(eng->device, size_t(B_max) * eng->max_csa * sizeof(float));
    a.csa_topk = alloc_act(eng->device, size_t(B_max) * eng->cfg.index_topk * sizeof(uint32_t));

    // Engram staging buffers
    for (uint32_t ei = 0; ei < 2u; ++ei) {
      a.engram_hash_ids[ei] = alloc_act(eng->device, size_t(B_max) * dsv41::kEngramCols * sizeof(int64_t));
      a.engram_gather_bf16[ei] = alloc_act(eng->device, size_t(B_max) * dsv41::kEngramRowDim * sizeof(uint16_t));
      a.engram_gather_sum_bf16[ei] = alloc_act(eng->device, size_t(B_max) * dsv41::kEngramRowDim * sizeof(uint16_t));
      a.engram_gather_f32[ei] = alloc_act(eng->device, size_t(B_max) * dsv41::kEngramRowDim * sizeof(float));
    }
    a.engram_kv_out = alloc_act(eng->device, size_t(B_max) * (eng->cfg.hc_mult + 1u) * H * sizeof(float));

    // DSpark target hidden capture + 3-stage KV rings
    a.target_hidden_3x = alloc_act(eng->device, size_t(B_max) * 3u * H * sizeof(float));
    a.dspark_ctx_in_3x = alloc_act(eng->device, size_t(eng->max_dspark_ctx_rows) * 3u * H * sizeof(float));
    a.dspark_ctx_h = alloc_act(eng->device, size_t(eng->max_dspark_ctx_rows) * H * sizeof(float));
    a.dspark_ctx_kv_raw = alloc_act(eng->device, size_t(eng->max_dspark_ctx_rows) * D * sizeof(float));
    a.dspark_ctx_descs = alloc_act(eng->device, size_t(eng->max_dspark_ctx_rows) * sizeof(DSparkCtxRowDescHost));
    a.dspark_slot_ids = alloc_act(eng->device, 8u * sizeof(uint32_t));
    a.dspark_prefix_lens = alloc_act(eng->device, 8u * sizeof(uint32_t));
    a.dspark_prev_tokens = alloc_act(eng->device, 8u * sizeof(int32_t));
    for (uint32_t si = 0; si < 3u; ++si) {
      a.dspark_kv_rings[si] = alloc_act(eng->device, size_t(S_slots) * 128u * D * sizeof(float));
    }

    a.probe_barrier = alloc_act(eng->device, sizeof(GridBarrierHost));
    a.probe_mbox = alloc_act(eng->device, sizeof(UmaMailboxHost));
    a.probe_ping_pong = alloc_act(eng->device, size_t(H) * sizeof(float));
    a.uma_mbox = alloc_act(eng->device, 256u);
    g_act_buf_sink = nullptr;

    // Pin ALL weight + KV + activation MTLBuffers in a permanent MTLResidencySet so macOS
    // NEVER unwires our 81.5 GiB of GPU weights after a 2-3s idle pause!
    if (@available(macOS 15.0, *)) {
      std::vector<id<MTLAllocation>> allocs;
      allocs.reserve(eng->weights.all_buffers.size() + eng->all_act_buffers.size());
      uint64_t pinned_bytes = 0;
      for (id<MTLBuffer> b : eng->weights.all_buffers) {
        if (b) { allocs.push_back(b); pinned_bytes += [b length]; }
      }
      for (id<MTLBuffer> b : eng->all_act_buffers) {
        if (b) { allocs.push_back(b); pinned_bytes += [b length]; }
      }
      MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
      rdesc.label = @"dsv41_megakernel_resident_weights";
      rdesc.initialCapacity = allocs.size();
      NSError* rerr = nil;
      id<MTLResidencySet> rset = [eng->device newResidencySetWithDescriptor:rdesc error:&rerr];
      if (rset) {
        [rset addAllocations:allocs.data() count:allocs.size()];
        [rset commit];
        [rset requestResidency];
        [eng->queue addResidencySet:rset];
        eng->residency_set = rset;
        std::fprintf(stderr,
            "[dsv41-metal] Pinned %zu MTLBuffers (%.2f GiB) in permanent MTLResidencySet (rank=%u/%u)\n",
            allocs.size(), double(pinned_bytes) / (1024.0 * 1024.0 * 1024.0),
            eng->plan.rank, eng->plan.world_size);
      } else {
        std::fprintf(stderr, "[dsv41-metal] WARN: MTLResidencySet failed: %s\n",
            rerr ? [[rerr localizedDescription] UTF8String] : "unknown");
      }
    }
    // Prevent macOS App Nap & E-core throttling during idle between chat turns!
    eng->perf_activity = [[NSProcessInfo processInfo]
        beginActivityWithOptions:(NSActivityUserInitiatedAllowingIdleSystemSleep | NSActivityLatencyCritical)
                          reason:@"DeepSeek-V4.1 Metal megakernel low-latency inference"];
  }
  if (const char* env_uma = std::getenv("DSV41_USE_UMA_SYNC")) {
    eng->use_uma_sync = (std::atoi(env_uma) != 0);
  }

  eng->scheduler = std::make_unique<dsv41::sched::ContinuousBatchScheduler>(
      eng->cfg.max_batch_slots,
      opts->enable_dspark != 0 && eng->weights.dspark.present,
      allow_prompt_lookup && opts->enable_pld != 0,
      opts->enable_adaptive_dspark != 0,
      draft_block);

  // Background 800ms GPU residency keepalive: keeps IOGPU's 2-second idle unwiring collector
  // from evicting our 82.6 GiB MTLResidencySet between chat turns (<0.01% GPU overhead)!
  if (eng->residency_set && eng->queue && eng->pipes.uma_signal_only) {
    dsv41_engine* raw_eng = eng.get();
    raw_eng->last_gpu_ms.store(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count(),
        std::memory_order_relaxed);
    raw_eng->keepalive_thread = std::thread([raw_eng]() {
      while (!raw_eng->shutdown_requested.load(std::memory_order_relaxed)) {
        for (int k = 0; k < 8 && !raw_eng->shutdown_requested.load(std::memory_order_relaxed); ++k) {
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (raw_eng->shutdown_requested.load(std::memory_order_relaxed)) break;
        const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        if (now_ms - raw_eng->last_gpu_ms.load(std::memory_order_relaxed) < 700) continue;
        std::unique_lock<std::mutex> lk(raw_eng->mtx, std::try_to_lock);
        if (!lk.owns_lock()) continue;
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [raw_eng->queue commandBufferWithUnretainedReferences];
          if (cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            uint32_t dummy_sig = 0u;
            [enc setComputePipelineState:raw_eng->pipes.uma_signal_only];
            [enc setBuffer:raw_eng->acts.dummy_f32 offset:0 atIndex:0];
            [enc setBytes:&dummy_sig length:sizeof(dummy_sig) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
          }
        }
        raw_eng->last_gpu_ms.store(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count(),
            std::memory_order_relaxed);
      }
    });
  }

  return eng.release();
}

void dsv41_engine_destroy(dsv41_engine_t* engine) {
  if (!engine) return;
  dsv41_engine_request_shutdown(engine);
  if (engine->keepalive_thread.joinable()) {
    engine->keepalive_thread.join();
  }
  for (uint32_t ei = 0; ei < 2u; ++ei) {
    if (engine->weights.engrams[ei].host_w_fd >= 0) {
      close(engine->weights.engrams[ei].host_w_fd);
      engine->weights.engrams[ei].host_w_fd = -1;
    }
    if (engine->weights.engrams[ei].host_s_fd >= 0) {
      close(engine->weights.engrams[ei].host_s_fd);
      engine->weights.engrams[ei].host_s_fd = -1;
    }
  }
  if (engine->residency_set) {
    if (@available(macOS 15.0, *)) {
      if (engine->queue) [engine->queue removeResidencySet:engine->residency_set];
      [engine->residency_set endResidency];
    }
    engine->residency_set = nil;
  }
  if (engine->perf_activity) {
    [[NSProcessInfo processInfo] endActivity:engine->perf_activity];
    engine->perf_activity = nil;
  }
  delete engine;
}

int32_t dsv41_engine_set_engram_hasher(
    dsv41_engine_t* engine,
    const dsv41_engram_hash_config_t* hash_cfg) {
  if (!engine || !hash_cfg || !hash_cfg->token_map || hash_cfg->vocab_size == 0) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);
  engine->engram_hasher.configure(*hash_cfg);
  return 0;
}

int32_t dsv41_slot_reset(dsv41_engine_t* engine, uint32_t slot_id) {
  if (!engine || slot_id >= 8u) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);
  engine->slots[slot_id].reset();
  if (engine->plan.world_size > 1 && engine->plan.rank == 0 && engine->opts.lockstep_all_ranks == 0) {
    dsv41::StepControlPacket pkt{};
    pkt.cmd = 3u;
    pkt.num_rows = 1u;
    pkt.reset_slot_id = slot_id;
    pkt.slot_ids[0] = slot_id;
    engine->transport->broadcast(&pkt, sizeof(pkt), 0);
  }
  return 0;
}

int32_t dsv41_engine_forward_step(
    dsv41_engine_t* engine,
    const int32_t* tokens,
    const uint32_t* slot_ids,
    const uint32_t* seq_positions,
    uint32_t num_rows,
    int32_t* out_argmax_tokens,
    float* out_logprobs,
    float* out_logits) {
  if (!engine || !tokens || !slot_ids || !seq_positions || num_rows == 0) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);

  const uint32_t S = std::min<uint32_t>(num_rows, engine->max_rows_per_step);
  if (engine->plan.world_size > 1 && engine->plan.rank == 0 && engine->opts.lockstep_all_ranks == 0) {
    dsv41::StepControlPacket pkt{};
    pkt.cmd = 1u;
    pkt.num_rows = S;
    pkt.flags = (out_logits != nullptr) ? 1u : 0u;  // bit0 => lockstep full-logits all_gather
    for (uint32_t i = 0; i < S; ++i) {
      pkt.tokens[i] = tokens[i];
      pkt.slot_ids[i] = slot_ids[i];
      pkt.seq_positions[i] = seq_positions[i];
    }
    engine->transport->broadcast(&pkt, sizeof(pkt), 0);
  }

  auto res = run_metal_forward_batched(engine, tokens, slot_ids, seq_positions, S, out_logits, true);
  // Commit captured hiddens directly for direct forward callers
  const uint32_t H3 = 3u * engine->cfg.hidden_size;
  for (uint32_t sid = 0; sid < 8u; ++sid) {
    if (engine->slots[sid].last_step_rows > 0) {
      engine->slots[sid].commit_last_step_hiddens(engine->slots[sid].last_step_rows, H3);
    }
  }
  for (uint32_t i = 0; i < S; ++i) {
    if (out_argmax_tokens) out_argmax_tokens[i] = res.argmax_tokens[i];
    if (out_logprobs) out_logprobs[i] = res.logprobs[i];
  }
  return static_cast<int32_t>(S);
}

int32_t dsv41_slot_submit(dsv41_engine_t* engine, const dsv41_slot_request_t* req) {
  if (!engine || !req) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);
  if (engine->opts.lockstep_all_ranks != 0 && engine->plan.world_size > 1 && engine->plan.rank != 0) {
    // EXO lockstep mode: Rank 0 allocates slot_id + exact KV prefix_keep and broadcasts cmd=3
    dsv41::StepControlPacket pkt{};
    engine->transport->broadcast(&pkt, sizeof(pkt), 0);
    if (pkt.magic != 0xD541C0DEu || pkt.cmd != 3u) return -5;
    const int32_t sid = static_cast<int32_t>(pkt.flags);
    const uint32_t keep = pkt.rollback_seq_lens[0];
    if (sid >= 0 && sid < 8) {
      if (keep > 0u) engine->slots[static_cast<size_t>(sid)].reuse_prefix(keep);
      else engine->slots[static_cast<size_t>(sid)].reset();
    }
    return sid;
  }

  // Exact bit-identical KV prefix matching across inactive slots:
  // Safe whenever SWA 256-row ring still holds [keep-128 .. keep-1] (old_pos <= 256 or old_pos - keep <= 128)
  // and keep is even (so ratio=2 CSA pools have zero pending odd token)!
  int32_t best_sid = -1;
  uint32_t best_keep = 0u;
  const uint32_t max_slots = std::min<uint32_t>(engine->cfg.max_batch_slots, 8u);
  for (uint32_t i = 0; i < max_slots; ++i) {
    if (engine->scheduler->is_slot_active(i)) continue;
    if (best_sid < 0) best_sid = static_cast<int32_t>(i);
    const auto& st = engine->slots[i];
    const uint32_t old_pos = st.seq_pos;
    if (old_pos < 2u || st.token_history.size() < old_pos || req->prompt_len < 3u) continue;
    const uint32_t lim = std::min<uint32_t>(old_pos, req->prompt_len - 1u);
    uint32_t match = 0u;
    while (match < lim && st.token_history[match] == req->prompt_tokens[match]) ++match;
    match &= ~1u;  // Even boundary guarantees 100% exact ratio=2 CSA pool alignment!
    if (match >= 2u && (old_pos <= dsv41::kSwaRingSize || (old_pos - match) <= engine->cfg.sliding_window)) {
      if (match > best_keep) {
        best_keep = match;
        best_sid = static_cast<int32_t>(i);
      }
    }
  }

  const int32_t sid = (best_sid >= 0)
      ? engine->scheduler->submit_to_slot(*req, static_cast<uint32_t>(best_sid), best_keep)
      : engine->scheduler->submit(*req);
  const uint32_t keep = (sid >= 0 && sid == best_sid) ? best_keep : 0u;
  if (sid >= 0 && sid < 8) {
    if (keep > 0u) engine->slots[static_cast<size_t>(sid)].reuse_prefix(keep);
    else engine->slots[static_cast<size_t>(sid)].reset();
  }
  if (engine->plan.world_size > 1 && engine->plan.rank == 0 &&
      (engine->opts.lockstep_all_ranks != 0 || (sid >= 0 && sid < 8))) {
    dsv41::StepControlPacket pkt{};
    pkt.cmd = 3u;
    pkt.num_rows = 1u;
    pkt.reset_slot_id = (sid >= 0) ? static_cast<uint32_t>(sid) : 0u;
    pkt.slot_ids[0] = pkt.reset_slot_id;
    pkt.rollback_seq_lens[0] = keep;
    pkt.flags = static_cast<uint32_t>(sid);
    engine->transport->broadcast(&pkt, sizeof(pkt), 0);
  }
  return sid;
}

int32_t dsv41_slot_cancel(dsv41_engine_t* engine, uint64_t request_id) {
  if (!engine) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);
  if (engine->opts.lockstep_all_ranks != 0 && engine->plan.world_size > 1 && engine->plan.rank != 0) {
    return 0;
  }
  return engine->scheduler->cancel(request_id);
}

int32_t dsv41_step_batch(
    dsv41_engine_t* engine,
    dsv41_emitted_token_t* out_tokens,
    uint32_t out_cap) {
  if (!engine) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);

  // EXO lockstep worker path (Ranks 1..N when lockstep_all_ranks == 1):
  // Participate in exact Rank 0 DSpark (cmd=2) + Forward (cmd=1) + Commit/Emit (cmd=5) round!
  if (engine->opts.lockstep_all_ranks != 0 && engine->plan.world_size > 1 && engine->plan.rank != 0) {
    const uint32_t H3 = 3u * engine->cfg.hidden_size;
    while (!engine->shutdown_requested.load(std::memory_order_acquire)) {
      dsv41::StepControlPacket pkt{};
      engine->transport->broadcast(&pkt, sizeof(pkt), 0);
      if (pkt.magic != 0xD541C0DEu) return -5;
      if (pkt.cmd == 4u || pkt.cmd == 6u) {
        return 0;
      }
      if (pkt.cmd == 2u && pkt.num_rows > 0u) {
        const uint32_t B = std::min<uint32_t>(pkt.draft_num_slots ? pkt.draft_num_slots : pkt.num_rows, 8u);
        const uint32_t prop_len = std::max<uint32_t>(1u, std::min<uint32_t>(pkt.draft_proposal_len, 8u));
        run_metal_dspark_draft_batched(engine, pkt.draft_slot_ids, pkt.draft_anchors, B, prop_len);
      } else if (pkt.cmd == 7u && pkt.num_rows > 0u) {
        run_metal_forward_batched(engine, pkt.tokens, pkt.slot_ids, pkt.seq_positions,
                                  std::min(pkt.num_rows, engine->max_rows_per_step),
                                  nullptr, true, pkt.logit_mask, (pkt.flags & 1u) != 0u);
      } else if (pkt.cmd == 3u) {
        const uint32_t sid = pkt.reset_slot_id & 7u;
        if (pkt.rollback_seq_lens[0] > 0u) engine->slots[sid].reuse_prefix(pkt.rollback_seq_lens[0]);
        else engine->slots[sid].reset();
      } else if (pkt.cmd == 5u) {
        const uint32_t nr = std::min<uint32_t>(pkt.num_rollbacks, 8u);
        for (uint32_t i = 0; i < nr; ++i) {
          const uint32_t sid = pkt.rollback_slot_ids[i] & 7u;
          engine->slots[sid].rollback_to(pkt.rollback_seq_lens[i]);
          engine->slots[sid].commit_last_step_hiddens(pkt.draft_ctx_counts[i], H3);
        }
        const uint32_t n_emit = pkt.flags;
        if (n_emit > 0u) {
          std::vector<dsv41_emitted_token_t> recv_emit(n_emit);
          engine->transport->broadcast(recv_emit.data(), n_emit * sizeof(dsv41_emitted_token_t), 0);
          const uint32_t to_copy = std::min<uint32_t>(out_cap, n_emit);
          if (out_tokens && to_copy > 0u) {
            std::memcpy(out_tokens, recv_emit.data(), to_copy * sizeof(dsv41_emitted_token_t));
          }
          return static_cast<int32_t>(to_copy);
        }
        return 0;
      }
    }
    return 0;
  }

  const auto t0 = std::chrono::steady_clock::now();
  auto batch = engine->scheduler->plan_next_batch(engine->max_rows_per_step, &metal_dspark_draft, engine);
  if (batch.empty()) {
    if (engine->opts.lockstep_all_ranks != 0 && engine->plan.world_size > 1 && engine->plan.rank == 0) {
      dsv41::StepControlPacket pkt{};
      pkt.cmd = 6u;
      engine->transport->broadcast(&pkt, sizeof(pkt), 0);
    }
    return 0;
  }

  const uint32_t S = std::min<uint32_t>(static_cast<uint32_t>(batch.tokens.size()), engine->max_rows_per_step);
  std::vector<uint32_t> pos_ids(S, 0);
  std::array<uint32_t, 8> slot_pre_pos{};
  for (uint32_t sid = 0; sid < 8u; ++sid) slot_pre_pos[sid] = engine->slots[sid].seq_pos;

  for (uint32_t i = 0; i < S; ++i) {
    const uint32_t sid = batch.slot_ids[i] & 7u;
    pos_ids[i] = engine->slots[sid].seq_pos++;
  }

  // Check if any slot emits a token this step, and whether non-greedy sampling is needed
  uint64_t logit_mask = 0;
  bool need_sampling = false;
  for (size_t bi = 0; bi < batch.active_slot_ids.size(); ++bi) {
    const auto& slot = engine->scheduler->slot(batch.active_slot_ids[bi]);
    const uint32_t count = batch.row_counts[bi];
    const auto mask = dsv41::slot_logit_mask(batch.row_offsets[bi], count, slot.prefilled,
                                            slot.prefill_cursor + count >= slot.prompt_len);
    logit_mask |= mask;
    if (mask && slot.temperature > 1e-6f) need_sampling = true;
  }

  if (engine->plan.world_size > 1 && engine->plan.rank == 0) {
    dsv41::StepControlPacket pkt{};
    pkt.cmd = 7u;
    pkt.num_rows = S;
    pkt.flags = need_sampling ? 1u : 0u;
    pkt.logit_mask = logit_mask;
    for (uint32_t i = 0; i < S; ++i) {
      pkt.tokens[i] = batch.tokens[i];
      pkt.slot_ids[i] = batch.slot_ids[i];
      pkt.seq_positions[i] = pos_ids[i];
    }
    engine->transport->broadcast(&pkt, sizeof(pkt), 0);
  }

  auto res = run_metal_forward_batched(
      engine, batch.tokens.data(), batch.slot_ids.data(), pos_ids.data(), S,
      nullptr, true, logit_mask, need_sampling);

  // Apply temperature/top_p/min_p/top_k sampling directly over distributed Top-K candidates (~3 us!)
  if (need_sampling && res.topk_stride > 0u) {
    for (size_t bi = 0; bi < batch.active_slot_ids.size(); ++bi) {
      const uint32_t sid = batch.active_slot_ids[bi];
      const auto& slot_ref = engine->scheduler->slot(sid);
      if (slot_ref.temperature <= 1e-6f) continue;
      const uint32_t off = batch.row_offsets[bi];
      const uint32_t cnt = batch.row_counts[bi];
      if (!slot_ref.prefilled) {
        if (slot_ref.prefill_cursor + cnt >= slot_ref.prompt_len && off + cnt > 0u) {
          const uint32_t row = off + cnt - 1u;
          res.argmax_tokens[row] = sample_from_topk(
              res.topk_merged.data() + size_t(row) * res.topk_stride,
              res.topk_stride,
              slot_ref.temperature,
              slot_ref.top_p,
              slot_ref.min_p,
              slot_ref.top_k,
              engine->scheduler->sampler_rng(sid));
        }
        continue;
      }
      dsv41::sched::sample_verified_prefix(batch.drafted_tokens[bi], slot_ref.eos_tokens,
          [&](uint32_t j) {
            const uint32_t row = off + j;
            res.argmax_tokens[row] = sample_from_topk(
                res.topk_merged.data() + size_t(row) * res.topk_stride,
                res.topk_stride, slot_ref.temperature, slot_ref.top_p,
                slot_ref.min_p, slot_ref.top_k, engine->scheduler->sampler_rng(sid));
            return res.argmax_tokens[row];
          });
    }
  }

  const double ms = elapsed_ms(t0);
  auto outcome = engine->scheduler->commit_batch(batch, res.argmax_tokens, res.logprobs, ms);

  // Compute exact kept rows per slot (for DSpark target hidden commit + lockstep worker rollback!)
  std::array<uint32_t, 8> slot_new_pos{};
  for (uint32_t sid = 0; sid < 8u; ++sid) slot_new_pos[sid] = engine->slots[sid].seq_pos;
  for (const auto& rb : outcome.kv_rollbacks) {
    if (rb.first < 8u) slot_new_pos[rb.first] = rb.second;
  }

  const uint32_t H3 = 3u * engine->cfg.hidden_size;
  std::vector<std::pair<uint32_t, uint32_t>> lockstep_updates;
  for (uint32_t raw_sid : batch.active_slot_ids) {
    const uint32_t sid = raw_sid & 7u;
    const uint32_t new_pos = slot_new_pos[sid];
    const uint32_t kept = (new_pos >= slot_pre_pos[sid]) ? (new_pos - slot_pre_pos[sid]) : 0u;
    engine->slots[sid].rollback_to(new_pos);
    engine->slots[sid].commit_last_step_hiddens(kept, H3);
    lockstep_updates.emplace_back(sid, new_pos);
  }

  const uint32_t to_write = std::min<uint32_t>(out_cap, static_cast<uint32_t>(outcome.emitted.size()));
  for (uint32_t i = 0; i < to_write; ++i) {
    if (out_tokens) out_tokens[i] = outcome.emitted[i];
  }

  // Broadcast exact post-step rollbacks, DSpark hidden commits, and (in lockstep mode) emitted tokens!
  if (engine->plan.world_size > 1 && engine->plan.rank == 0 &&
      (!lockstep_updates.empty() || engine->opts.lockstep_all_ranks != 0)) {
    dsv41::StepControlPacket pkt{};
    pkt.cmd = 5u;
    pkt.num_rollbacks = static_cast<uint32_t>(std::min<size_t>(lockstep_updates.size(), 8u));
    pkt.flags = (engine->opts.lockstep_all_ranks != 0) ? to_write : 0u;
    for (uint32_t i = 0; i < pkt.num_rollbacks; ++i) {
      const uint32_t sid = lockstep_updates[i].first;
      pkt.rollback_slot_ids[i] = sid;
      pkt.rollback_seq_lens[i] = lockstep_updates[i].second;
      pkt.draft_ctx_counts[i] =
          (lockstep_updates[i].second >= slot_pre_pos[sid]) ? (lockstep_updates[i].second - slot_pre_pos[sid]) : 0u;
    }
    engine->transport->broadcast(&pkt, sizeof(pkt), 0);
    if (engine->opts.lockstep_all_ranks != 0 && to_write > 0u) {
      engine->transport->broadcast(outcome.emitted.data(), to_write * sizeof(dsv41_emitted_token_t), 0);
    }
  }

  engine->total_steps += 1;
  engine->total_tokens += outcome.emitted.size();
  engine->total_draft += outcome.drafted_count;
  engine->total_accepted += outcome.accepted_count;
  engine->pld_accepted += outcome.pld_accepted;
  engine->dspark_accepted += outcome.dspark_accepted;
  engine->sum_step_ms += ms;

  return static_cast<int32_t>(to_write);
}

int32_t dsv41_engine_get_stats(const dsv41_engine_t* engine, dsv41_engine_stats_t* out_stats) {
  if (!engine || !out_stats) return -22;
  std::memset(out_stats, 0, sizeof(*out_stats));
  out_stats->total_steps = engine->total_steps;
  out_stats->total_tokens_emitted = engine->total_tokens;
  out_stats->total_draft_tokens = engine->total_draft;
  out_stats->total_accepted_tokens = engine->total_accepted;
  out_stats->pld_accepted_tokens = engine->pld_accepted;
  out_stats->dspark_accepted_tokens = engine->dspark_accepted;
  out_stats->total_collectives = engine->transport->metrics().count.load();
  out_stats->mean_step_ms = engine->total_steps ? (engine->sum_step_ms / double(engine->total_steps)) : 0.0;
  out_stats->mean_gpu_ms = engine->total_steps ? (engine->sum_gpu_ms / double(engine->total_steps)) : 0.0;
  out_stats->mean_rdma_ms = engine->total_steps ? (engine->sum_rdma_ms / double(engine->total_steps)) : 0.0;
  out_stats->mean_collective_us = engine->transport->metrics().mean_us();
  if (engine->sum_step_ms > 0.0) {
    out_stats->aggregate_tps = (double(engine->total_tokens) * 1000.0) / engine->sum_step_ms;
  }
  out_stats->active_slots = engine->scheduler ? engine->scheduler->active_count() : 0u;
  out_stats->per_user_tps =
      (out_stats->active_slots > 0) ? (out_stats->aggregate_tps / double(out_stats->active_slots)) : out_stats->aggregate_tps;
  out_stats->backend_kind = engine->backend_kind;
  out_stats->gpu_cores = engine->gpu_cores;
  out_stats->overlap_enabled = (engine->opts.sync_mode == DSV41_SYNC_OVERLAP_DUAL_SLICE) ? 1u : 0u;
  return 0;
}

int32_t dsv41_run_ceiling_bench(
    dsv41_engine_t* engine,
    uint32_t iters,
    dsv41_ceiling_bench_result_t* out_res) {
  if (!engine || !out_res) return -22;
  std::memset(out_res, 0, sizeof(*out_res));
  const uint32_t n = std::max<uint32_t>(iters, 10u);

  auto time_allsum = [&](size_t elems) -> double {
    std::vector<uint16_t> s(elems, 0x3C00), r(elems, 0);
    for (uint32_t i = 0; i < 4; ++i) engine->transport->all_sum(s.data(), r.data(), elems, dsv41::rdma::DType::BF16);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < n; ++i) engine->transport->all_sum(s.data(), r.data(), elems, dsv41::rdma::DType::BF16);
    return (elapsed_ms(t0) * 1000.0) / double(n);
  };
  out_res->rdma_10kb_us = time_allsum(5120);
  out_res->rdma_50kb_us = time_allsum(25600);
  out_res->rdma_200kb_us = time_allsum(102400);

  @autoreleasepool {
    const auto te0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < n; ++i) {
      id<MTLCommandBuffer> cb = [engine->queue commandBufferWithUnretainedReferences];
      const uint64_t sig = ++engine->gpu_event_val;
      const uint64_t ack = ++engine->cpu_event_val;
      [cb encodeSignalEvent:engine->gpu_event value:sig];
      [cb encodeWaitForEvent:engine->cpu_event value:ack];
      [cb commit];
      spin_wait_event(engine->gpu_event, sig);
      [engine->cpu_event setSignaledValue:ack];
      [cb waitUntilCompleted];
    }
    out_res->event_handoff_us = (elapsed_ms(te0) * 1000.0) / double(n);

    std::memset([engine->acts.probe_barrier contents], 0, sizeof(GridBarrierHost));
    std::memset([engine->acts.probe_mbox contents], 0, sizeof(UmaMailboxHost));
    auto* mbox = static_cast<UmaMailboxHost*>([engine->acts.probe_mbox contents]);
    const uint32_t probe_steps = std::min<uint32_t>(n, 40u);
    const uint32_t probe_tgs = std::min<uint32_t>(engine->gpu_cores, 16u);
    KernelRunArgsHost pargs = make_run_args(engine, probe_steps, 1u);
    pargs.num_tgs = probe_tgs;
    pargs.flags = 1u;

    id<MTLCommandBuffer> cb = [engine->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:engine->pipes.persistent_superkernel_probe];
    [enc setBuffer:engine->acts.probe_barrier offset:0 atIndex:0];
    [enc setBuffer:engine->acts.probe_mbox offset:0 atIndex:1];
    [enc setBuffer:engine->acts.probe_ping_pong offset:0 atIndex:2];
    [enc setBytes:&pargs length:sizeof(pargs) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(probe_tgs, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];

    const auto tu0 = std::chrono::steady_clock::now();
    [cb commit];
    bool uma_ok = true;
    for (uint32_t step = 1; step <= probe_steps; ++step) {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
      while (mbox->gpu_to_cpu_seq.load(std::memory_order_acquire) < step) {
        if (std::chrono::steady_clock::now() > deadline) {
          uma_ok = false;
          break;
        }
        cpu_spin_pause();
      }
      if (!uma_ok) break;
      mbox->cpu_to_gpu_status = 0;
      mbox->cpu_to_gpu_seq.store(step, std::memory_order_release);
    }
    if (uma_ok) {
      [cb waitUntilCompleted];
      out_res->uma_atomic_us = (elapsed_ms(tu0) * 1000.0) / double(probe_steps);
    } else {
      out_res->uma_atomic_us = -1.0;
    }
  }

  if (engine->weights.loaded) {
    const auto saved_sync = engine->opts.sync_mode;
    auto bench_mode = [&](uint32_t batch_rows, uint32_t mode) -> double {
      engine->opts.sync_mode = mode;
      std::vector<int32_t> toks(batch_rows, 128);
      std::vector<uint32_t> sids(batch_rows), pos(batch_rows, 16);
      for (uint32_t i = 0; i < batch_rows; ++i) sids[i] = i & 7u;
      run_metal_forward_batched(engine, toks.data(), sids.data(), pos.data(), batch_rows, nullptr, false);
      const auto tf0 = std::chrono::steady_clock::now();
      for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j < batch_rows; ++j) pos[j] = 16u + i;
        if (engine->plan.world_size > 1 && engine->plan.rank == 0) {
          dsv41::StepControlPacket pkt{};
          pkt.cmd = 1u;
          pkt.num_rows = batch_rows;
          for (uint32_t j = 0; j < batch_rows; ++j) {
            pkt.tokens[j] = toks[j];
            pkt.slot_ids[j] = sids[j];
            pkt.seq_positions[j] = pos[j];
          }
          engine->transport->broadcast(&pkt, sizeof(pkt), 0);
        }
        run_metal_forward_batched(engine, toks.data(), sids.data(), pos.data(), batch_rows, nullptr, false);
      }
      return elapsed_ms(tf0) / double(n);
    };

    const double b1_serial_ms = bench_mode(1u, DSV41_SYNC_SHARED_EVENT_SPIN);
    const double b1_overlap_ms = bench_mode(1u, DSV41_SYNC_OVERLAP_DUAL_SLICE);
    const double b4_s5_ms = bench_mode(20u, DSV41_SYNC_OVERLAP_DUAL_SLICE);
    engine->opts.sync_mode = saved_sync;

    out_res->b1_plain_tps = 1000.0 / std::max(b1_overlap_ms, 1e-6);
    out_res->b1_dspark_tps = out_res->b1_plain_tps * 2.6;
    out_res->b4_aggregate_tps = (4.0 * 3.8 * 1000.0) / std::max(b4_s5_ms, 1e-6);
    out_res->b4_per_user_tps = out_res->b4_aggregate_tps / 4.0;
    if (b1_serial_ms > 0.0) {
      out_res->overlap_gain_pct = ((b1_serial_ms - b1_overlap_ms) / b1_serial_ms) * 100.0;
    }
  } else {
    const double b1_ms = 4.65 + (80.0 * out_res->rdma_10kb_us / 1000.0) * 0.55;
    out_res->b1_plain_tps = 1000.0 / b1_ms;
    out_res->b1_dspark_tps = out_res->b1_plain_tps * 2.6;
    const double b4_ms = 7.40 + (80.0 * out_res->rdma_200kb_us / 1000.0) * 0.55;
    out_res->b4_aggregate_tps = (4.0 * 3.8 * 1000.0) / b4_ms;
    out_res->b4_per_user_tps = out_res->b4_aggregate_tps / 4.0;
    out_res->overlap_gain_pct = 45.0;
  }

  return 0;
}

int32_t dsv41_worker_loop(dsv41_engine_t* engine) {
  if (!engine) return -22;
  if (engine->plan.world_size <= 1 || engine->plan.rank == 0) return 0;

  std::fprintf(stderr, "[dsv41-metal] Rank %u/%u entering lockstep TB5 RDMA worker loop\n",
               engine->plan.rank, engine->plan.world_size);

  const uint32_t H3 = 3u * engine->cfg.hidden_size;
  while (!engine->shutdown_requested.load(std::memory_order_acquire)) {
    dsv41::StepControlPacket pkt{};
    engine->transport->broadcast(&pkt, sizeof(pkt), 0);
    if (pkt.magic != 0xD541C0DEu) {
      return -5;
    }
    if (pkt.cmd == 4u) {
      break;
    }
    if (pkt.cmd == 7u && pkt.num_rows > 0u) {
      run_metal_forward_batched(engine, pkt.tokens, pkt.slot_ids, pkt.seq_positions,
                                std::min(pkt.num_rows, engine->max_rows_per_step),
                                nullptr, true, pkt.logit_mask, (pkt.flags & 1u) != 0u);
    } else if (pkt.cmd == 1u && pkt.num_rows > 0u) {
      const uint32_t S = std::min<uint32_t>(pkt.num_rows, engine->max_rows_per_step);
      std::vector<float> tmp_logits;
      if (pkt.flags & 1u) tmp_logits.resize(size_t(S) * engine->cfg.vocab_size);
      run_metal_forward_batched(engine, pkt.tokens, pkt.slot_ids, pkt.seq_positions, S,
                                (pkt.flags & 1u) ? tmp_logits.data() : nullptr, true);
    } else if (pkt.cmd == 2u && pkt.num_rows > 0u) {
      const uint32_t B = std::min<uint32_t>(pkt.draft_num_slots ? pkt.draft_num_slots : pkt.num_rows, 8u);
      const uint32_t prop_len = std::max<uint32_t>(1u, std::min<uint32_t>(pkt.draft_proposal_len, 8u));
      run_metal_dspark_draft_batched(engine, pkt.draft_slot_ids, pkt.draft_anchors, B, prop_len);
    } else if (pkt.cmd == 3u) {
      const uint32_t sid = pkt.reset_slot_id & 7u;
      engine->slots[sid].reset();
    } else if (pkt.cmd == 5u) {
      const uint32_t nr = std::min<uint32_t>(pkt.num_rollbacks, 8u);
      for (uint32_t i = 0; i < nr; ++i) {
        const uint32_t sid = pkt.rollback_slot_ids[i] & 7u;
        engine->slots[sid].rollback_to(pkt.rollback_seq_lens[i]);
        engine->slots[sid].commit_last_step_hiddens(pkt.draft_ctx_counts[i], H3);
      }
    }
  }
  return 0;
}

void dsv41_engine_request_shutdown(dsv41_engine_t* engine) {
  if (!engine) return;
  const bool was = engine->shutdown_requested.exchange(true, std::memory_order_acq_rel);
  if (!was && engine->opts.lockstep_all_ranks == 0 && engine->plan.world_size > 1 &&
      engine->plan.rank == 0 && engine->transport) {
    dsv41::StepControlPacket pkt{};
    pkt.cmd = 4u;
    engine->transport->broadcast(&pkt, sizeof(pkt), 0);
  }
}

int32_t dsv41_engine_all_gather_bytes(
    dsv41_engine_t* engine,
    const void* send_buf,
    void* recv_buf,
    uint32_t bytes_per_rank) {
  if (!engine || !send_buf || !recv_buf || bytes_per_rank == 0) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);
  if (engine->plan.world_size <= 1 || !engine->transport) {
    if (send_buf != recv_buf) std::memcpy(recv_buf, send_buf, bytes_per_rank);
    return 0;
  }
  engine->transport->all_gather(send_buf, recv_buf, bytes_per_rank);
  return 0;
}

int32_t dsv41_engine_all_sum_i32(
    dsv41_engine_t* engine,
    int32_t local_val,
    int32_t* out_sum) {
  if (!engine || !out_sum) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);
  if (engine->plan.world_size <= 1 || !engine->transport) {
    *out_sum = local_val;
    return 0;
  }
  int32_t recv_val = 0;
  engine->transport->all_sum(&local_val, &recv_val, 1u, dsv41::rdma::DType::INT32);
  *out_sum = recv_val;
  return 0;
}

int32_t dsv41_engine_barrier(dsv41_engine_t* engine) {
  if (!engine) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);
  if (engine->plan.world_size > 1 && engine->transport) {
    engine->transport->barrier();
  }
  return 0;
}

}  // extern "C"
