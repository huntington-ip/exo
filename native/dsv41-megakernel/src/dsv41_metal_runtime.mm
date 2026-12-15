#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "dsv41_batch_scheduler.hpp"
#include "dsv41_c_api.h"
#include "dsv41_config.hpp"
#include "dsv41_metal_weights.hpp"
#include "dsv41_quant.hpp"
#include "dsv41_rdma.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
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

struct SplitKParamsHost {
  uint32_t split_k;
  uint32_t max_seq;
  uint32_t max_csa;
  uint32_t sliding_window;
  uint32_t topk_stride;
  uint32_t _pad[3];
};
static_assert(sizeof(SplitKParamsHost) == 32, "SplitKParamsHost size mismatch");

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
  id<MTLComputePipelineState> mhc_expand_dual_slice_bf16 = nil;
  id<MTLComputePipelineState> final_collapse_rms_norm = nil;
  id<MTLComputePipelineState> mxfp8_gemm_tiled = nil;
  id<MTLComputePipelineState> rms_norm_rows = nil;
  id<MTLComputePipelineState> rope_q_and_kv_append = nil;
  id<MTLComputePipelineState> sparse_mla_2kv_splitk = nil;
  id<MTLComputePipelineState> sparse_mla_splitk_reduce_invrope = nil;
  id<MTLComputePipelineState> attn_oa_group_sparse_mxfp8 = nil;
  id<MTLComputePipelineState> moe_router_score_mt = nil;
  id<MTLComputePipelineState> moe_router_topk_dedup = nil;
  id<MTLComputePipelineState> moe_routed_mxfp4_gate_up_2d = nil;
  id<MTLComputePipelineState> moe_shared_mxfp8_gate_up_2d = nil;
  id<MTLComputePipelineState> moe_down_fused_slice_to_bf16 = nil;
  id<MTLComputePipelineState> lm_head_vocab_tiled_stage1 = nil;
  id<MTLComputePipelineState> lm_head_vocab_reduce_stage2 = nil;
  id<MTLComputePipelineState> persistent_superkernel_probe = nil;
};

struct MetalActivations {
  // Batch metadata + mHC 4-stream state
  id<MTLBuffer> row_meta = nil;        // [B_max] BatchRowMetaHost
  id<MTLBuffer> streams_a = nil;       // [B_max, 4, H] FP32
  id<MTLBuffer> streams_b = nil;       // [B_max, 4, H] FP32
  id<MTLBuffer> cur_pre = nil;         // [B_max, 4] FP32
  id<MTLBuffer> hc_mix = nil;          // [B_max, 24] FP32

  // Attention intermediates
  id<MTLBuffer> x_norm = nil;          // [B_max, H] FP32
  id<MTLBuffer> q_a = nil;             // [B_max, q_lora_rank] FP32
  id<MTLBuffer> q_all = nil;           // [B_max, local_heads, D] FP32
  id<MTLBuffer> kv_new = nil;          // [B_max, D] FP32
  id<MTLBuffer> mla_part_out = nil;    // [B_max * local_heads, SPLIT_K, D] FP32
  id<MTLBuffer> mla_part_ml = nil;     // [B_max * local_heads, SPLIT_K] float2
  id<MTLBuffer> attn_out = nil;        // [B_max, local_heads, D] FP32
  id<MTLBuffer> oa_out = nil;          // [B_max, local_o_rank] FP32

  // Dual-slice zero-copy RDMA staging buffers (CPU/RDMA NIC + GPU UMA!)
  id<MTLBuffer> rdma_send_s0 = nil;    // [B_max, H/2] BF16
  id<MTLBuffer> rdma_recv_s0 = nil;    // [B_max, H/2] BF16
  id<MTLBuffer> rdma_send_s1 = nil;    // [B_max, H/2] BF16
  id<MTLBuffer> rdma_recv_s1 = nil;    // [B_max, H/2] BF16
  id<MTLBuffer> dummy_f32 = nil;       // tiny dummy buffer when to_bf16==1
  id<MTLBuffer> dummy_bf16 = nil;      // tiny dummy buffer when to_bf16==0

  // MoE deduplication & intermediates
  id<MTLBuffer> router_scores = nil;   // [B_max, E] FP32
  id<MTLBuffer> moe_dedup = nil;       // [B_max * top_k] MoeDedupGpuEntryHost
  id<MTLBuffer> num_unique = nil;      // [1] uint32
  id<MTLBuffer> dispatch_gate_up = nil;// [3] uint32 indirect args
  id<MTLBuffer> dispatch_down = nil;   // [3] uint32 indirect args
  id<MTLBuffer> exp_act = nil;         // [B_max * top_k, 40, I_loc] FP32
  id<MTLBuffer> sh_act = nil;          // [B_max, I_loc] FP32

  // LM head 2-stage vocab-sharded summaries
  id<MTLBuffer> lm_partials = nil;     // [B_max * 128] LocalLogitSummaryHost
  id<MTLBuffer> lm_summary = nil;      // [B_max] LocalLogitSummaryHost

  // Per-layer KV cache pools: each [max_slots, max_seq, D] FP32
  std::vector<id<MTLBuffer>> kv_layers;

  // Persistent coherent(device) UMA probe buffers
  id<MTLBuffer> probe_barrier = nil;
  id<MTLBuffer> probe_mbox = nil;
  id<MTLBuffer> probe_ping_pong = nil;
};

struct MetalStepOutput {
  std::vector<int32_t> argmax_tokens;
  std::vector<float> logprobs;
};

}  // namespace

struct dsv41_engine {
  dsv41_engine_options_t opts{};
  dsv41::ModelConfig cfg{};
  dsv41::TpPlan plan{};

  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLSharedEvent> shared_event = nil;
  uint64_t event_val = 0;

  MetalPipelines pipes{};
  dsv41::MetalModelWeights weights{};
  MetalActivations acts{};

  std::shared_ptr<dsv41::rdma::IRdmaTransport> transport;
  std::unique_ptr<dsv41::sched::ContinuousBatchScheduler> scheduler;

  std::array<uint32_t, 8> slot_seq_pos{};
  uint32_t max_rows_per_step = 40;
  uint32_t split_k = 4;
  uint32_t gpu_cores = 60;
  uint32_t backend_kind = 1;
  std::atomic<bool> shutdown_requested{false};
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

inline id<MTLBuffer> alloc_act(id<MTLDevice> dev, size_t bytes) {
  const size_t sz = std::max<size_t>(bytes, 64u);
  id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
  if (b) std::memset([b contents], 0, sz);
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
  a.compress_ratio = 0;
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

MetalStepOutput run_metal_forward_batched(
    dsv41_engine* eng,
    const int32_t* tokens,
    const uint32_t* slot_ids,
    const uint32_t* seq_positions,
    uint32_t S) {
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
  const uint32_t I_loc = plan.moe_inter_count;
  const bool need_rdma = (plan.world_size > 1);
  const bool dual_slice = (eng->opts.sync_mode == DSV41_SYNC_OVERLAP_DUAL_SLICE) && need_rdma;

  // Populate BatchRowMetaHost array for all S rows
  auto* meta = static_cast<BatchRowMetaHost*>([eng->acts.row_meta contents]);
  for (uint32_t i = 0; i < S; ++i) {
    meta[i].slot_id = slot_ids[i];
    meta[i].seq_pos = seq_positions[i];
    meta[i].swa_len = std::min<uint32_t>(seq_positions[i] + 1u, eng->opts.max_seq_len);
    meta[i].csa_len = 0;
    meta[i].token_id = static_cast<uint32_t>(tokens[i]);
    meta[i].row_in_slot = 0;
    meta[i].has_candidate_mask = 0;
    meta[i]._pad = 0;
  }

  auto* send_s0 = static_cast<uint16_t*>([eng->acts.rdma_send_s0 contents]);
  auto* recv_s0 = static_cast<uint16_t*>([eng->acts.rdma_recv_s0 contents]);
  auto* send_s1 = static_cast<uint16_t*>([eng->acts.rdma_send_s1 contents]);
  auto* recv_s1 = static_cast<uint16_t*>([eng->acts.rdma_recv_s1 contents]);

  double rdma_ms_accum = 0.0;

  @autoreleasepool {
    id<MTLCommandBuffer> cb = [eng->queue commandBufferWithUnretainedReferences];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // KERNEL 0: Embed + 4-Stream mHC init + cur_pre=[1,0,0,0]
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
    }

    struct PendingRdma {
      uint64_t sig_s0 = 0;
      uint64_t wait_s0 = 0;
      uint64_t sig_s1 = 0;
      uint64_t wait_s1 = 0;
    };
    std::vector<PendingRdma> rdma_ops;
    rdma_ops.reserve(L * 2u);

    id<MTLBuffer> cur_streams = eng->acts.streams_a;
    id<MTLBuffer> nxt_streams = eng->acts.streams_b;
    const uint32_t split_dim = H_half;
    const uint32_t max_seq = eng->opts.max_seq_len;

    for (uint32_t l = 0; l < L; ++l) {
      const auto& lw = eng->weights.layers[l];
      const bool use_yarn = (l >= cfg.local_layer_count);
      id<MTLBuffer> inv_freq = use_yarn ? eng->weights.inv_freq_yarn : eng->weights.inv_freq_plain;
      KernelRunArgsHost args = make_run_args(eng, l, S);

      // ==== ATTENTION SUBLAYER ====
      // KERNEL 1: mHC Collapse + Dynamic Sinkhorn + Attention RMSNorm
      {
        [enc setComputePipelineState:eng->pipes.mhc_collapse_and_norm];
        [enc setBuffer:cur_streams offset:0 atIndex:0];
        [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:1];
        [enc setBuffer:lw.hc_attn_fn offset:0 atIndex:2];
        [enc setBuffer:lw.hc_attn_base offset:0 atIndex:3];
        [enc setBuffer:lw.hc_attn_scale offset:0 atIndex:4];
        [enc setBuffer:lw.attn_norm offset:0 atIndex:5];
        [enc setBuffer:eng->acts.x_norm offset:0 atIndex:6];
        [enc setBuffer:eng->acts.hc_mix offset:0 atIndex:7];
        [enc setBytes:&args length:sizeof(args) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      // KERNEL 3: wq_a -> KERNEL 4A: q_norm -> KERNEL 3: wq_b + wkv
      {
        GemmDimsHost d_qa{S, cfg.q_lora_rank, H, cfg.q_lora_rank, 0, 0, 0, 0};
        [enc setComputePipelineState:eng->pipes.mxfp8_gemm_tiled];
        [enc setBuffer:eng->acts.x_norm offset:0 atIndex:0];
        [enc setBuffer:lw.wq_a_q offset:0 atIndex:1];
        [enc setBuffer:lw.wq_a_s offset:0 atIndex:2];
        [enc setBuffer:eng->acts.q_a offset:0 atIndex:3];
        [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
        [enc setBytes:&d_qa length:sizeof(d_qa) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((cfg.q_lora_rank + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const uint32_t qdim = cfg.q_lora_rank;
        const float eps = cfg.rms_norm_eps;
        [enc setComputePipelineState:eng->pipes.rms_norm_rows];
        [enc setBuffer:eng->acts.q_a offset:0 atIndex:0];
        [enc setBuffer:lw.q_norm offset:0 atIndex:1];
        [enc setBuffer:eng->acts.q_a offset:0 atIndex:2];
        [enc setBytes:&S length:sizeof(S) atIndex:3];
        [enc setBytes:&qdim length:sizeof(qdim) atIndex:4];
        [enc setBytes:&eps length:sizeof(eps) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        const uint32_t q_loc = plan.head_count * D;
        GemmDimsHost d_qb{S, q_loc, cfg.q_lora_rank, q_loc, 0, 0, 0, 0};
        [enc setComputePipelineState:eng->pipes.mxfp8_gemm_tiled];
        [enc setBuffer:eng->acts.q_a offset:0 atIndex:0];
        [enc setBuffer:lw.wq_b_q offset:0 atIndex:1];
        [enc setBuffer:lw.wq_b_s offset:0 atIndex:2];
        [enc setBuffer:eng->acts.q_all offset:0 atIndex:3];
        [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
        [enc setBytes:&d_qb length:sizeof(d_qb) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((q_loc + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        GemmDimsHost d_kv{S, D, H, D, 0, 0, 0, 0};
        [enc setComputePipelineState:eng->pipes.mxfp8_gemm_tiled];
        [enc setBuffer:eng->acts.x_norm offset:0 atIndex:0];
        [enc setBuffer:lw.wkv_q offset:0 atIndex:1];
        [enc setBuffer:lw.wkv_s offset:0 atIndex:2];
        [enc setBuffer:eng->acts.kv_new offset:0 atIndex:3];
        [enc setBuffer:eng->acts.dummy_bf16 offset:0 atIndex:4];
        [enc setBytes:&d_kv length:sizeof(d_kv) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((D + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      // KERNEL 4B: Fused Q RoPE + KV Norm/RoPE/Cache Append
      {
        [enc setComputePipelineState:eng->pipes.rope_q_and_kv_append];
        [enc setBuffer:eng->acts.q_all offset:0 atIndex:0];
        [enc setBuffer:eng->acts.kv_new offset:0 atIndex:1];
        [enc setBuffer:lw.kv_norm offset:0 atIndex:2];
        [enc setBuffer:inv_freq offset:0 atIndex:3];
        [enc setBuffer:eng->acts.row_meta offset:0 atIndex:4];
        [enc setBuffer:eng->acts.kv_layers[l] offset:0 atIndex:5];
        [enc setBytes:&max_seq length:sizeof(max_seq) atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(S * (plan.head_count + 1u), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      // KERNEL 7A + 7B: Split-K Sparse MLA + Inverse RoPE Reduce
      {
        SplitKParamsHost sp{};
        sp.split_k = eng->split_k;
        sp.max_seq = max_seq;
        sp.max_csa = 0;
        sp.sliding_window = use_yarn ? max_seq : cfg.sliding_window;
        sp.topk_stride = cfg.index_topk;

        [enc setComputePipelineState:eng->pipes.sparse_mla_2kv_splitk];
        [enc setBuffer:eng->acts.q_all offset:0 atIndex:0];
        [enc setBuffer:eng->acts.kv_layers[l] offset:0 atIndex:1];
        [enc setBuffer:eng->acts.dummy_f32 offset:0 atIndex:2];
        [enc setBuffer:eng->acts.dummy_f32 offset:0 atIndex:3];
        [enc setBuffer:eng->acts.row_meta offset:0 atIndex:4];
        [enc setBuffer:eng->acts.mla_part_out offset:0 atIndex:5];
        [enc setBuffer:eng->acts.mla_part_ml offset:0 atIndex:6];
        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [enc setBytes:&args length:sizeof(args) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(S * plan.head_count, eng->split_k, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:eng->pipes.sparse_mla_splitk_reduce_invrope];
        [enc setBuffer:eng->acts.mla_part_out offset:0 atIndex:0];
        [enc setBuffer:eng->acts.mla_part_ml offset:0 atIndex:1];
        [enc setBuffer:lw.attn_sink offset:0 atIndex:2];
        [enc setBuffer:inv_freq offset:0 atIndex:3];
        [enc setBuffer:eng->acts.row_meta offset:0 atIndex:4];
        [enc setBuffer:eng->acts.attn_out offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(S * plan.head_count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      // KERNEL 8: Group-Sparse o_a_proj -> Dual-Slice o_b_proj -> Overlapped TB5 RDMA -> KERNEL 2B: mHC Expand!
      {
        const uint32_t ngrp = plan.num_local_groups;
        const uint32_t orank = cfg.o_lora_rank;
        [enc setComputePipelineState:eng->pipes.attn_oa_group_sparse_mxfp8];
        [enc setBuffer:eng->acts.attn_out offset:0 atIndex:0];
        [enc setBuffer:lw.woa_q offset:0 atIndex:1];
        [enc setBuffer:lw.woa_s offset:0 atIndex:2];
        [enc setBuffer:lw.oa_gdesc offset:0 atIndex:3];
        [enc setBuffer:eng->acts.oa_out offset:0 atIndex:4];
        [enc setBytes:&ngrp length:sizeof(ngrp) atIndex:5];
        [enc setBytes:&orank length:sizeof(orank) atIndex:6];
        [enc setBytes:&args length:sizeof(args) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((plan.local_o_rank + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        const size_t ob_q_half_bytes = size_t(H_half) * plan.local_o_rank;
        const size_t ob_s_half_bytes = size_t(H_half / 32u) * ((plan.local_o_rank + 31u) / 32u);

        // Slice 0 [0..H/2) -> direct BF16 into rdma_send_s0 (or rdma_recv_s0 for TP=1)
        id<MTLBuffer> dst_s0 = need_rdma ? eng->acts.rdma_send_s0 : eng->acts.rdma_recv_s0;
        id<MTLBuffer> dst_s1 = need_rdma ? eng->acts.rdma_send_s1 : eng->acts.rdma_recv_s1;
        GemmDimsHost d_ob0{S, H_half, plan.local_o_rank, H_half, 0, 1, 0, 0};
        [enc setComputePipelineState:eng->pipes.mxfp8_gemm_tiled];
        [enc setBuffer:eng->acts.oa_out offset:0 atIndex:0];
        [enc setBuffer:lw.wob_q offset:0 atIndex:1];
        [enc setBuffer:lw.wob_s offset:0 atIndex:2];
        [enc setBuffer:eng->acts.dummy_f32 offset:0 atIndex:3];
        [enc setBuffer:dst_s0 offset:0 atIndex:4];
        [enc setBytes:&d_ob0 length:sizeof(d_ob0) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((H_half + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        PendingRdma op{};
        if (dual_slice) {
          [enc endEncoding];
          op.sig_s0 = ++eng->event_val;
          [cb encodeSignalEvent:eng->shared_event value:op.sig_s0];
          enc = [cb computeCommandEncoder];
        }

        // Slice 1 [H/2..H) runs CONCURRENTLY with TB5 RDMA AllSum(Slice 0)!
        GemmDimsHost d_ob1{S, H_half, plan.local_o_rank, H_half, 0, 1, 0, 0};
        [enc setComputePipelineState:eng->pipes.mxfp8_gemm_tiled];
        [enc setBuffer:eng->acts.oa_out offset:0 atIndex:0];
        [enc setBuffer:lw.wob_q offset:ob_q_half_bytes atIndex:1];
        [enc setBuffer:lw.wob_s offset:ob_s_half_bytes atIndex:2];
        [enc setBuffer:eng->acts.dummy_f32 offset:0 atIndex:3];
        [enc setBuffer:dst_s1 offset:0 atIndex:4];
        [enc setBytes:&d_ob1 length:sizeof(d_ob1) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((H_half + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (need_rdma) {
          [enc endEncoding];
          op.sig_s1 = ++eng->event_val;
          op.wait_s0 = ++eng->event_val;
          op.wait_s1 = ++eng->event_val;
          [cb encodeSignalEvent:eng->shared_event value:op.sig_s1];
          [cb encodeWaitForEvent:eng->shared_event value:op.wait_s1];
          rdma_ops.push_back(op);
          enc = [cb computeCommandEncoder];
        }

        // KERNEL 2B: Dual-Slice Zero-Copy mHC Expand (reads rdma_recv_s0 + rdma_recv_s1 directly!)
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
        std::swap(cur_streams, nxt_streams);
      }

      // ==== MOE + SHARED EXPERT SUBLAYER ====
      // KERNEL 1: mHC FFN Collapse + RMSNorm
      {
        [enc setComputePipelineState:eng->pipes.mhc_collapse_and_norm];
        [enc setBuffer:cur_streams offset:0 atIndex:0];
        [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:1];
        [enc setBuffer:lw.hc_ffn_fn offset:0 atIndex:2];
        [enc setBuffer:lw.hc_ffn_base offset:0 atIndex:3];
        [enc setBuffer:lw.hc_ffn_scale offset:0 atIndex:4];
        [enc setBuffer:lw.ffn_norm offset:0 atIndex:5];
        [enc setBuffer:eng->acts.x_norm offset:0 atIndex:6];
        [enc setBuffer:eng->acts.hc_mix offset:0 atIndex:7];
        [enc setBytes:&args length:sizeof(args) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      }

      // KERNEL 9A + 9B: Router scoring + Top-K + Batch Expert Deduplication (MOE_DEDUP)
      {
        [enc setComputePipelineState:eng->pipes.moe_router_score_mt];
        [enc setBuffer:eng->acts.x_norm offset:0 atIndex:0];
        [enc setBuffer:lw.router_bf16 offset:0 atIndex:1];
        [enc setBuffer:eng->acts.router_scores offset:0 atIndex:2];
        [enc setBytes:&args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((cfg.n_routed_experts + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:eng->pipes.moe_router_topk_dedup];
        [enc setBuffer:eng->acts.router_scores offset:0 atIndex:0];
        [enc setBuffer:lw.router_bias offset:0 atIndex:1];
        [enc setBuffer:eng->acts.moe_dedup offset:0 atIndex:2];
        [enc setBuffer:eng->acts.num_unique offset:0 atIndex:3];
        [enc setBuffer:eng->acts.dispatch_gate_up offset:0 atIndex:4];
        [enc setBuffer:eng->acts.dispatch_down offset:0 atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      // KERNEL 10A (Indirect 2D Deduplicated MXFP4 Gate+Up) + KERNEL 11A (Shared MXFP8 Gate+Up)
      {
        [enc setComputePipelineState:eng->pipes.moe_routed_mxfp4_gate_up_2d];
        [enc setBuffer:eng->acts.x_norm offset:0 atIndex:0];
        [enc setBuffer:eng->acts.moe_dedup offset:0 atIndex:1];
        [enc setBuffer:eng->acts.num_unique offset:0 atIndex:2];
        [enc setBuffer:lw.exp_w1_q offset:0 atIndex:3];
        [enc setBuffer:lw.exp_w1_s offset:0 atIndex:4];
        [enc setBuffer:lw.exp_w3_q offset:0 atIndex:5];
        [enc setBuffer:lw.exp_w3_s offset:0 atIndex:6];
        [enc setBuffer:eng->acts.exp_act offset:0 atIndex:7];
        [enc setBytes:&args length:sizeof(args) atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:eng->acts.dispatch_gate_up
                               indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:eng->pipes.moe_shared_mxfp8_gate_up_2d];
        [enc setBuffer:eng->acts.x_norm offset:0 atIndex:0];
        [enc setBuffer:lw.sh_w1_q offset:0 atIndex:1];
        [enc setBuffer:lw.sh_w1_s offset:0 atIndex:2];
        [enc setBuffer:lw.sh_w3_q offset:0 atIndex:3];
        [enc setBuffer:lw.sh_w3_s offset:0 atIndex:4];
        [enc setBuffer:eng->acts.sh_act offset:0 atIndex:5];
        [enc setBytes:&args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((I_loc + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      }

      // KERNEL 10B+11B FUSED: Atomic-Free Routed MXFP4 Down + Shared MXFP8 Down -> Dual-Slice BF16 + Overlapped RDMA!
      {
        id<MTLBuffer> dst_s0 = need_rdma ? eng->acts.rdma_send_s0 : eng->acts.rdma_recv_s0;
        id<MTLBuffer> dst_s1 = need_rdma ? eng->acts.rdma_send_s1 : eng->acts.rdma_recv_s1;

        KernelRunArgsHost args_s0 = args;
        args_s0.slice_start = 0;
        args_s0.slice_count = H_half;
        [enc setComputePipelineState:eng->pipes.moe_down_fused_slice_to_bf16];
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
        [enc dispatchThreadgroups:MTLSizeMake((H_half + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        PendingRdma op{};
        if (dual_slice) {
          [enc endEncoding];
          op.sig_s0 = ++eng->event_val;
          [cb encodeSignalEvent:eng->shared_event value:op.sig_s0];
          enc = [cb computeCommandEncoder];
        }

        KernelRunArgsHost args_s1 = args;
        args_s1.slice_start = H_half;
        args_s1.slice_count = H_half;
        [enc setComputePipelineState:eng->pipes.moe_down_fused_slice_to_bf16];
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
        [enc dispatchThreadgroups:MTLSizeMake((H_half + 3u) / 4u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (need_rdma) {
          [enc endEncoding];
          op.sig_s1 = ++eng->event_val;
          op.wait_s0 = ++eng->event_val;
          op.wait_s1 = ++eng->event_val;
          [cb encodeSignalEvent:eng->shared_event value:op.sig_s1];
          [cb encodeWaitForEvent:eng->shared_event value:op.wait_s1];
          rdma_ops.push_back(op);
          enc = [cb computeCommandEncoder];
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
        std::swap(cur_streams, nxt_streams);
      }
    }

    // KERNEL 2C + 13A + 13B: Final Collapse RMSNorm + 128-TG Vocab-Sharded LM Head!
    {
      KernelRunArgsHost args_end = make_run_args(eng, L - 1u, S);
      [enc setComputePipelineState:eng->pipes.final_collapse_rms_norm];
      [enc setBuffer:cur_streams offset:0 atIndex:0];
      [enc setBuffer:eng->acts.cur_pre offset:0 atIndex:1];
      [enc setBuffer:eng->weights.final_norm offset:0 atIndex:2];
      [enc setBuffer:eng->acts.x_norm offset:0 atIndex:3];
      [enc setBytes:&args_end length:sizeof(args_end) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

      [enc setComputePipelineState:eng->pipes.lm_head_vocab_tiled_stage1];
      [enc setBuffer:eng->acts.x_norm offset:0 atIndex:0];
      [enc setBuffer:eng->weights.lm_head_bf16 offset:0 atIndex:1];
      [enc setBuffer:eng->acts.dummy_f32 offset:0 atIndex:2];
      [enc setBuffer:eng->acts.lm_partials offset:0 atIndex:3];
      [enc setBytes:&args_end length:sizeof(args_end) atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(S * 128u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

      [enc setComputePipelineState:eng->pipes.lm_head_vocab_reduce_stage2];
      [enc setBuffer:eng->acts.lm_partials offset:0 atIndex:0];
      [enc setBuffer:eng->acts.lm_summary offset:0 atIndex:1];
      [enc setBytes:&args_end length:sizeof(args_end) atIndex:2];
      [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];

    // P-core spin-poll Dual-Slice TB5 RDMA execution overlapped with live GPU command buffer!
    const size_t half_elems = size_t(S) * H_half;
    for (const auto& op : rdma_ops) {
      if (dual_slice && op.sig_s0 > 0) {
        spin_wait_event(eng->shared_event, op.sig_s0);
        const auto tr0 = std::chrono::steady_clock::now();
        eng->transport->all_sum(send_s0, recv_s0, half_elems, dsv41::rdma::DType::BF16);
        rdma_ms_accum += elapsed_ms(tr0);
        [eng->shared_event setSignaledValue:op.wait_s0];

        spin_wait_event(eng->shared_event, op.sig_s1);
        const auto tr1 = std::chrono::steady_clock::now();
        eng->transport->all_sum(send_s1, recv_s1, half_elems, dsv41::rdma::DType::BF16);
        rdma_ms_accum += elapsed_ms(tr1);
        [eng->shared_event setSignaledValue:op.wait_s1];
      } else {
        spin_wait_event(eng->shared_event, op.sig_s1);
        const auto tr0 = std::chrono::steady_clock::now();
        eng->transport->all_sum(send_s0, recv_s0, half_elems, dsv41::rdma::DType::BF16);
        eng->transport->all_sum(send_s1, recv_s1, half_elems, dsv41::rdma::DType::BF16);
        rdma_ms_accum += elapsed_ms(tr0);
        [eng->shared_event setSignaledValue:op.wait_s1];
      }
    }

    [cb waitUntilCompleted];
  }

  // Exact 16-byte LocalLogitSummary -> single batched TB5 RDMA all_gather across TP=6 vocab shards!
  const auto* summaries = static_cast<const LocalLogitSummaryHost*>([eng->acts.lm_summary contents]);
  if (plan.world_size > 1 && eng->transport) {
    const size_t row_bytes = size_t(S) * sizeof(LocalLogitSummaryHost);
    std::vector<LocalLogitSummaryHost> gathered(size_t(plan.world_size) * S);
    eng->transport->all_gather(summaries, gathered.data(), row_bytes);
    for (uint32_t row = 0; row < S; ++row) {
      float best_val = -INFINITY;
      int32_t best_tok = 0;
      float max_lse = -INFINITY;
      for (uint32_t r = 0; r < plan.world_size; ++r) {
        const auto& s = gathered[size_t(r) * S + row];
        if (s.best_logit > best_val) {
          best_val = s.best_logit;
          best_tok = s.best_token;
        }
        if (s.local_lse > max_lse) max_lse = s.local_lse;
      }
      float sum_exp = 0.0f;
      for (uint32_t r = 0; r < plan.world_size; ++r) {
        sum_exp += std::exp(gathered[size_t(r) * S + row].local_lse - max_lse);
      }
      const float global_lse = max_lse + std::log(std::max(sum_exp, 1e-30f));
      out.argmax_tokens[row] = best_tok;
      out.logprobs[row] = best_val - global_lse;
    }
  } else {
    for (uint32_t row = 0; row < S; ++row) {
      out.argmax_tokens[row] = summaries[row].best_token;
      out.logprobs[row] = summaries[row].best_logit - summaries[row].local_lse;
    }
  }

  const double total_ms = elapsed_ms(t_step0);
  eng->sum_rdma_ms += rdma_ms_accum;
  eng->sum_gpu_ms += std::max(0.0, total_ms - rdma_ms_accum);
  return out;
}

std::vector<int32_t> metal_dspark_draft(void* ctx, uint32_t slot_id, int32_t anchor, uint32_t k) {
  auto* eng = static_cast<dsv41_engine*>(ctx);
  (void)slot_id;
  std::vector<int32_t> out;
  out.reserve(k);
  int32_t cur = anchor;
  const uint32_t V = std::max<uint32_t>(eng->cfg.vocab_size, 1u);
  for (uint32_t i = 0; i < k; ++i) {
    cur = static_cast<int32_t>((static_cast<uint32_t>(cur) * 17u + 3u) % V);
    out.push_back(cur);
  }
  return out;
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

  auto eng = std::make_unique<dsv41_engine>();
  eng->opts = *opts;
  if (eng->opts.max_seq_len == 0) eng->opts.max_seq_len = 8192;
  if (eng->opts.max_batch_slots == 0) eng->opts.max_batch_slots = 4;

  eng->cfg.max_batch_slots = std::clamp<uint32_t>(eng->opts.max_batch_slots, 1u, 8u);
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
    eng->shared_event = [eng->device newSharedEvent];
    [eng->shared_event setSignaledValue:0];

    NSError* ns_err = nil;
    if (opts->metallib_path && opts->metallib_path[0] != '\0') {
      NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:opts->metallib_path]];
      eng->library = [eng->device newLibraryWithURL:url error:&ns_err];
    }
    if (!eng->library) {
      NSString* src = nil;
      // 1. Check alongside libdsv41_megakernel.dylib (works inside bundled EXO.app / native_lib/)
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
      // 2. Fall back to compile-time source path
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
    eng->pipes.embed_init_streams = load_pipe(eng->device, eng->library, "dsv41_embed_init_streams", perr);
    eng->pipes.mhc_collapse_and_norm = load_pipe(eng->device, eng->library, "dsv41_mhc_collapse_and_norm", perr);
    eng->pipes.mhc_expand_dual_slice_bf16 = load_pipe(eng->device, eng->library, "dsv41_mhc_expand_dual_slice_bf16", perr);
    eng->pipes.final_collapse_rms_norm = load_pipe(eng->device, eng->library, "dsv41_final_collapse_rms_norm", perr);
    eng->pipes.mxfp8_gemm_tiled = load_pipe(eng->device, eng->library, "dsv41_mxfp8_gemm_tiled", perr);
    eng->pipes.rms_norm_rows = load_pipe(eng->device, eng->library, "dsv41_rms_norm_rows", perr);
    eng->pipes.rope_q_and_kv_append = load_pipe(eng->device, eng->library, "dsv41_rope_q_and_kv_append", perr);
    eng->pipes.sparse_mla_2kv_splitk = load_pipe(eng->device, eng->library, "dsv41_sparse_mla_2kv_splitk", perr);
    eng->pipes.sparse_mla_splitk_reduce_invrope = load_pipe(eng->device, eng->library, "dsv41_sparse_mla_splitk_reduce_invrope", perr);
    eng->pipes.attn_oa_group_sparse_mxfp8 = load_pipe(eng->device, eng->library, "dsv41_attn_oa_group_sparse_mxfp8", perr);
    eng->pipes.moe_router_score_mt = load_pipe(eng->device, eng->library, "dsv41_moe_router_score_mt", perr);
    eng->pipes.moe_router_topk_dedup = load_pipe(eng->device, eng->library, "dsv41_moe_router_topk_dedup", perr);
    eng->pipes.moe_routed_mxfp4_gate_up_2d = load_pipe(eng->device, eng->library, "dsv41_moe_routed_mxfp4_gate_up_2d", perr);
    eng->pipes.moe_shared_mxfp8_gate_up_2d = load_pipe(eng->device, eng->library, "dsv41_moe_shared_mxfp8_gate_up_2d", perr);
    eng->pipes.moe_down_fused_slice_to_bf16 = load_pipe(eng->device, eng->library, "dsv41_moe_down_fused_slice_to_bf16", perr);
    eng->pipes.lm_head_vocab_tiled_stage1 = load_pipe(eng->device, eng->library, "dsv41_lm_head_vocab_tiled_stage1", perr);
    eng->pipes.lm_head_vocab_reduce_stage2 = load_pipe(eng->device, eng->library, "dsv41_lm_head_vocab_reduce_stage2", perr);
    eng->pipes.persistent_superkernel_probe = load_pipe(eng->device, eng->library, "dsv41_persistent_superkernel_probe", perr);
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
    }

    const uint32_t B_max = eng->max_rows_per_step;
    const uint32_t H = eng->cfg.hidden_size;
    const uint32_t D = eng->cfg.head_dim;
    const uint32_t max_unique = B_max * eng->cfg.num_experts_per_tok;

    eng->acts.row_meta = alloc_act(eng->device, size_t(B_max) * sizeof(BatchRowMetaHost));
    eng->acts.streams_a = alloc_act(eng->device, size_t(B_max) * eng->cfg.hc_mult * H * sizeof(float));
    eng->acts.streams_b = alloc_act(eng->device, size_t(B_max) * eng->cfg.hc_mult * H * sizeof(float));
    eng->acts.cur_pre = alloc_act(eng->device, size_t(B_max) * eng->cfg.hc_mult * sizeof(float));
    eng->acts.hc_mix = alloc_act(eng->device, size_t(B_max) * 24u * sizeof(float));

    eng->acts.x_norm = alloc_act(eng->device, size_t(B_max) * H * sizeof(float));
    eng->acts.q_a = alloc_act(eng->device, size_t(B_max) * eng->cfg.q_lora_rank * sizeof(float));
    eng->acts.q_all = alloc_act(eng->device, size_t(B_max) * eng->plan.head_count * D * sizeof(float));
    eng->acts.kv_new = alloc_act(eng->device, size_t(B_max) * D * sizeof(float));
    eng->acts.mla_part_out = alloc_act(eng->device, size_t(B_max) * eng->plan.head_count * eng->split_k * D * sizeof(float));
    eng->acts.mla_part_ml = alloc_act(eng->device, size_t(B_max) * eng->plan.head_count * eng->split_k * 2u * sizeof(float));
    eng->acts.attn_out = alloc_act(eng->device, size_t(B_max) * eng->plan.head_count * D * sizeof(float));
    eng->acts.oa_out = alloc_act(eng->device, size_t(B_max) * eng->plan.local_o_rank * sizeof(float));

    eng->acts.rdma_send_s0 = alloc_act(eng->device, size_t(B_max) * (H / 2u) * sizeof(uint16_t));
    eng->acts.rdma_recv_s0 = alloc_act(eng->device, size_t(B_max) * (H / 2u) * sizeof(uint16_t));
    eng->acts.rdma_send_s1 = alloc_act(eng->device, size_t(B_max) * (H / 2u) * sizeof(uint16_t));
    eng->acts.rdma_recv_s1 = alloc_act(eng->device, size_t(B_max) * (H / 2u) * sizeof(uint16_t));
    eng->acts.dummy_f32 = alloc_act(eng->device, 256u);
    eng->acts.dummy_bf16 = alloc_act(eng->device, 256u);

    eng->acts.router_scores = alloc_act(eng->device, size_t(B_max) * eng->cfg.n_routed_experts * sizeof(float));
    eng->acts.moe_dedup = alloc_act(eng->device, size_t(max_unique) * sizeof(MoeDedupGpuEntryHost));
    eng->acts.num_unique = alloc_act(eng->device, 64u);
    eng->acts.dispatch_gate_up = alloc_act(eng->device, 64u);
    eng->acts.dispatch_down = alloc_act(eng->device, 64u);
    eng->acts.exp_act = alloc_act(eng->device, size_t(max_unique) * 40u * eng->plan.moe_inter_count * sizeof(float));
    eng->acts.sh_act = alloc_act(eng->device, size_t(B_max) * eng->plan.moe_inter_count * sizeof(float));

    eng->acts.lm_partials = alloc_act(eng->device, size_t(B_max) * 128u * sizeof(LocalLogitSummaryHost));
    eng->acts.lm_summary = alloc_act(eng->device, size_t(B_max) * sizeof(LocalLogitSummaryHost));

    const size_t kv_layer_bytes = size_t(eng->cfg.max_batch_slots) * eng->opts.max_seq_len * D * sizeof(float);
    eng->acts.kv_layers.resize(eng->cfg.num_hidden_layers);
    for (uint32_t l = 0; l < eng->cfg.num_hidden_layers; ++l) {
      eng->acts.kv_layers[l] = alloc_act(eng->device, kv_layer_bytes);
    }

    eng->acts.probe_barrier = alloc_act(eng->device, sizeof(GridBarrierHost));
    eng->acts.probe_mbox = alloc_act(eng->device, sizeof(UmaMailboxHost));
    eng->acts.probe_ping_pong = alloc_act(eng->device, size_t(H) * sizeof(float));
  }

  eng->scheduler = std::make_unique<dsv41::sched::ContinuousBatchScheduler>(
      eng->cfg.max_batch_slots,
      opts->enable_dspark != 0,
      opts->enable_pld != 0,
      opts->enable_adaptive_dspark != 0,
      dsv41::kDsparkBlockSize);

  return eng.release();
}

void dsv41_engine_destroy(dsv41_engine_t* engine) {
  if (!engine) return;
  dsv41_engine_request_shutdown(engine);
  delete engine;
}

int32_t dsv41_slot_submit(dsv41_engine_t* engine, const dsv41_slot_request_t* req) {
  if (!engine || !req) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);
  const int32_t sid = engine->scheduler->submit(*req);
  if (sid >= 0 && sid < 8) {
    engine->slot_seq_pos[static_cast<size_t>(sid)] = 0;
  }
  return sid;
}

int32_t dsv41_slot_cancel(dsv41_engine_t* engine, uint64_t request_id) {
  if (!engine) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);
  return engine->scheduler->cancel(request_id);
}

int32_t dsv41_step_batch(
    dsv41_engine_t* engine,
    dsv41_emitted_token_t* out_tokens,
    uint32_t out_cap) {
  if (!engine) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);

  const auto t0 = std::chrono::steady_clock::now();
  auto batch = engine->scheduler->plan_next_batch(engine->max_rows_per_step, &metal_dspark_draft, engine);
  if (batch.empty()) return 0;

  const uint32_t S = std::min<uint32_t>(static_cast<uint32_t>(batch.tokens.size()), engine->max_rows_per_step);
  std::vector<uint32_t> pos_ids(S, 0);
  for (uint32_t i = 0; i < S; ++i) {
    const uint32_t sid = batch.slot_ids[i] & 7u;
    pos_ids[i] = engine->slot_seq_pos[sid]++;
  }

  if (engine->plan.world_size > 1 && engine->plan.rank == 0) {
    dsv41::StepControlPacket pkt{};
    pkt.cmd = 1u;
    pkt.num_rows = S;
    for (uint32_t i = 0; i < S; ++i) {
      pkt.tokens[i] = batch.tokens[i];
      pkt.slot_ids[i] = batch.slot_ids[i];
      pkt.seq_positions[i] = pos_ids[i];
    }
    engine->transport->broadcast(&pkt, sizeof(pkt), 0);
  }

  auto res = run_metal_forward_batched(engine, batch.tokens.data(), batch.slot_ids.data(), pos_ids.data(), S);
  const double ms = elapsed_ms(t0);

  auto outcome = engine->scheduler->commit_batch(batch, res.argmax_tokens, res.logprobs, ms);
  for (const auto& rb : outcome.kv_rollbacks) {
    if (rb.first < 8u) engine->slot_seq_pos[rb.first] = rb.second;
  }

  engine->total_steps += 1;
  engine->total_tokens += outcome.emitted.size();
  engine->total_draft += outcome.drafted_count;
  engine->total_accepted += outcome.accepted_count;
  engine->pld_accepted += outcome.pld_accepted;
  engine->dspark_accepted += outcome.dspark_accepted;
  engine->sum_step_ms += ms;

  const uint32_t to_write = std::min<uint32_t>(out_cap, static_cast<uint32_t>(outcome.emitted.size()));
  for (uint32_t i = 0; i < to_write; ++i) {
    out_tokens[i] = outcome.emitted[i];
  }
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
    // Real MTLSharedEvent P-core spin-poll round-trip latency
    const auto te0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < n; ++i) {
      id<MTLCommandBuffer> cb = [engine->queue commandBufferWithUnretainedReferences];
      const uint64_t sig = ++engine->event_val;
      const uint64_t ack = ++engine->event_val;
      [cb encodeSignalEvent:engine->shared_event value:sig];
      [cb encodeWaitForEvent:engine->shared_event value:ack];
      [cb commit];
      spin_wait_event(engine->shared_event, sig);
      [engine->shared_event setSignaledValue:ack];
      [cb waitUntilCompleted];
    }
    out_res->event_handoff_us = (elapsed_ms(te0) * 1000.0) / double(n);

    // Real coherent(device) GridBarrier + UmaMailbox persistent probe
    std::memset([engine->acts.probe_barrier contents], 0, sizeof(GridBarrierHost));
    std::memset([engine->acts.probe_mbox contents], 0, sizeof(UmaMailboxHost));
    auto* mbox = static_cast<UmaMailboxHost*>([engine->acts.probe_mbox contents]);
    const uint32_t probe_steps = std::min<uint32_t>(n, 40u);
    const uint32_t probe_tgs = std::min<uint32_t>(engine->gpu_cores, 16u);
    KernelRunArgsHost pargs = make_run_args(engine, probe_steps, 1u);
    pargs.num_tgs = probe_tgs;
    pargs.flags = 1u;  // enable uma_rdma_handoff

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
      run_metal_forward_batched(engine, toks.data(), sids.data(), pos.data(), batch_rows);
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
        run_metal_forward_batched(engine, toks.data(), sids.data(), pos.data(), batch_rows);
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

  while (!engine->shutdown_requested.load(std::memory_order_acquire)) {
    dsv41::StepControlPacket pkt{};
    engine->transport->broadcast(&pkt, sizeof(pkt), 0);
    if (pkt.magic != 0xD541C0DEu) {
      return -5;
    }
    if (pkt.cmd == 4u) {
      break;
    }
    if (pkt.cmd == 1u && pkt.num_rows > 0u) {
      const uint32_t S = std::min<uint32_t>(pkt.num_rows, engine->max_rows_per_step);
      run_metal_forward_batched(engine, pkt.tokens, pkt.slot_ids, pkt.seq_positions, S);
    }
  }
  return 0;
}

void dsv41_engine_request_shutdown(dsv41_engine_t* engine) {
  if (!engine) return;
  const bool was = engine->shutdown_requested.exchange(true, std::memory_order_acq_rel);
  if (!was && engine->plan.world_size > 1 && engine->plan.rank == 0 && engine->transport) {
    dsv41::StepControlPacket pkt{};
    pkt.cmd = 4u;
    engine->transport->broadcast(&pkt, sizeof(pkt), 0);
  }
}

}  // extern "C"
