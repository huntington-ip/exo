#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "dsv41_config.hpp"
#include "dsv41_quant.hpp"
#include "dsv41_rdma.hpp"

namespace dsv41 {
namespace ref {

// ============================================================================
// Portable C++20 Exact Reference Kernels for DeepSeek-V4.1-Flash
// Used both as the CPU validation oracle (bit/numerical parity against Metal)
// AND as the runnable C-ABI backend on non-macOS hosts for full end-to-end testing.
// ============================================================================

void rms_norm(
    const float* x,
    const float* weight,
    float* out,
    uint32_t dim,
    float eps) noexcept;

// Fused mHC (HyperConnection) 4-stream collapse + 20-iter Sinkhorn-Knopp + pre-block RMSNorm
struct MhcMixOut {
  std::array<float, kHcMult> pre{};
  std::array<float, kHcMult> post{};
  std::array<float, kHcMult * kHcMult> comb{};
};

void mhc_compute_mixes(
    const float* streams,        // [hc_mult, H]
    const float* fn_w,           // [hc_mult*2 + hc_mult*hc_mult, hc_mult*H]
    const float* base,           // [hc_mult*2 + hc_mult*hc_mult]
    const float* scale,          // [3] (pre, post, comb scales)
    uint32_t H,
    uint32_t hc_mult,
    uint32_t sinkhorn_iters,
    float hc_eps,
    MhcMixOut& out_mix) noexcept;

void mhc_collapse_with_pre(
    const float* streams,        // [hc_mult, H]
    const float* pre_mix,        // [hc_mult]
    const float* block_norm_w,   // [H]
    uint32_t H,
    uint32_t hc_mult,
    float rms_eps,
    float* out_x_norm) noexcept;

void mhc_collapse_and_norm(
    const float* streams,        // [hc_mult, H]
    const float* fn_w,           // [hc_mult*2 + hc_mult*hc_mult, hc_mult*H]
    const float* base,           // [hc_mult*2 + hc_mult*hc_mult]
    const float* scale,          // [3] (pre, post, comb scales)
    const float* block_norm_w,   // [H]
    uint32_t H,
    uint32_t hc_mult,
    uint32_t sinkhorn_iters,
    float hc_eps,
    float rms_eps,
    float* out_x_norm,           // [H]
    MhcMixOut& out_mix) noexcept;

void mhc_expand(
    const float* streams_in,     // [hc_mult, H]
    const float* branch_out,     // [H]
    const MhcMixOut& mix,
    uint32_t H,
    uint32_t hc_mult,
    float* streams_out) noexcept;

// YaRN RoPE & Inverse RoPE (exact round-trip: inv_rope(rope(x)) == x)
void apply_yarn_rope(
    float* vec,                  // [rope_dim] (last 64 dims of head_dim=512)
    uint32_t rope_dim,
    uint32_t pos,
    float theta,
    bool inverse,
    float yarn_factor = kYarnFactor,
    uint32_t orig_max_pos = kOrigMaxPositionEmbeddings,
    float beta_fast = kYarnBetaFast,
    float beta_slow = kYarnBetaSlow) noexcept;

// Quantized GEMM / GEMV (supports S=1..40 batched rows reading weights ONCE)
void mxfp8_linear_batched(
    const float* x,              // [S, K]
    const uint8_t* w_q,          // [M, K] E4M3
    const uint8_t* w_scale,      // [ceil(M/32), ceil(K/32)] UE8M0
    float* y,                    // [S, M]
    uint32_t S,
    uint32_t M,
    uint32_t K) noexcept;

void mxfp4_linear_batched(
    const float* x,              // [S, K]
    const uint8_t* w_packed,     // [M, K/2] E2M1 nibbles
    const uint8_t* w_scale,      // [M, K/32] UE8M0
    float* y,                    // [S, M]
    uint32_t S,
    uint32_t M,
    uint32_t K) noexcept;

inline float clamped_swiglu(float gate, float up, float limit = kSwigluLimit) noexcept {
  const float g = std::min(gate, limit);
  const float u = std::clamp(up, -limit, limit);
  const float silu_g = g / (1.0f + std::exp(-g));
  return silu_g * u;
}

// MoE Router (sqrtsoftplus + bias-guided top-K + norm_topk_prob + scaling) + MOE_DEDUP planner
struct MoeRouteRow {
  std::array<uint16_t, 8> experts{};
  std::array<float, 8> weights{};
};

struct MoeDedupEntry {
  uint16_t expert_id = 0;
  uint16_t num_hits = 0;
  std::array<uint8_t, kMaxVerifyRows> rows{};
  std::array<float, kMaxVerifyRows> weights{};
};

void moe_route_and_dedup(
    const float* x_norm,         // [S, H]
    const uint16_t* router_bf16, // [E, H]
    const float* router_bias,    // [E] (nullable)
    uint32_t S,
    uint32_t H,
    uint32_t E,
    uint32_t top_k,
    bool norm_topk,
    float routed_scale,
    std::vector<MoeRouteRow>& out_routes,
    std::vector<MoeDedupEntry>& out_dedup);

// O(N) 3-pass 8-bit MSB radix top-K selector (exact IEEE-754 non-negative / general float order)
void radix_topk(
    const float* scores,
    uint32_t N,
    uint32_t K,
    std::vector<uint32_t>& out_indices);

// Split-K Sparse MLA (K=V, D=head_dim, SWA + CSA2 top-K + learned attn_sink + inv-RoPE)
void sparse_mla_decode_head(
    const float* q,              // [head_dim]
    const float* kv_rows,        // [num_kv, head_dim]
    uint32_t num_kv,
    uint32_t head_dim,
    float scale,
    float attn_sink,
    float* out_head) noexcept;

// Engram multi-head polynomial rolling N-gram hash (n=2,3,4 x 8 heads = 24 hashes)
void engram_hash_token(
    const int32_t* token_history,
    uint32_t history_len,
    uint64_t num_embeddings,
    uint32_t n_heads,
    uint32_t max_ngram,
    std::vector<uint64_t>& out_row_ids);

inline float signed_sqrt(float x) noexcept {
  return std::copysign(std::sqrt(std::fabs(x) + 1e-12f), x);
}

// Distributed Vocab-Sharded LM Head: returns global argmax token + exact global logprob
struct DistributedLogitResult {
  int32_t argmax_token = 0;
  float max_logit = -1e30f;
  float global_lse = 0.0f;
};

DistributedLogitResult distributed_lm_head_argmax_lse(
    const float* hidden_norm,    // [H]
    const uint16_t* lm_head_bf16,// [vocab_local, H]
    uint32_t vocab_local,
    uint32_t vocab_start,
    uint32_t H,
    rdma::IRdmaTransport& transport);

// ============================================================================
// Complete Tiny/Full TP-Sharded DeepSeek-V4.1 Reference Model
// Runs real multi-threaded TP=1..6 distributed inference over IRdmaTransport
// (both standard & Dual-Slice Pipelined Overlap modes) for exact parity tests!
// ============================================================================

struct LayerWeightsRef {
  // mHC attn & ffn
  std::vector<float> hc_attn_fn, hc_attn_base, hc_attn_scale;
  std::vector<float> hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
  std::vector<float> attn_norm, ffn_norm;

  // Attention MXFP8 weights (sharded along head/o_lora dims per TpPlan)
  std::vector<uint8_t> wq_a_q, wq_a_s;
  std::vector<float> q_norm;
  std::vector<uint8_t> wq_b_q, wq_b_s;     // [local_heads * head_dim, q_lora_rank]
  std::vector<uint8_t> wkv_q, wkv_s;       // [head_dim, H]
  std::vector<float> kv_norm;
  std::vector<uint8_t> wo_a_q, wo_a_s;     // [local_o_rank, local_heads * head_dim] (group-sparse)
  std::vector<uint8_t> wo_b_q, wo_b_s;     // [H, local_o_rank]
  std::vector<float> attn_sink;            // [local_heads]

  // Router (narrow BF16) + bias
  std::vector<uint16_t> router_bf16;       // [n_routed_experts, H]
  std::vector<float> router_bias;          // [n_routed_experts]

  // Routed Experts MXFP4 (sharded along moe_intermediate_size: I_local = I / world_size)
  // Layout: [E, I_local, H] for w1 (gate) & w3 (up), [E, H, I_local] for w2 (down)
  std::vector<uint8_t> exp_w1_q, exp_w1_s;
  std::vector<uint8_t> exp_w3_q, exp_w3_s;
  std::vector<uint8_t> exp_w2_q, exp_w2_s;

  // Shared Expert MXFP8 (sharded along moe_intermediate_size)
  std::vector<uint8_t> sh_w1_q, sh_w1_s;
  std::vector<uint8_t> sh_w3_q, sh_w3_s;
  std::vector<uint8_t> sh_w2_q, sh_w2_s;
};

struct SlotKvStateRef {
  // Per-layer sliding window KV cache: [num_layers][seq_len * head_dim]
  std::vector<std::vector<float>> kv_cache;
  uint32_t seq_len = 0;

  void init(uint32_t num_layers) {
    kv_cache.assign(num_layers, {});
    seq_len = 0;
  }
  void truncate(uint32_t new_len, uint32_t head_dim) {
    if (new_len < seq_len) {
      for (auto& k : kv_cache) {
        k.resize(size_t(new_len) * head_dim);
      }
      seq_len = new_len;
    }
  }
};

class ReferenceTpModel {
 public:
  ReferenceTpModel(
      ModelConfig cfg,
      uint32_t rank,
      uint32_t world_size,
      std::shared_ptr<rdma::IRdmaTransport> transport,
      bool overlap_dual_slice = false);

  // Deterministic synthetic weight builder so TP=1 and TP=6 share the exact same
  // logical model weights (sharded cleanly per TpPlan) for bit/numerical parity tests!
  void init_deterministic_weights(uint64_t seed);

  // Forward pass for a single slot or batched multi-slot rows (S=1..40)
  // Returns distributed argmax token + LSE per row.
  std::vector<DistributedLogitResult> forward_batched(
      const std::vector<int32_t>& token_ids,
      const std::vector<uint32_t>& slot_ids,
      std::vector<SlotKvStateRef>& slot_caches,
      std::vector<float>* out_last_hidden = nullptr);

  const ModelConfig& config() const noexcept { return cfg_; }
  const TpPlan& tp_plan() const noexcept { return plan_; }

 private:
  void collective_all_sum_hidden(
      const std::vector<float>& local_fp32,
      uint32_t S,
      std::vector<float>& out_fp32);

  ModelConfig cfg_;
  TpPlan plan_;
  std::shared_ptr<rdma::IRdmaTransport> transport_;
  bool overlap_dual_slice_ = false;

  std::vector<uint16_t> embed_bf16_;       // [V, H]
  std::vector<float> final_norm_;          // [H]
  std::vector<uint16_t> lm_head_bf16_;     // [vocab_local, H]
  std::vector<LayerWeightsRef> layers_;
};

}  // namespace ref
}  // namespace dsv41
