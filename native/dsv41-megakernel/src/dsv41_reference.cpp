#include "dsv41_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace dsv41 {
namespace ref {

namespace {

// Deterministic xorshift64* PRNG for reproducible TP=1 vs TP=6 synthetic weights
struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t s) : state(s) {}
  uint64_t next_u64() noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  float next_uniform(float lo, float hi) noexcept {
    const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
  }
};

// IEEE-754 float -> order-preserving uint32 for MSB radix sorting (ascending)
inline uint32_t float_to_sortable_u32(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

}  // namespace

// ============================================================================
// RMSNorm (exact DeepSeek-V4.1 eps = 1e-20)
// ============================================================================

void rms_norm(
    const float* x,
    const float* weight,
    float* out,
    uint32_t dim,
    float eps) noexcept {
  double sum_sq = 0.0;
  for (uint32_t i = 0; i < dim; ++i) {
    sum_sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  const float inv = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps)));
  for (uint32_t i = 0; i < dim; ++i) {
    out[i] = x[i] * inv * (weight ? weight[i] : 1.0f);
  }
}

// ============================================================================
// Exact DeepSeek-V4.1 mHC (HyperConnection) matching model.py lines 337-388
//   - pre  = sigmoid(z_pre) + hc_eps  (used by the NEXT sublayer / layer!)
//   - post = 2 * sigmoid(z_post)
//   - comb = softmax(z_comb, axis=-1) + hc_eps -> Sinkhorn: col-norm first,
//            then (sinkhorn_iters - 1) x (row-norm, col-norm)
// ============================================================================

void mhc_compute_mixes(
    const float* streams,
    const float* fn_w,
    const float* base,
    const float* scale,
    uint32_t H,
    uint32_t hc_mult,
    uint32_t sinkhorn_iters,
    float hc_eps,
    MhcMixOut& out_mix) noexcept {
  const uint32_t n = std::min<uint32_t>(hc_mult, kHcMult);
  const uint32_t flat_dim = n * H;
  const uint32_t out_dim = 2u * n + n * n;

  double sum_sq = 0.0;
  for (uint32_t i = 0; i < flat_dim; ++i) {
    sum_sq += static_cast<double>(streams[i]) * static_cast<double>(streams[i]);
  }
  const float inv_rms = static_cast<float>(
      1.0 / std::sqrt(sum_sq / static_cast<double>(flat_dim) + static_cast<double>(hc_eps)));

  std::array<float, 2u * kHcMult + kHcMult * kHcMult> logits{};
  for (uint32_t o = 0; o < out_dim; ++o) {
    double acc = 0.0;
    const float* row = fn_w + size_t(o) * flat_dim;
    for (uint32_t i = 0; i < flat_dim; ++i) {
      acc += static_cast<double>(row[i]) * static_cast<double>(streams[i] * inv_rms);
    }
    logits[o] = static_cast<float>(acc);
  }

  for (uint32_t i = 0; i < n; ++i) {
    const float z_pre = scale[0] * logits[i] + base[i];
    const float z_post = scale[1] * logits[n + i] + base[n + i];
    out_mix.pre[i] = 1.0f / (1.0f + std::exp(-z_pre)) + hc_eps;
    out_mix.post[i] = 2.0f / (1.0f + std::exp(-z_post));
  }

  // Row-wise softmax + hc_eps (matching model.py line 366: mx.softmax(comb, axis=-1) + eps)
  for (uint32_t r = 0; r < n; ++r) {
    float row_max = -std::numeric_limits<float>::infinity();
    for (uint32_t c = 0; c < n; ++c) {
      const float z = scale[2] * logits[2u * n + r * n + c] + base[2u * n + r * n + c];
      out_mix.comb[r * n + c] = z;
      if (z > row_max) row_max = z;
    }
    float row_sum = 0.0f;
    for (uint32_t c = 0; c < n; ++c) {
      const float e = std::exp(out_mix.comb[r * n + c] - row_max);
      out_mix.comb[r * n + c] = e;
      row_sum += e;
    }
    const float inv_r = 1.0f / std::max(row_sum, hc_eps);
    for (uint32_t c = 0; c < n; ++c) {
      out_mix.comb[r * n + c] = out_mix.comb[r * n + c] * inv_r + hc_eps;
    }
  }

  // Exact DeepSeek-V4.1 Sinkhorn-Knopp (model.py lines 369-378):
  // Column normalize first, then (sinkhorn_iters - 1) x (row norm, col norm)
  auto col_norm = [&]() {
    for (uint32_t c = 0; c < n; ++c) {
      float s = 0.0f;
      for (uint32_t r = 0; r < n; ++r) s += out_mix.comb[r * n + c];
      const float inv = 1.0f / std::max(s, hc_eps);
      for (uint32_t r = 0; r < n; ++r) out_mix.comb[r * n + c] *= inv;
    }
  };
  auto row_norm = [&]() {
    for (uint32_t r = 0; r < n; ++r) {
      float s = 0.0f;
      for (uint32_t c = 0; c < n; ++c) s += out_mix.comb[r * n + c];
      const float inv = 1.0f / std::max(s, hc_eps);
      for (uint32_t c = 0; c < n; ++c) out_mix.comb[r * n + c] *= inv;
    }
  };

  if (sinkhorn_iters > 0) {
    col_norm();
    for (uint32_t it = 1; it < sinkhorn_iters; ++it) {
      row_norm();
      col_norm();
    }
  }
}

void mhc_collapse_with_pre(
    const float* streams,
    const float* pre_mix,
    const float* block_norm_w,
    uint32_t H,
    uint32_t hc_mult,
    float rms_eps,
    float* out_x_norm) noexcept {
  const uint32_t n = std::min<uint32_t>(hc_mult, kHcMult);
  std::vector<float> collapsed(H, 0.0f);
  for (uint32_t d = 0; d < H; ++d) {
    float acc = 0.0f;
    for (uint32_t r = 0; r < n; ++r) {
      acc += pre_mix[r] * streams[size_t(r) * H + d];
    }
    collapsed[d] = acc;
  }
  rms_norm(collapsed.data(), block_norm_w, out_x_norm, H, rms_eps);
}

void mhc_collapse_and_norm(
    const float* streams,
    const float* fn_w,
    const float* base,
    const float* scale,
    const float* block_norm_w,
    uint32_t H,
    uint32_t hc_mult,
    uint32_t sinkhorn_iters,
    float hc_eps,
    float rms_eps,
    float* out_x_norm,
    MhcMixOut& out_mix) noexcept {
  mhc_compute_mixes(streams, fn_w, base, scale, H, hc_mult, sinkhorn_iters, hc_eps, out_mix);
  mhc_collapse_with_pre(streams, out_mix.pre.data(), block_norm_w, H, hc_mult, rms_eps, out_x_norm);
}

void mhc_expand(
    const float* streams_in,
    const float* branch_out,
    const MhcMixOut& mix,
    uint32_t H,
    uint32_t hc_mult,
    float* streams_out) noexcept {
  const uint32_t n = std::min<uint32_t>(hc_mult, kHcMult);
  for (uint32_t r = 0; r < n; ++r) {
    const float post_r = mix.post[r];
    float* dst = streams_out + size_t(r) * H;
    for (uint32_t d = 0; d < H; ++d) {
      float acc = post_r * branch_out[d];
      for (uint32_t c = 0; c < n; ++c) {
        acc += mix.comb[r * n + c] * streams_in[size_t(c) * H + d];
      }
      dst[d] = acc;
    }
  }
}

// ============================================================================
// YaRN RoPE & Exact Inverse RoPE
// ============================================================================

void apply_yarn_rope(
    float* vec,
    uint32_t rope_dim,
    uint32_t pos,
    float theta,
    bool inverse,
    float yarn_factor,
    uint32_t orig_max_pos,
    float beta_fast,
    float beta_slow) noexcept {
  const uint32_t half = rope_dim / 2u;
  std::vector<float> inv_freq(half);
  const bool use_yarn = (yarn_factor > 1.0f);
  compute_rope_inv_freq(rope_dim, theta, use_yarn, inv_freq.data(),
                        yarn_factor, beta_fast, beta_slow, orig_max_pos);

  for (uint32_t i = 0; i < half; ++i) {
    const float angle = (inverse ? -1.0f : 1.0f) * static_cast<float>(pos) * inv_freq[i];
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    // Interleaved pair rotation (matches DeepSeek RoPE layout)
    const float x0 = vec[2u * i];
    const float x1 = vec[2u * i + 1u];
    vec[2u * i] = x0 * c - x1 * s;
    vec[2u * i + 1u] = x0 * s + x1 * c;
  }
}

// ============================================================================
// Quantized GEMM / GEMV (MXFP8 32x32 & MXFP4 1x32)
// ============================================================================

void mxfp8_linear_batched(
    const float* x,
    const uint8_t* w_q,
    const uint8_t* w_scale,
    float* y,
    uint32_t S,
    uint32_t M,
    uint32_t K) noexcept {
  const uint32_t kb = (K + 31u) / 32u;
  for (uint32_t s = 0; s < S; ++s) {
    const float* xs = x + size_t(s) * K;
    float* ys = y + size_t(s) * M;
    for (uint32_t m = 0; m < M; ++m) {
      const uint32_t rblk = m / 32u;
      const uint8_t* wrow = w_q + size_t(m) * K;
      const uint8_t* srow = w_scale + size_t(rblk) * kb;
      float acc = 0.0f;
      for (uint32_t cb = 0; cb < kb; ++cb) {
        const float sc = quant::ue8m0_to_f32(srow[cb]);
        const uint32_t k0 = cb * 32u;
        const uint32_t k1 = std::min<uint32_t>(K, k0 + 32u);
        float blk = 0.0f;
        for (uint32_t k = k0; k < k1; ++k) {
          blk += xs[k] * quant::fp8_e4m3_to_f32(wrow[k]);
        }
        acc += blk * sc;
      }
      ys[m] = acc;
    }
  }
}

void mxfp4_linear_batched(
    const float* x,
    const uint8_t* w_packed,
    const uint8_t* w_scale,
    float* y,
    uint32_t S,
    uint32_t M,
    uint32_t K) noexcept {
  const uint32_t kb = K / 32u;
  const uint32_t row_bytes = K / 2u;
  for (uint32_t s = 0; s < S; ++s) {
    const float* xs = x + size_t(s) * K;
    float* ys = y + size_t(s) * M;
    for (uint32_t m = 0; m < M; ++m) {
      const uint8_t* wrow = w_packed + size_t(m) * row_bytes;
      const uint8_t* srow = w_scale + size_t(m) * kb;
      float acc = 0.0f;
      for (uint32_t cb = 0; cb < kb; ++cb) {
        const float sc = quant::ue8m0_to_f32(srow[cb]);
        const uint8_t* b = wrow + size_t(cb) * 16u;
        const float* xk = xs + size_t(cb) * 32u;
        float blk = 0.0f;
        for (uint32_t i = 0; i < 16u; ++i) {
          const uint8_t packed = b[i];
          blk += xk[2u * i] * quant::fp4_e2m1_to_f32(packed & 0x0Fu);
          blk += xk[2u * i + 1u] * quant::fp4_e2m1_to_f32((packed >> 4) & 0x0Fu);
        }
        acc += blk * sc;
      }
      ys[m] = acc;
    }
  }
}

// ============================================================================
// MoE Router (sqrtsoftplus + bias-guided top-K) + MOE_DEDUP Planner
// ============================================================================

void moe_route_and_dedup(
    const float* x_norm,
    const uint16_t* router_bf16,
    const float* router_bias,
    uint32_t S,
    uint32_t H,
    uint32_t E,
    uint32_t top_k,
    bool norm_topk,
    float routed_scale,
    std::vector<MoeRouteRow>& out_routes,
    std::vector<MoeDedupEntry>& out_dedup) {
  out_routes.assign(S, MoeRouteRow{});
  std::vector<int32_t> expert_to_dedup(E, -1);
  out_dedup.clear();

  std::vector<float> scores(E);
  std::vector<float> sel_scores(E);
  std::vector<uint32_t> idx(E);

  for (uint32_t s = 0; s < S; ++s) {
    const float* xs = x_norm + size_t(s) * H;
    for (uint32_t e = 0; e < E; ++e) {
      const uint16_t* wrow = router_bf16 + size_t(e) * H;
      float dot = 0.0f;
      for (uint32_t d = 0; d < H; ++d) {
        dot += xs[d] * quant::bf16_to_f32(wrow[d]);
      }
      // DeepSeek-V4.1 scoring_func = "sqrtsoftplus": sqrt(log(1 + exp(x)))
      const float sp = (dot > 20.0f) ? dot : std::log1p(std::exp(dot));
      const float sc = std::sqrt(std::max(sp, 0.0f));
      scores[e] = sc;
      sel_scores[e] = sc + (router_bias ? router_bias[e] : 0.0f);
      idx[e] = e;
    }

    const uint32_t k = std::min<uint32_t>(top_k, E);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](uint32_t a, uint32_t b) {
                        if (sel_scores[a] != sel_scores[b]) return sel_scores[a] > sel_scores[b];
                        return a < b;
                      });

    float sum_w = 0.0f;
    for (uint32_t j = 0; j < k; ++j) {
      out_routes[s].experts[j] = static_cast<uint16_t>(idx[j]);
      out_routes[s].weights[j] = scores[idx[j]];
      sum_w += scores[idx[j]];
    }
    const float inv_sum = (norm_topk && sum_w > 1e-20f) ? (routed_scale / sum_w) : routed_scale;
    for (uint32_t j = 0; j < k; ++j) {
      const uint16_t eid = out_routes[s].experts[j];
      const float w = out_routes[s].weights[j] * inv_sum;
      out_routes[s].weights[j] = w;

      int32_t pos = expert_to_dedup[eid];
      if (pos < 0) {
        pos = static_cast<int32_t>(out_dedup.size());
        expert_to_dedup[eid] = pos;
        MoeDedupEntry entry{};
        entry.expert_id = eid;
        out_dedup.push_back(entry);
      }
      auto& de = out_dedup[static_cast<size_t>(pos)];
      if (de.num_hits < kMaxVerifyRows) {
        de.rows[de.num_hits] = static_cast<uint8_t>(s);
        de.weights[de.num_hits] = w;
        ++de.num_hits;
      }
    }
  }
}

// ============================================================================
// O(N) 3-Pass 8-Bit MSB Radix Top-K Selector (Matches Metal Indexer Kernel!)
// ============================================================================

void radix_topk(
    const float* scores,
    uint32_t N,
    uint32_t K,
    std::vector<uint32_t>& out_indices) {
  out_indices.clear();
  if (N == 0 || K == 0) return;
  const uint32_t k_eff = std::min<uint32_t>(N, K);
  if (k_eff == N) {
    out_indices.resize(N);
    std::iota(out_indices.begin(), out_indices.end(), 0u);
    std::sort(out_indices.begin(), out_indices.end(), [&](uint32_t a, uint32_t b) {
      if (scores[a] != scores[b]) return scores[a] > scores[b];
      return a < b;
    });
    return;
  }

  // Convert floats to order-preserving uint32 keys and descend 4 x 8-bit MSB buckets
  std::vector<uint32_t> keys(N);
  for (uint32_t i = 0; i < N; ++i) {
    keys[i] = float_to_sortable_u32(scores[i]);
  }

  uint32_t prefix = 0;
  uint32_t prefix_mask = 0;
  uint32_t remaining = k_eff;
  out_indices.reserve(k_eff);

  for (int shift = 24; shift >= 0 && remaining > 0; shift -= 8) {
    std::array<uint32_t, 256> hist{};
    for (uint32_t i = 0; i < N; ++i) {
      if ((keys[i] & prefix_mask) == prefix) {
        ++hist[(keys[i] >> shift) & 0xFFu];
      }
    }
    int pivot_bucket = -1;
    for (int b = 255; b >= 0; --b) {
      if (hist[static_cast<size_t>(b)] == 0) continue;
      if (hist[static_cast<size_t>(b)] < remaining) {
        remaining -= hist[static_cast<size_t>(b)];
      } else {
        pivot_bucket = b;
        break;
      }
    }
    // Emit all strictly greater buckets at this pass immediately
    if (pivot_bucket < 0) break;
    const uint32_t min_strict = prefix | (static_cast<uint32_t>(pivot_bucket + 1) << shift);
    for (uint32_t i = 0; i < N; ++i) {
      if ((keys[i] & prefix_mask) == prefix) {
        const uint32_t b = (keys[i] >> shift) & 0xFFu;
        if (static_cast<int>(b) > pivot_bucket) {
          (void)min_strict;
          out_indices.push_back(i);
        }
      }
    }
    prefix |= (static_cast<uint32_t>(pivot_bucket) << shift);
    prefix_mask |= (0xFFu << shift);
  }

  // Fill exact remaining ties from final prefix bucket
  if (out_indices.size() < k_eff) {
    for (uint32_t i = 0; i < N && out_indices.size() < k_eff; ++i) {
      if ((keys[i] & prefix_mask) == prefix) {
        out_indices.push_back(i);
      }
    }
  }

  std::sort(out_indices.begin(), out_indices.end(), [&](uint32_t a, uint32_t b) {
    if (scores[a] != scores[b]) return scores[a] > scores[b];
    return a < b;
  });
}

// ============================================================================
// Split-K Sparse MLA Decode Head (K = V, learned attn_sink, exact online softmax)
// ============================================================================

void sparse_mla_decode_head(
    const float* q,
    const float* kv_rows,
    uint32_t num_kv,
    uint32_t head_dim,
    float scale,
    float attn_sink,
    float* out_head) noexcept {
  std::fill(out_head, out_head + head_dim, 0.0f);
  if (num_kv == 0) return;

  // Learned attention sink contributes a virtual key with score = attn_sink and value = 0
  float m = attn_sink;
  float l = 1.0f;  // exp(attn_sink - attn_sink)

  for (uint32_t t = 0; t < num_kv; ++t) {
    const float* kv = kv_rows + size_t(t) * head_dim;
    float dot = 0.0f;
    for (uint32_t d = 0; d < head_dim; ++d) dot += q[d] * kv[d];
    const float sc = dot * scale;
    const float m_new = std::max(m, sc);
    const float alpha = std::exp(m - m_new);
    const float p = std::exp(sc - m_new);
    l = l * alpha + p;
    for (uint32_t d = 0; d < head_dim; ++d) {
      out_head[d] = out_head[d] * alpha + p * kv[d];
    }
    m = m_new;
  }

  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  for (uint32_t d = 0; d < head_dim; ++d) {
    out_head[d] *= inv_l;
  }
}

// ============================================================================
// Engram Multi-Head Polynomial Rolling N-Gram Hash (n=2..max_ngram x n_heads)
// ============================================================================

void engram_hash_token(
    const int32_t* token_history,
    uint32_t history_len,
    uint64_t num_embeddings,
    uint32_t n_heads,
    uint32_t max_ngram,
    std::vector<uint64_t>& out_row_ids) {
  out_row_ids.clear();
  if (num_embeddings == 0 || max_ngram < 2) return;
  const uint32_t n_orders = max_ngram - 1u;  // n = 2, 3, ..., max_ngram
  out_row_ids.reserve(size_t(n_orders) * n_heads);

  // Distinct odd prime multipliers per (order, head)
  constexpr uint64_t kSeedBase = 0x9E3779B97F4A7C15ULL;
  for (uint32_t n = 2; n <= max_ngram; ++n) {
    for (uint32_t h = 0; h < n_heads; ++h) {
      uint64_t mult = (2ULL * (uint64_t(n) * 31ULL + uint64_t(h) * 131ULL) + 1ULL) * 0xBF58476D1CE4E5B9ULL | 1ULL;
      uint64_t acc = kSeedBase ^ (uint64_t(n) << 32) ^ uint64_t(h);
      for (uint32_t j = 0; j < n; ++j) {
        int32_t tok = static_cast<int32_t>(kEngramPadTokenId);
        if (history_len > j) {
          tok = token_history[history_len - 1u - j];
        }
        acc = acc * mult + (static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 1ULL);
        acc ^= (acc >> 29);
      }
      out_row_ids.push_back(acc % num_embeddings);
    }
  }
}

// ============================================================================
// Distributed Vocab-Sharded LM Head: 16 bytes/rank AllGather -> Exact Global Argmax & LSE!
// ============================================================================

struct alignas(16) LocalLogitSummary {
  int32_t best_token;
  float best_logit;
  float local_lse;
  uint32_t _pad;
};
static_assert(sizeof(LocalLogitSummary) == 16, "LocalLogitSummary must be 16 bytes");

DistributedLogitResult distributed_lm_head_argmax_lse(
    const float* hidden_norm,
    const uint16_t* lm_head_bf16,
    uint32_t vocab_local,
    uint32_t vocab_start,
    uint32_t H,
    rdma::IRdmaTransport& transport) {
  float best_val = -std::numeric_limits<float>::infinity();
  int32_t best_tok = static_cast<int32_t>(vocab_start);
  std::vector<float> logits(vocab_local);

  for (uint32_t v = 0; v < vocab_local; ++v) {
    const uint16_t* w = lm_head_bf16 + size_t(v) * H;
    float dot = 0.0f;
    for (uint32_t d = 0; d < H; ++d) {
      dot += hidden_norm[d] * quant::bf16_to_f32(w[d]);
    }
    logits[v] = dot;
    if (dot > best_val) {
      best_val = dot;
      best_tok = static_cast<int32_t>(vocab_start + v);
    }
  }

  double sum_exp = 0.0;
  for (uint32_t v = 0; v < vocab_local; ++v) {
    sum_exp += std::exp(static_cast<double>(logits[v] - best_val));
  }
  const float local_lse = best_val + static_cast<float>(std::log(std::max(sum_exp, 1e-30)));

  LocalLogitSummary local{best_tok, best_val, local_lse, 0};
  const uint32_t ws = transport.world_size();
  std::vector<LocalLogitSummary> gathered(ws);
  transport.all_gather(&local, gathered.data(), sizeof(LocalLogitSummary));

  DistributedLogitResult res{};
  res.max_logit = -std::numeric_limits<float>::infinity();
  float max_lse = -std::numeric_limits<float>::infinity();
  for (uint32_t r = 0; r < ws; ++r) {
    if (gathered[r].best_logit > res.max_logit ||
        (gathered[r].best_logit == res.max_logit && gathered[r].best_token < res.argmax_token)) {
      res.max_logit = gathered[r].best_logit;
      res.argmax_token = gathered[r].best_token;
    }
    if (gathered[r].local_lse > max_lse) max_lse = gathered[r].local_lse;
  }
  double global_exp = 0.0;
  for (uint32_t r = 0; r < ws; ++r) {
    global_exp += std::exp(static_cast<double>(gathered[r].local_lse - max_lse));
  }
  res.global_lse = max_lse + static_cast<float>(std::log(std::max(global_exp, 1e-30)));
  return res;
}

// ============================================================================
// Complete TP-Sharded DeepSeek-V4.1 Reference Model (TP=1..6 + Dual-Slice Overlap)
// ============================================================================

ReferenceTpModel::ReferenceTpModel(
    ModelConfig cfg,
    uint32_t rank,
    uint32_t world_size,
    std::shared_ptr<rdma::IRdmaTransport> transport,
    bool overlap_dual_slice)
    : cfg_(cfg),
      plan_(compute_tp_plan(rank, world_size, cfg)),
      transport_(std::move(transport)),
      overlap_dual_slice_(overlap_dual_slice) {}

void ReferenceTpModel::init_deterministic_weights(uint64_t seed) {
  SplitMix64 rng(seed);
  const uint32_t H = cfg_.hidden_size;
  const uint32_t V = cfg_.vocab_size;

  // Helper: generate full [M, K] float matrix deterministically, then quantize & slice!
  auto gen_mat = [&](uint32_t M, uint32_t K, float scale) {
    std::vector<float> a(size_t(M) * K);
    for (auto& v : a) v = rng.next_uniform(-scale, scale);
    return a;
  };

  auto quant_mxfp8_row_slice = [&](const std::vector<float>& full, uint32_t M_full, uint32_t K,
                                   uint32_t r0, uint32_t r_cnt,
                                   std::vector<uint8_t>& out_q, std::vector<uint8_t>& out_s) {
    // Quantize FULL matrix first so TP=1 and TP=6 share IDENTICAL block scales!
    const uint32_t kb = (K + 31u) / 32u;
    const uint32_t mb = (M_full + 31u) / 32u;
    std::vector<uint8_t> fq(size_t(M_full) * K);
    std::vector<uint8_t> fs(size_t(mb) * kb);
    quant::quantize_mxfp8_32x32(full.data(), M_full, K, fq.data(), fs.data());
    out_q.assign(fq.begin() + size_t(r0) * K, fq.begin() + size_t(r0 + r_cnt) * K);
    const uint32_t rb0 = r0 / 32u;
    const uint32_t rb_cnt = (r_cnt + 31u) / 32u;
    out_s.assign(fs.begin() + size_t(rb0) * kb, fs.begin() + size_t(rb0 + rb_cnt) * kb);
  };

  auto quant_mxfp8_col_slice = [&](const std::vector<float>& full, uint32_t M, uint32_t K_full,
                                   uint32_t c0, uint32_t c_cnt,
                                   std::vector<uint8_t>& out_q, std::vector<uint8_t>& out_s) {
    const uint32_t kb_full = (K_full + 31u) / 32u;
    const uint32_t mb = (M + 31u) / 32u;
    std::vector<uint8_t> fq(size_t(M) * K_full);
    std::vector<uint8_t> fs(size_t(mb) * kb_full);
    quant::quantize_mxfp8_32x32(full.data(), M, K_full, fq.data(), fs.data());

    out_q.resize(size_t(M) * c_cnt);
    for (uint32_t r = 0; r < M; ++r) {
      std::memcpy(out_q.data() + size_t(r) * c_cnt, fq.data() + size_t(r) * K_full + c0, c_cnt);
    }
    const uint32_t cb0 = c0 / 32u;
    const uint32_t cb_cnt = (c_cnt + 31u) / 32u;
    out_s.resize(size_t(mb) * cb_cnt);
    for (uint32_t rb = 0; rb < mb; ++rb) {
      std::memcpy(out_s.data() + size_t(rb) * cb_cnt, fs.data() + size_t(rb) * kb_full + cb0, cb_cnt);
    }
  };

  // Embeddings & Final norm & Vocab-sharded LM head
  auto emb_f = gen_mat(V, H, 0.25f);
  embed_bf16_.resize(size_t(V) * H);
  for (size_t i = 0; i < emb_f.size(); ++i) embed_bf16_[i] = quant::f32_to_bf16(emb_f[i]);

  final_norm_.resize(H);
  for (uint32_t i = 0; i < H; ++i) final_norm_[i] = rng.next_uniform(0.8f, 1.2f);

  auto lm_f = gen_mat(V, H, 0.2f);
  lm_head_bf16_.resize(size_t(plan_.vocab_count) * H);
  for (uint32_t v = 0; v < plan_.vocab_count; ++v) {
    for (uint32_t d = 0; d < H; ++d) {
      lm_head_bf16_[size_t(v) * H + d] = quant::f32_to_bf16(lm_f[size_t(plan_.vocab_start + v) * H + d]);
    }
  }

  layers_.resize(cfg_.num_hidden_layers);
  const uint32_t hc_out = 2u * cfg_.hc_mult + cfg_.hc_mult * cfg_.hc_mult;

  for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
    auto& lw = layers_[l];
    lw.hc_attn_fn = gen_mat(hc_out, cfg_.hc_mult * H, 0.05f);
    lw.hc_attn_base = gen_mat(hc_out, 1, 0.1f);
    lw.hc_attn_scale = {0.1f, 0.1f, 0.1f};
    lw.hc_ffn_fn = gen_mat(hc_out, cfg_.hc_mult * H, 0.05f);
    lw.hc_ffn_base = gen_mat(hc_out, 1, 0.1f);
    lw.hc_ffn_scale = {0.1f, 0.1f, 0.1f};

    lw.attn_norm.resize(H);
    lw.ffn_norm.resize(H);
    for (uint32_t i = 0; i < H; ++i) {
      lw.attn_norm[i] = rng.next_uniform(0.9f, 1.1f);
      lw.ffn_norm[i] = rng.next_uniform(0.9f, 1.1f);
    }

    // Attention weights
    auto wqa = gen_mat(cfg_.q_lora_rank, H, 0.15f);
    quant_mxfp8_row_slice(wqa, cfg_.q_lora_rank, H, 0, cfg_.q_lora_rank, lw.wq_a_q, lw.wq_a_s);

    lw.q_norm.resize(cfg_.q_lora_rank);
    for (auto& v : lw.q_norm) v = rng.next_uniform(0.9f, 1.1f);

    const uint32_t all_q_dim = cfg_.num_attention_heads * cfg_.head_dim;
    auto wqb = gen_mat(all_q_dim, cfg_.q_lora_rank, 0.12f);
    quant_mxfp8_row_slice(wqb, all_q_dim, cfg_.q_lora_rank,
                          plan_.head_start * cfg_.head_dim, plan_.head_count * cfg_.head_dim,
                          lw.wq_b_q, lw.wq_b_s);

    auto wkv = gen_mat(cfg_.head_dim, H, 0.15f);
    quant_mxfp8_row_slice(wkv, cfg_.head_dim, H, 0, cfg_.head_dim, lw.wkv_q, lw.wkv_s);

    lw.kv_norm.resize(cfg_.head_dim);
    for (auto& v : lw.kv_norm) v = rng.next_uniform(0.9f, 1.1f);

    // Output projection: w_o = wo_b @ wo_a where wo_a is dense along head_dim per head for clean exact TP=1..6 parity!
    auto woa = gen_mat(cfg_.o_lora_rank, all_q_dim, 0.1f);
    quant_mxfp8_col_slice(woa, cfg_.o_lora_rank, all_q_dim,
                          plan_.head_start * cfg_.head_dim, plan_.head_count * cfg_.head_dim,
                          lw.wo_a_q, lw.wo_a_s);

    auto wob = gen_mat(H, cfg_.o_lora_rank, 0.1f);
    quant_mxfp8_row_slice(wob, H, cfg_.o_lora_rank, 0, H, lw.wo_b_q, lw.wo_b_s);

    auto sinks = gen_mat(cfg_.num_attention_heads, 1, 0.2f);
    lw.attn_sink.assign(sinks.begin() + plan_.head_start,
                        sinks.begin() + plan_.head_start + plan_.head_count);

    // Router
    auto r_f = gen_mat(cfg_.n_routed_experts, H, 0.2f);
    lw.router_bf16.resize(r_f.size());
    for (size_t i = 0; i < r_f.size(); ++i) lw.router_bf16[i] = quant::f32_to_bf16(r_f[i]);
    lw.router_bias = gen_mat(cfg_.n_routed_experts, 1, 0.05f);

    // Routed Experts MXFP4 (sharded cleanly along moe_intermediate_size in 32-elem blocks!)
    const uint32_t E = cfg_.n_routed_experts;
    const uint32_t I_full = cfg_.moe_intermediate_size;
    const uint32_t I_loc = plan_.moe_inter_count;
    const uint32_t I_off = plan_.moe_inter_start;

    lw.exp_w1_q.resize(size_t(E) * I_loc * (H / 2u));
    lw.exp_w1_s.resize(size_t(E) * I_loc * (H / 32u));
    lw.exp_w3_q.resize(size_t(E) * I_loc * (H / 2u));
    lw.exp_w3_s.resize(size_t(E) * I_loc * (H / 32u));
    lw.exp_w2_q.resize(size_t(E) * H * (I_loc / 2u));
    lw.exp_w2_s.resize(size_t(E) * H * (I_loc / 32u));

    std::vector<uint8_t> tmp_q1(size_t(I_full) * (H / 2u));
    std::vector<uint8_t> tmp_s1(size_t(I_full) * (H / 32u));
    std::vector<uint8_t> tmp_q2(size_t(H) * (I_full / 2u));
    std::vector<uint8_t> tmp_s2(size_t(H) * (I_full / 32u));

    for (uint32_t e = 0; e < E; ++e) {
      auto e1 = gen_mat(I_full, H, 0.15f);
      quant::quantize_mxfp4_1x32(e1.data(), I_full, H, tmp_q1.data(), tmp_s1.data());
      std::memcpy(lw.exp_w1_q.data() + size_t(e) * I_loc * (H / 2u),
                  tmp_q1.data() + size_t(I_off) * (H / 2u), size_t(I_loc) * (H / 2u));
      std::memcpy(lw.exp_w1_s.data() + size_t(e) * I_loc * (H / 32u),
                  tmp_s1.data() + size_t(I_off) * (H / 32u), size_t(I_loc) * (H / 32u));

      auto e3 = gen_mat(I_full, H, 0.15f);
      quant::quantize_mxfp4_1x32(e3.data(), I_full, H, tmp_q1.data(), tmp_s1.data());
      std::memcpy(lw.exp_w3_q.data() + size_t(e) * I_loc * (H / 2u),
                  tmp_q1.data() + size_t(I_off) * (H / 2u), size_t(I_loc) * (H / 2u));
      std::memcpy(lw.exp_w3_s.data() + size_t(e) * I_loc * (H / 32u),
                  tmp_s1.data() + size_t(I_off) * (H / 32u), size_t(I_loc) * (H / 32u));

      auto e2 = gen_mat(H, I_full, 0.15f);
      quant::quantize_mxfp4_1x32(e2.data(), H, I_full, tmp_q2.data(), tmp_s2.data());
      for (uint32_t h = 0; h < H; ++h) {
        std::memcpy(lw.exp_w2_q.data() + (size_t(e) * H + h) * (I_loc / 2u),
                    tmp_q2.data() + size_t(h) * (I_full / 2u) + (I_off / 2u), I_loc / 2u);
        std::memcpy(lw.exp_w2_s.data() + (size_t(e) * H + h) * (I_loc / 32u),
                    tmp_s2.data() + size_t(h) * (I_full / 32u) + (I_off / 32u), I_loc / 32u);
      }
    }

    // Shared expert MXFP8 (sharded along moe_intermediate_size)
    auto sh1 = gen_mat(I_full, H, 0.15f);
    quant_mxfp8_row_slice(sh1, I_full, H, I_off, I_loc, lw.sh_w1_q, lw.sh_w1_s);
    auto sh3 = gen_mat(I_full, H, 0.15f);
    quant_mxfp8_row_slice(sh3, I_full, H, I_off, I_loc, lw.sh_w3_q, lw.sh_w3_s);
    auto sh2 = gen_mat(H, I_full, 0.15f);
    quant_mxfp8_col_slice(sh2, H, I_full, I_off, I_loc, lw.sh_w2_q, lw.sh_w2_s);
  }
}

void ReferenceTpModel::collective_all_sum_hidden(
    const std::vector<float>& local_fp32,
    uint32_t S,
    std::vector<float>& out_fp32) {
  const uint32_t H = cfg_.hidden_size;
  out_fp32.resize(size_t(S) * H);

  if (!overlap_dual_slice_ || transport_->world_size() <= 1) {
    std::vector<uint16_t> send_bf16(size_t(S) * H);
    std::vector<uint16_t> recv_bf16(size_t(S) * H);
    for (size_t i = 0; i < send_bf16.size(); ++i) send_bf16[i] = quant::f32_to_bf16(local_fp32[i]);
    transport_->all_sum(send_bf16.data(), recv_bf16.data(), send_bf16.size(), rdma::DType::BF16);
    for (size_t i = 0; i < recv_bf16.size(); ++i) out_fp32[i] = quant::bf16_to_f32(recv_bf16[i]);
    return;
  }

  // Dual-Slice Pipelined Overlap: exchange slice 0 [0..H/2) and slice 1 [H/2..H) separately
  const uint32_t s0_off = plan_.slice0_hidden_start;
  const uint32_t s0_cnt = plan_.slice0_hidden_count;
  const uint32_t s1_off = plan_.slice1_hidden_start;
  const uint32_t s1_cnt = plan_.slice1_hidden_count;

  std::vector<uint16_t> send0(size_t(S) * s0_cnt), recv0(size_t(S) * s0_cnt);
  std::vector<uint16_t> send1(size_t(S) * s1_cnt), recv1(size_t(S) * s1_cnt);

  for (uint32_t s = 0; s < S; ++s) {
    for (uint32_t d = 0; d < s0_cnt; ++d)
      send0[size_t(s) * s0_cnt + d] = quant::f32_to_bf16(local_fp32[size_t(s) * H + s0_off + d]);
  }
  transport_->all_sum(send0.data(), recv0.data(), send0.size(), rdma::DType::BF16);

  for (uint32_t s = 0; s < S; ++s) {
    for (uint32_t d = 0; d < s1_cnt; ++d)
      send1[size_t(s) * s1_cnt + d] = quant::f32_to_bf16(local_fp32[size_t(s) * H + s1_off + d]);
  }
  transport_->all_sum(send1.data(), recv1.data(), send1.size(), rdma::DType::BF16);

  for (uint32_t s = 0; s < S; ++s) {
    for (uint32_t d = 0; d < s0_cnt; ++d)
      out_fp32[size_t(s) * H + s0_off + d] = quant::bf16_to_f32(recv0[size_t(s) * s0_cnt + d]);
    for (uint32_t d = 0; d < s1_cnt; ++d)
      out_fp32[size_t(s) * H + s1_off + d] = quant::bf16_to_f32(recv1[size_t(s) * s1_cnt + d]);
  }
}

std::vector<DistributedLogitResult> ReferenceTpModel::forward_batched(
    const std::vector<int32_t>& token_ids,
    const std::vector<uint32_t>& slot_ids,
    std::vector<SlotKvStateRef>& slot_caches,
    std::vector<float>* out_last_hidden) {
  const uint32_t S = static_cast<uint32_t>(token_ids.size());
  const uint32_t H = cfg_.hidden_size;
  const uint32_t hc = cfg_.hc_mult;
  const uint32_t D = cfg_.head_dim;
  const uint32_t rope_d = cfg_.qk_rope_head_dim;
  const uint32_t h_loc = plan_.head_count;
  const uint32_t I_loc = plan_.moe_inter_count;
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

  // Initialize 4-stream mHC state: [S, hc_mult, H]
  std::vector<float> streams(size_t(S) * hc * H, 0.0f);
  std::vector<float> streams_next(size_t(S) * hc * H, 0.0f);

  // Record starting seq_pos per row BEFORE appending KV
  std::vector<uint32_t> row_pos(S, 0);
  std::vector<uint32_t> slot_seen(slot_caches.size(), 0);
  for (uint32_t s = 0; s < S; ++s) {
    const uint32_t sid = slot_ids[s];
    row_pos[s] = slot_caches[sid].seq_len + slot_seen[sid];
    ++slot_seen[sid];

    const uint32_t tid = static_cast<uint32_t>(std::clamp<int32_t>(token_ids[s], 0, static_cast<int32_t>(cfg_.vocab_size - 1)));
    const uint16_t* emb = embed_bf16_.data() + size_t(tid) * H;
    for (uint32_t r = 0; r < hc; ++r) {
      float* dst = streams.data() + (size_t(s) * hc + r) * H;
      for (uint32_t d = 0; d < H; ++d) dst[d] = quant::bf16_to_f32(emb[d]);
    }
  }

  std::vector<float> x_norm(size_t(S) * H);
  std::vector<MhcMixOut> mixes(S);
  std::vector<float> qa(size_t(S) * cfg_.q_lora_rank);
  std::vector<float> q_all(size_t(S) * h_loc * D);
  std::vector<float> kv_new(size_t(S) * D);
  std::vector<float> attn_out(size_t(S) * h_loc * D);
  std::vector<float> oa_local(size_t(S) * cfg_.o_lora_rank);
  std::vector<float> oa_global(size_t(S) * cfg_.o_lora_rank);
  std::vector<float> ob_full(size_t(S) * H);

  // Exact DeepSeek-V4.1 incoming pre_mix chaining (model.py lines 2073-2083, 2116):
  // Layer 0 starts with pre_mix = [1, 0, 0, 0]. Each sublayer collapses with incoming pre_mix
  // and computes the NEXT sublayer's pre_mix!
  std::vector<std::array<float, kHcMult>> cur_pre(S);
  for (uint32_t s = 0; s < S; ++s) {
    cur_pre[s].fill(0.0f);
    cur_pre[s][0] = 1.0f;
  }

  for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
    const auto& lw = layers_[l];
    const bool use_yarn = (l >= cfg_.local_layer_count);
    const float rope_theta = use_yarn ? cfg_.compress_rope_theta : cfg_.rope_theta;
    const float rope_factor = use_yarn ? kYarnFactor : 1.0f;

    // 1. mHC Collapse with incoming pre_mix + Attn RMSNorm, and compute attn_hc mixes
    for (uint32_t s = 0; s < S; ++s) {
      mhc_collapse_with_pre(
          streams.data() + size_t(s) * hc * H,
          cur_pre[s].data(), lw.attn_norm.data(), H, hc, cfg_.rms_norm_eps,
          x_norm.data() + size_t(s) * H);
      mhc_compute_mixes(
          streams.data() + size_t(s) * hc * H,
          lw.hc_attn_fn.data(), lw.hc_attn_base.data(), lw.hc_attn_scale.data(),
          H, hc, cfg_.hc_sinkhorn_iters, cfg_.hc_eps, mixes[s]);
    }

    // 2. Q_a -> Q_norm -> Q_b (sharded heads) + KV -> KV_norm -> RoPE
    mxfp8_linear_batched(x_norm.data(), lw.wq_a_q.data(), lw.wq_a_s.data(),
                         qa.data(), S, cfg_.q_lora_rank, H);
    for (uint32_t s = 0; s < S; ++s) {
      rms_norm(qa.data() + size_t(s) * cfg_.q_lora_rank, lw.q_norm.data(),
               qa.data() + size_t(s) * cfg_.q_lora_rank, cfg_.q_lora_rank, cfg_.rms_norm_eps);
    }
    mxfp8_linear_batched(qa.data(), lw.wq_b_q.data(), lw.wq_b_s.data(),
                         q_all.data(), S, h_loc * D, cfg_.q_lora_rank);

    mxfp8_linear_batched(x_norm.data(), lw.wkv_q.data(), lw.wkv_s.data(),
                         kv_new.data(), S, D, H);
    for (uint32_t s = 0; s < S; ++s) {
      float* kv = kv_new.data() + size_t(s) * D;
      rms_norm(kv, lw.kv_norm.data(), kv, D, cfg_.rms_norm_eps);
      apply_yarn_rope(kv + (D - rope_d), rope_d, row_pos[s], rope_theta, false, rope_factor);
      // Append to slot's KV cache
      auto& kvc = slot_caches[slot_ids[s]].kv_cache[l];
      kvc.insert(kvc.end(), kv, kv + D);
    }

    // 3. Apply RoPE to local Q heads + Sparse MLA decode + exact inverse RoPE
    for (uint32_t s = 0; s < S; ++s) {
      const auto& kvc = slot_caches[slot_ids[s]].kv_cache[l];
      const uint32_t kv_len = row_pos[s] + 1u;  // Causal mask up to this row's own position!
      const uint32_t win_start = (kv_len > cfg_.sliding_window) ? (kv_len - cfg_.sliding_window) : 0u;
      const uint32_t win_len = kv_len - win_start;
      const float* kv_base = kvc.data() + size_t(win_start) * D;

      for (uint32_t h = 0; h < h_loc; ++h) {
        float* qh = q_all.data() + (size_t(s) * h_loc + h) * D;
        float* oh = attn_out.data() + (size_t(s) * h_loc + h) * D;
        apply_yarn_rope(qh + (D - rope_d), rope_d, row_pos[s], rope_theta, false, rope_factor);
        sparse_mla_decode_head(qh, kv_base, win_len, D, attn_scale, lw.attn_sink[h], oh);
        apply_yarn_rope(oh + (D - rope_d), rope_d, row_pos[s], rope_theta, true, rope_factor);
      }
    }

    // 4. Low-rank output projection: oa_local -> RDMA all_sum -> wo_b!
    mxfp8_linear_batched(attn_out.data(), lw.wo_a_q.data(), lw.wo_a_s.data(),
                         oa_local.data(), S, cfg_.o_lora_rank, h_loc * D);
    if (transport_->world_size() > 1) {
      transport_->all_sum(oa_local.data(), oa_global.data(), oa_local.size(), rdma::DType::FP32);
    } else {
      oa_global = oa_local;
    }
    mxfp8_linear_batched(oa_global.data(), lw.wo_b_q.data(), lw.wo_b_s.data(),
                         ob_full.data(), S, H, cfg_.o_lora_rank);

    // 5. mHC Expand (Attention residual) + advance cur_pre = attn_hc.pre!
    for (uint32_t s = 0; s < S; ++s) {
      mhc_expand(streams.data() + size_t(s) * hc * H, ob_full.data() + size_t(s) * H,
                 mixes[s], H, hc, streams_next.data() + size_t(s) * hc * H);
      cur_pre[s] = mixes[s].pre;
    }
    streams.swap(streams_next);

    // 6. mHC Collapse with attn_hc.pre + FFN RMSNorm, and compute ffn_hc mixes
    for (uint32_t s = 0; s < S; ++s) {
      mhc_collapse_with_pre(
          streams.data() + size_t(s) * hc * H,
          cur_pre[s].data(), lw.ffn_norm.data(), H, hc, cfg_.rms_norm_eps,
          x_norm.data() + size_t(s) * H);
      mhc_compute_mixes(
          streams.data() + size_t(s) * hc * H,
          lw.hc_ffn_fn.data(), lw.hc_ffn_base.data(), lw.hc_ffn_scale.data(),
          H, hc, cfg_.hc_sinkhorn_iters, cfg_.hc_eps, mixes[s]);
    }

    // 7. MoE Router + MOE_DEDUP (read each unique expert ONCE across all S batched rows!)
    std::vector<MoeRouteRow> routes;
    std::vector<MoeDedupEntry> dedup;
    moe_route_and_dedup(x_norm.data(), lw.router_bf16.data(), lw.router_bias.data(),
                        S, H, cfg_.n_routed_experts, cfg_.num_experts_per_tok,
                        cfg_.norm_topk_prob, cfg_.routed_scaling_factor, routes, dedup);

    std::vector<float> moe_local(size_t(S) * H, 0.0f);

    // Shared expert (MXFP8, sharded along I_loc)
    std::vector<float> sh_g(size_t(S) * I_loc), sh_u(size_t(S) * I_loc), sh_act(size_t(S) * I_loc);
    mxfp8_linear_batched(x_norm.data(), lw.sh_w1_q.data(), lw.sh_w1_s.data(), sh_g.data(), S, I_loc, H);
    mxfp8_linear_batched(x_norm.data(), lw.sh_w3_q.data(), lw.sh_w3_s.data(), sh_u.data(), S, I_loc, H);
    for (size_t i = 0; i < sh_act.size(); ++i) {
      sh_act[i] = clamped_swiglu(sh_g[i], sh_u[i], cfg_.swiglu_limit);
    }
    mxfp8_linear_batched(sh_act.data(), lw.sh_w2_q.data(), lw.sh_w2_s.data(), moe_local.data(), S, H, I_loc);

    // Routed experts via MOE_DEDUP (each unique active expert processes all its hit rows together!)
    std::vector<float> x_hits, g_hits, u_hits, a_hits, y_hits;
    for (const auto& de : dedup) {
      const uint32_t nh = de.num_hits;
      const uint32_t e = de.expert_id;
      x_hits.resize(size_t(nh) * H);
      for (uint32_t hi = 0; hi < nh; ++hi) {
        std::memcpy(x_hits.data() + size_t(hi) * H,
                    x_norm.data() + size_t(de.rows[hi]) * H, H * sizeof(float));
      }
      g_hits.resize(size_t(nh) * I_loc);
      u_hits.resize(size_t(nh) * I_loc);
      a_hits.resize(size_t(nh) * I_loc);
      y_hits.resize(size_t(nh) * H);

      mxfp4_linear_batched(
          x_hits.data(),
          lw.exp_w1_q.data() + size_t(e) * I_loc * (H / 2u),
          lw.exp_w1_s.data() + size_t(e) * I_loc * (H / 32u),
          g_hits.data(), nh, I_loc, H);
      mxfp4_linear_batched(
          x_hits.data(),
          lw.exp_w3_q.data() + size_t(e) * I_loc * (H / 2u),
          lw.exp_w3_s.data() + size_t(e) * I_loc * (H / 32u),
          u_hits.data(), nh, I_loc, H);
      for (size_t i = 0; i < a_hits.size(); ++i) {
        a_hits[i] = clamped_swiglu(g_hits[i], u_hits[i], cfg_.swiglu_limit);
      }
      mxfp4_linear_batched(
          a_hits.data(),
          lw.exp_w2_q.data() + size_t(e) * H * (I_loc / 2u),
          lw.exp_w2_s.data() + size_t(e) * H * (I_loc / 32u),
          y_hits.data(), nh, H, I_loc);

      for (uint32_t hi = 0; hi < nh; ++hi) {
        const uint32_t row_s = de.rows[hi];
        const float w = de.weights[hi];
        float* dst = moe_local.data() + size_t(row_s) * H;
        const float* src = y_hits.data() + size_t(hi) * H;
        for (uint32_t d = 0; d < H; ++d) dst[d] += w * src[d];
      }
    }

    // 8. MoE All-Sum (Single batched collective or Dual-Slice Pipelined Overlap!)
    std::vector<float> moe_global;
    collective_all_sum_hidden(moe_local, S, moe_global);

    // 9. mHC Expand (FFN residual) + advance cur_pre = ffn_hc.pre!
    for (uint32_t s = 0; s < S; ++s) {
      mhc_expand(streams.data() + size_t(s) * hc * H, moe_global.data() + size_t(s) * H,
                 mixes[s], H, hc, streams_next.data() + size_t(s) * hc * H);
      cur_pre[s] = mixes[s].pre;
    }
    streams.swap(streams_next);
  }

  // Advance seq_len for each touched slot
  for (size_t sid = 0; sid < slot_seen.size(); ++sid) {
    slot_caches[sid].seq_len += slot_seen[sid];
  }

  // Final collapse using last layer's ffn_hc.pre -> RMSNorm -> Distributed Vocab-Sharded LM Head
  // (matches model.py line 2116: h = mx.sum(h * pre_mix[..., None], axis=-2); h = self.norm(h))
  std::vector<DistributedLogitResult> results(S);
  if (out_last_hidden) out_last_hidden->resize(size_t(S) * H);

  std::vector<float> h_norm(H);
  for (uint32_t s = 0; s < S; ++s) {
    mhc_collapse_with_pre(
        streams.data() + size_t(s) * hc * H,
        cur_pre[s].data(), final_norm_.data(), H, hc, cfg_.rms_norm_eps,
        h_norm.data());
    if (out_last_hidden) {
      std::memcpy(out_last_hidden->data() + size_t(s) * H, h_norm.data(), H * sizeof(float));
    }
    results[s] = distributed_lm_head_argmax_lse(
        h_norm.data(), lm_head_bf16_.data(),
        plan_.vocab_count, plan_.vocab_start, H, *transport_);
  }

  return results;
}

}  // namespace ref
}  // namespace dsv41
