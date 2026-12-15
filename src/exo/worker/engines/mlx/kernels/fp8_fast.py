"""Bundled custom Apple Silicon Metal kernels for EXO's high-speed MLX engine.

Provides:
1. FastFP8Linear: compact 32x32 uint8 UE8M0 scales (32x less scale bandwidth than
   row-replicated MLX mxfp8 scales) with:
   - _fp8_s1_kernel: S=1 decode GEMV using 16-byte uint4 coalesced loads (1.84x faster).
   - _fp8_sn_kernel: S=2..8 speculative-verify / short-chunk GEMM using 8-byte uint2 loads (1.64x faster).
   - Native mx.quantized_matmul fallback for long prefill (S > 8) or unaligned K.
2. bf16_head_logits: 4-row coalesced BF16 -> exact FP32 lm_head GEMV/GEMM.
3. fake_quant_fp8_fast: single-launch SIMD FP8 E4M3 block-32 fake quantization.
4. clamped_swiglu_fast: single-launch fused clamped SwiGLU activation.
5. hc_collapse_fast / hc_expand_fast: fused HyperConnection stream collapse & expand.
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

_FP8_HELPER_HEADER = r"""
inline float fp8_e4m3_to_float(uint8_t bits) {
    uint32_t sign = (uint32_t)(bits & 0x80u) << 24;
    uint32_t exp  = (uint32_t)((bits >> 3) & 0x0Fu);
    uint32_t man  = (uint32_t)(bits & 0x07u);
    if (exp == 0u) {
        if (man == 0u) return as_type<float>(sign);
        float val = ldexp((float)man, -9);
        return (sign != 0u) ? -val : val;
    }
    if (exp == 15u && man == 7u) return 0.0f;
    uint32_t f32 = sign | ((exp + 120u) << 23) | (man << 20);
    return as_type<float>(f32);
}

inline float e8m0_scale(uint8_t s) {
    return as_type<float>((uint32_t)s << 23);
}
"""

_FP8_S1_BODY = r"""
    uint32_t N  = shape[0];
    uint32_t K  = shape[1];
    uint32_t rs = shape[2];
    uint32_t Kb = K >> 5;

    uint32_t tg_idx = threadgroup_position_in_grid.x;
    uint32_t simd_g = thread_position_in_threadgroup.x >> 5;
    uint32_t lane   = thread_position_in_threadgroup.x & 31u;

    uint32_t row = (tg_idx << 2) + simd_g;
    if (row >= N) return;

    uint32_t row_blk = row >> rs;
    size_t sbase = (size_t)row_blk * Kb;
    size_t wbase = (size_t)row * (K >> 2);
    uint32_t nvec = K >> 4;

    float acc = 0.0f;
    for (uint32_t v = lane; v < nvec; v += 32u) {
        size_t woff = wbase + ((size_t)v << 2);
        uint32_t w0 = w_u32[woff + 0];
        uint32_t w1 = w_u32[woff + 1];
        uint32_t w2 = w_u32[woff + 2];
        uint32_t w3 = w_u32[woff + 3];
        uint32_t k0 = v << 4;
        float sc = e8m0_scale(s_u8[sbase + (k0 >> 5)]);

        float sub = 0.0f;
        uint32_t words[4] = {w0, w1, w2, w3};
        #pragma unroll
        for (uint32_t wi = 0; wi < 4; ++wi) {
            uint32_t ww = words[wi];
            uint32_t kb = k0 + (wi << 2);
            sub += fp8_e4m3_to_float((uint8_t)(ww & 0xFFu))         * (float)x[kb + 0];
            sub += fp8_e4m3_to_float((uint8_t)((ww >> 8) & 0xFFu))  * (float)x[kb + 1];
            sub += fp8_e4m3_to_float((uint8_t)((ww >> 16) & 0xFFu)) * (float)x[kb + 2];
            sub += fp8_e4m3_to_float((uint8_t)((ww >> 24) & 0xFFu)) * (float)x[kb + 3];
        }
        acc += sub * sc;
    }

    float total = simd_sum(acc);
    if (lane == 0u) {
        out[row] = (T)total;
    }
"""

_FP8_SN_BODY = r"""
    uint32_t N  = shape[0];
    uint32_t K  = shape[1];
    uint32_t S  = shape[2];
    uint32_t rs = shape[3];
    uint32_t Kb = K >> 5;

    uint32_t tg_idx = threadgroup_position_in_grid.x;
    uint32_t simd_g = thread_position_in_threadgroup.x >> 5;
    uint32_t lane   = thread_position_in_threadgroup.x & 31u;

    uint32_t row = (tg_idx << 2) + simd_g;
    if (row >= N) return;

    uint32_t row_blk = row >> rs;
    size_t sbase = (size_t)row_blk * Kb;
    size_t wbase = (size_t)row * (K >> 2);
    uint32_t nvec = K >> 3;

    float acc[8];
    #pragma unroll
    for (uint32_t si = 0; si < 8; ++si) acc[si] = 0.0f;

    for (uint32_t v = lane; v < nvec; v += 32u) {
        size_t woff = wbase + ((size_t)v << 1);
        uint32_t px = w_u32[woff + 0];
        uint32_t py = w_u32[woff + 1];
        uint32_t k0 = v << 3;
        float sc = e8m0_scale(s_u8[sbase + (k0 >> 5)]);

        float wv[8];
        wv[0] = fp8_e4m3_to_float((uint8_t)(px & 0xFFu))         * sc;
        wv[1] = fp8_e4m3_to_float((uint8_t)((px >> 8) & 0xFFu))  * sc;
        wv[2] = fp8_e4m3_to_float((uint8_t)((px >> 16) & 0xFFu)) * sc;
        wv[3] = fp8_e4m3_to_float((uint8_t)((px >> 24) & 0xFFu)) * sc;
        wv[4] = fp8_e4m3_to_float((uint8_t)(py & 0xFFu))         * sc;
        wv[5] = fp8_e4m3_to_float((uint8_t)((py >> 8) & 0xFFu))  * sc;
        wv[6] = fp8_e4m3_to_float((uint8_t)((py >> 16) & 0xFFu)) * sc;
        wv[7] = fp8_e4m3_to_float((uint8_t)((py >> 24) & 0xFFu)) * sc;

        for (uint32_t si = 0; si < S; ++si) {
            size_t xoff = (size_t)si * K + k0;
            acc[si] += wv[0] * (float)x[xoff + 0] + wv[1] * (float)x[xoff + 1]
                     + wv[2] * (float)x[xoff + 2] + wv[3] * (float)x[xoff + 3]
                     + wv[4] * (float)x[xoff + 4] + wv[5] * (float)x[xoff + 5]
                     + wv[6] * (float)x[xoff + 6] + wv[7] * (float)x[xoff + 7];
        }
    }

    for (uint32_t si = 0; si < S; ++si) {
        float total = simd_sum(acc[si]);
        if (lane == 0u) {
            out[(size_t)si * N + row] = (T)total;
        }
    }
"""

_BF16_HEAD_S1_BODY = r"""
    uint32_t V = shape[0];
    uint32_t K = shape[1];

    uint32_t tg_idx = threadgroup_position_in_grid.x;
    uint32_t simd_g = thread_position_in_threadgroup.x >> 5;
    uint32_t lane   = thread_position_in_threadgroup.x & 31u;

    uint32_t row = (tg_idx << 2) + simd_g;
    if (row >= V) return;

    size_t wbase = (size_t)row * K;
    float acc = 0.0f;
    for (uint32_t k = lane * 4u; k + 3u < K; k += 128u) {
        acc += (float)w_bf16[wbase + k + 0] * (float)x[k + 0]
             + (float)w_bf16[wbase + k + 1] * (float)x[k + 1]
             + (float)w_bf16[wbase + k + 2] * (float)x[k + 2]
             + (float)w_bf16[wbase + k + 3] * (float)x[k + 3];
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        out[row] = total;
    }
"""

_FAKE_QUANT_FP8_BODY = r"""
    uint32_t total_blocks = shape[0];
    uint32_t blk = threadgroup_position_in_grid.x * 4u + (thread_position_in_threadgroup.x >> 5);
    uint32_t lane = thread_position_in_threadgroup.x & 31u;
    if (blk >= total_blocks) return;

    size_t idx = (size_t)blk * 32u + lane;
    float v = (float)x[idx];
    float amax = max(simd_max(fabs(v)), 1e-4f);
    float s = amax * (1.0f / 448.0f);
    uint32_t bits = as_type<uint32_t>(s);
    uint32_t ceil_bits = (bits + 0x007FFFFFu) & 0xFF800000u;
    float scale = as_type<float>(ceil_bits);
    float inv_scale = 1.0f / scale;

    float q = clamp(v * inv_scale, -448.0f, 448.0f);
    float aq = fabs(q);
    float rq;
    if (aq == 0.0f) {
        rq = 0.0f;
    } else if (aq < ldexp(1.0f, -6)) {
        rq = rint(aq * 512.0f) / 512.0f;
    } else {
        int e;
        float m = frexp(aq, e);
        float qm = rint(m * 16.0f) / 16.0f;
        rq = ldexp(qm, e);
    }
    rq = (q < 0.0f) ? -rq : rq;
    out[idx] = (T)(rq * scale);
"""

_CLAMPED_SWIGLU_BODY = r"""
    uint32_t n = shape[0];
    uint32_t i = thread_position_in_grid.x;
    if (i >= n) return;
    float lim = limit_arr[0];
    float g = (float)gate[i];
    float u = (float)up[i];
    if (lim > 0.0f) {
        g = min(g, lim);
        u = clamp(u, -lim, lim);
    }
    float sig = 1.0f / (1.0f + exp(-g));
    out[i] = (T)(g * sig * u);
"""

_HC_COLLAPSE_BODY = r"""
    uint32_t tokens = shape[0];
    uint32_t H = shape[1];
    uint32_t M = shape[2];
    uint32_t idx = thread_position_in_grid.x;
    uint32_t total = tokens * H;
    if (idx >= total) return;
    uint32_t tok = idx / H;
    uint32_t col = idx - tok * H;
    float acc = 0.0f;
    size_t mbase = (size_t)tok * M;
    size_t sbase = (size_t)tok * M * H + col;
    for (uint32_t m = 0; m < M; ++m) {
        acc += (float)streams[sbase + (size_t)m * H] * mix[mbase + m];
    }
    out[idx] = (T)acc;
"""

_HC_EXPAND_BODY = r"""
    uint32_t tokens = shape[0];
    uint32_t H = shape[1];
    uint32_t M = shape[2];
    uint32_t idx = thread_position_in_grid.x;
    uint32_t total = tokens * M * H;
    if (idx >= total) return;
    uint32_t col = idx % H;
    uint32_t tm = idx / H;
    uint32_t m = tm % M;
    uint32_t tok = tm / M;

    size_t cbase = (size_t)tok * M * M;
    size_t sbase = (size_t)tok * M * H + col;
    float acc = 0.0f;
    for (uint32_t k = 0; k < M; ++k) {
        acc += (float)streams[sbase + (size_t)k * H] * comb[cbase + (size_t)k * M + m];
    }
    float bv = post[(size_t)tok * M + m] * (float)branch[(size_t)tok * H + col];
    out[idx] = (T)(acc + bv);
"""

_MHC_MIXES_SINKHORN_BODY = r"""
    uint32_t tok = thread_position_in_grid.x;
    uint32_t tokens = params[0];
    uint32_t iters = params[1];
    if (tok >= tokens) return;

    const float eps = eps_buf[0];
    const float s0 = scale[0];
    const float s1 = scale[1];
    const float s2 = scale[2];
    const size_t m_base = (size_t)tok * 24u;
    const size_t p_base = (size_t)tok * 4u;
    const size_t c_base = (size_t)tok * 16u;

    for (uint32_t i = 0u; i < 4u; ++i) {
        float v_pre = mix[m_base + i] * s0 + base[i];
        pre_out[p_base + i] = (1.0f / (1.0f + exp(-v_pre))) + eps;
        float v_post = mix[m_base + 4u + i] * s1 + base[4u + i];
        post_out[p_base + i] = 2.0f / (1.0f + exp(-v_post));
    }

    float mat[16];
    for (uint32_t r = 0u; r < 4u; ++r) {
        float row_max = -INFINITY;
        float rv[4];
        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t k = 8u + r * 4u + c;
            float v = mix[m_base + k] * s2 + base[k];
            rv[c] = v;
            row_max = fmax(row_max, v);
        }
        float denom = 0.0f;
        for (uint32_t c = 0u; c < 4u; ++c) {
            float e = exp(rv[c] - row_max);
            mat[r * 4u + c] = e;
            denom += e;
        }
        float inv = 1.0f / denom;
        for (uint32_t c = 0u; c < 4u; ++c) {
            mat[r * 4u + c] = mat[r * 4u + c] * inv + eps;
        }
    }

    // Exact DeepSeek-V4.1 Sinkhorn order: columns first, then rows & cols (iters - 1) times.
    uint32_t half_steps = (iters > 0u) ? (2u * iters - 1u) : 0u;
    for (uint32_t step = 0u; step < half_steps; ++step) {
        bool do_rows = (step & 1u) == 1u;
        for (uint32_t a = 0u; a < 4u; ++a) {
            float s = 0.0f;
            for (uint32_t b = 0u; b < 4u; ++b) {
                s += do_rows ? mat[a * 4u + b] : mat[b * 4u + a];
            }
            float inv_d = 1.0f / (s + eps);
            for (uint32_t b = 0u; b < 4u; ++b) {
                uint32_t idx = do_rows ? (a * 4u + b) : (b * 4u + a);
                mat[idx] *= inv_d;
            }
        }
    }

    for (uint32_t i = 0u; i < 16u; ++i) {
        comb_out[c_base + i] = mat[i];
    }
"""

_HC_COLLAPSE_RMSNORM_BODY = r"""
    uint32_t tg_id = threadgroup_position_in_grid.x;
    uint32_t tid = thread_position_in_threadgroup.x;
    uint32_t simd_lane = thread_index_in_simdgroup;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t tokens = shape[0];
    uint32_t H = shape[1];
    uint32_t M = shape[2];
    if (tg_id >= tokens) return;

    size_t s_base = (size_t)tg_id * M * H;
    size_t m_base = (size_t)tg_id * M;
    float mv0 = mix[m_base + 0u];
    float mv1 = (M > 1u) ? mix[m_base + 1u] : 0.0f;
    float mv2 = (M > 2u) ? mix[m_base + 2u] : 0.0f;
    float mv3 = (M > 3u) ? mix[m_base + 3u] : 0.0f;

    float cached[32];
    uint32_t n_cached = 0u;
    float sum_sq = 0.0f;
    for (uint32_t h = tid; h < H; h += 256u) {
        float acc = mv0 * (float)streams[s_base + h];
        if (M > 1u) acc += mv1 * (float)streams[s_base + (size_t)H + h];
        if (M > 2u) acc += mv2 * (float)streams[s_base + (size_t)2u * H + h];
        if (M > 3u) acc += mv3 * (float)streams[s_base + (size_t)3u * H + h];
        for (uint32_t m = 4u; m < M; ++m) {
            acc += mix[m_base + m] * (float)streams[s_base + (size_t)m * H + h];
        }
        float vf = (float)((T)acc);
        sum_sq += vf * vf;
        if (n_cached < 32u) {
            cached[n_cached] = vf;
        }
        n_cached++;
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float tg_sq[8];
    if (simd_lane == 0u) tg_sq[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u) {
        float v = (simd_lane < 8u) ? tg_sq[simd_lane] : 0.0f;
        v = simd_sum(v);
        if (simd_lane == 0u) tg_sq[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt(tg_sq[0] / (float)H + eps_buf[0]);

    size_t out_base = (size_t)tg_id * H;
    uint32_t ci = 0u;
    for (uint32_t h = tid; h < H; h += 256u) {
        float vf;
        if (ci < 32u) {
            vf = cached[ci];
        } else {
            float acc = 0.0f;
            for (uint32_t m = 0u; m < M; ++m) {
                acc += mix[m_base + m] * (float)streams[s_base + (size_t)m * H + h];
            }
            vf = (float)((T)acc);
        }
        out[out_base + h] = (T)(vf * inv_rms * (float)weight[h]);
        ci++;
    }
"""

_ROUTER_BF16_SCORE_BODY = r"""
    uint32_t tg_id = threadgroup_position_in_grid.x;
    uint32_t simd_id = simdgroup_index_in_threadgroup;
    uint32_t simd_lane = thread_index_in_simdgroup;
    uint32_t S = params[0];
    uint32_t E = params[1];
    uint32_t H = params[2];
    uint32_t mode = params[3];

    uint32_t e = tg_id * 8u + simd_id;
    if (e >= E) return;

    size_t w_off = (size_t)e * H;
    float inv_temp = fparams[0];
    float b_val = bias[e];

    float acc[8];
    for (uint32_t s = 0u; s < 8u; ++s) acc[s] = 0.0f;

    uint32_t h4 = H >> 2u;
    for (uint32_t i = simd_lane; i < h4; i += 32u) {
        uint32_t k = i << 2u;
        float w0 = (float)w[w_off + k];
        float w1 = (float)w[w_off + k + 1u];
        float w2 = (float)w[w_off + k + 2u];
        float w3 = (float)w[w_off + k + 3u];
        for (uint32_t s = 0u; s < S; ++s) {
            size_t x_off = (size_t)s * H + k;
            acc[s] += (float)x[x_off]      * w0
                    + (float)x[x_off + 1u] * w1
                    + (float)x[x_off + 2u] * w2
                    + (float)x[x_off + 3u] * w3;
        }
    }
    for (uint32_t k = (h4 << 2u) + simd_lane; k < H; k += 32u) {
        float wv = (float)w[w_off + k];
        for (uint32_t s = 0u; s < S; ++s) {
            acc[s] += (float)x[(size_t)s * H + k] * wv;
        }
    }

    for (uint32_t s = 0u; s < S; ++s) {
        float sum = simd_sum(acc[s]);
        if (simd_lane == 0u) {
            float logit = sum * inv_temp;
            float sc;
            if (mode == 1u) {
                sc = 1.0f / (1.0f + exp(-logit));
            } else {
                float sp = (logit > 20.0f) ? logit : ((logit < -20.0f) ? exp(logit) : log(1.0f + exp(logit)));
                sc = sqrt(sp);
            }
            size_t out_idx = (size_t)s * E + e;
            scores_out[out_idx] = sc;
            biased_out[out_idx] = sc + b_val;
        }
    }
"""

_ROUTER_TOPK_NORM_BODY = r"""
    uint32_t s = threadgroup_position_in_grid.x;
    uint32_t lane = thread_index_in_simdgroup;
    uint32_t S = params[0];
    uint32_t E = params[1];
    uint32_t K = params[2];
    uint32_t norm_prob = params[3];
    if (s >= S) return;

    float route_scale = fparams[0];
    size_t base = (size_t)s * E;

    uint32_t chosen_idx[16];
    float chosen_sc[16];
    float w_sum = 0.0f;

    for (uint32_t ki = 0u; ki < K; ++ki) {
        float best_v = -INFINITY;
        uint32_t best_e = 0xFFFFFFFFu;
        for (uint32_t e = lane; e < E; e += 32u) {
            bool used = false;
            for (uint32_t p = 0u; p < ki; ++p) {
                if (chosen_idx[p] == e) { used = true; break; }
            }
            if (used) continue;
            float bv = biased[base + e];
            if (bv > best_v || (bv == best_v && e < best_e)) {
                best_v = bv;
                best_e = e;
            }
        }
        float g_max = simd_max(best_v);
        uint32_t cand_e = (best_v == g_max) ? best_e : 0xFFFFFFFFu;
        uint32_t win_e = simd_min(cand_e);
        chosen_idx[ki] = win_e;
        float sc = scores[base + win_e];
        chosen_sc[ki] = sc;
        w_sum += sc;
    }

    if (lane == 0u) {
        float denom = (norm_prob != 0u && K > 1u) ? (w_sum + 1e-20f) : 1.0f;
        float inv_denom = route_scale / denom;
        size_t out_base = (size_t)s * K;
        for (uint32_t ki = 0u; ki < K; ++ki) {
            idx_out[out_base + ki] = chosen_idx[ki];
            w_out[out_base + ki] = chosen_sc[ki] * inv_denom;
        }
    }
"""

_MOE_WEIGHTED_SUM_SHARED_BODY = r"""
    uint32_t idx = thread_position_in_grid.x;
    uint32_t S = shape[0];
    uint32_t K = shape[1];
    uint32_t H = shape[2];
    uint32_t total = S * H;
    if (idx >= total) return;
    uint32_t s = idx / H;
    uint32_t h = idx % H;
    size_t r_base = (size_t)s * K * H + h;
    size_t w_base = (size_t)s * K;
    float acc = (float)shared_out[idx];
    for (uint32_t k = 0u; k < K; ++k) {
        acc += (float)routed[r_base + (size_t)k * H] * weights[w_base + k];
    }
    out[idx] = (T)acc;
"""


@lru_cache(maxsize=1)
def _fp8_s1_kernel():
    return mx.fast.metal_kernel(
        name="exo_fp8_s1_gemv",
        input_names=["x", "w_u32", "s_u8", "shape"],
        output_names=["out"],
        header=_FP8_HELPER_HEADER,
        source=_FP8_S1_BODY,
    )


@lru_cache(maxsize=1)
def _fp8_sn_kernel():
    return mx.fast.metal_kernel(
        name="exo_fp8_sn_gemm",
        input_names=["x", "w_u32", "s_u8", "shape"],
        output_names=["out"],
        header=_FP8_HELPER_HEADER,
        source=_FP8_SN_BODY,
    )


@lru_cache(maxsize=1)
def _bf16_head_s1_kernel():
    return mx.fast.metal_kernel(
        name="exo_bf16_head_s1_fp32",
        input_names=["x", "w_bf16", "shape"],
        output_names=["out"],
        source=_BF16_HEAD_S1_BODY,
    )


@lru_cache(maxsize=1)
def _fake_quant_fp8_kernel():
    return mx.fast.metal_kernel(
        name="exo_fake_quant_fp8_b32",
        input_names=["x", "shape"],
        output_names=["out"],
        source=_FAKE_QUANT_FP8_BODY,
    )


@lru_cache(maxsize=1)
def _clamped_swiglu_kernel():
    return mx.fast.metal_kernel(
        name="exo_clamped_swiglu",
        input_names=["up", "gate", "limit_arr", "shape"],
        output_names=["out"],
        source=_CLAMPED_SWIGLU_BODY,
    )


@lru_cache(maxsize=1)
def _hc_collapse_kernel():
    return mx.fast.metal_kernel(
        name="exo_hc_collapse",
        input_names=["streams", "mix", "shape"],
        output_names=["out"],
        source=_HC_COLLAPSE_BODY,
    )


@lru_cache(maxsize=1)
def _hc_expand_kernel():
    return mx.fast.metal_kernel(
        name="exo_hc_expand",
        input_names=["streams", "branch", "post", "comb", "shape"],
        output_names=["out"],
        source=_HC_EXPAND_BODY,
    )


@lru_cache(maxsize=1)
def _mhc_mixes_sinkhorn_kernel():
    return mx.fast.metal_kernel(
        name="exo_mhc_mixes_sinkhorn",
        input_names=["mix", "scale", "base", "eps_buf", "params"],
        output_names=["pre_out", "post_out", "comb_out"],
        source=_MHC_MIXES_SINKHORN_BODY,
    )


@lru_cache(maxsize=1)
def _hc_collapse_rmsnorm_kernel():
    return mx.fast.metal_kernel(
        name="exo_hc_collapse_rmsnorm",
        input_names=["streams", "mix", "weight", "eps_buf", "shape"],
        output_names=["out"],
        source=_HC_COLLAPSE_RMSNORM_BODY,
    )


@lru_cache(maxsize=1)
def _router_bf16_score_kernel():
    return mx.fast.metal_kernel(
        name="exo_router_bf16_score",
        input_names=["x", "w", "bias", "fparams", "params"],
        output_names=["scores_out", "biased_out"],
        source=_ROUTER_BF16_SCORE_BODY,
    )


@lru_cache(maxsize=1)
def _router_topk_norm_kernel():
    return mx.fast.metal_kernel(
        name="exo_router_topk_norm",
        input_names=["scores", "biased", "fparams", "params"],
        output_names=["idx_out", "w_out"],
        source=_ROUTER_TOPK_NORM_BODY,
    )


@lru_cache(maxsize=1)
def _moe_weighted_sum_shared_kernel():
    return mx.fast.metal_kernel(
        name="exo_moe_weighted_sum_shared",
        input_names=["routed", "weights", "shared_out", "shape"],
        output_names=["out"],
        source=_MOE_WEIGHTED_SUM_SHARED_BODY,
    )


@lru_cache(maxsize=256)
def _u32_buf(*vals: int) -> mx.array:
    return mx.array(vals, dtype=mx.uint32)


@lru_cache(maxsize=64)
def _f32_buf(*vals: float) -> mx.array:
    return mx.array(vals, dtype=mx.float32)


def _gpu_kernels_enabled() -> bool:
    if os.environ.get("EXO_FAST_KERNELS", "1") == "0":
        return False
    return mx.default_device().type == mx.DeviceType.gpu


class FastFP8Linear(nn.Module):
    """Drop-in fast FP8 (MXFP8 32x32 or 1x32 block-scaled) Linear layer for Apple Silicon Metal.

    Stores:
      - weight: uint32 [N, K//4] (exact packed E4M3 payload; zero view overhead)
      - scales: uint8 [ceil(N/32), K/32] (compact 32x32) OR [N, K/32] (per-row 1x32)
    """

    def __init__(
        self,
        weight_u32: mx.array,
        scales_u8: mx.array,
        bias: mx.array | None = None,
    ):
        super().__init__()
        if weight_u32.dtype == mx.uint8:
            n_rows = int(weight_u32.shape[0])
            weight_u32 = weight_u32.view(mx.uint32).reshape(n_rows, -1)
        self.weight = weight_u32
        self.scales = scales_u8
        self.bias = bias
        self._out_features = int(weight_u32.shape[0])
        self._in_features = int(weight_u32.shape[1]) * 4
        self._row_shift = 5 if int(scales_u8.shape[0]) != self._out_features else 0

    @classmethod
    def from_quantized_linear(cls, layer: nn.QuantizedLinear) -> FastFP8Linear:
        """Convert an MLX mxfp8 QuantizedLinear into FastFP8Linear (compacting uniform 32x32 scales)."""
        w_u32 = layer.weight
        n_rows = int(w_u32.shape[0])
        s = layer.scales
        s_out = s
        if int(s.shape[0]) == n_rows and n_rows >= 32 and (n_rows % 32) == 0:
            s_blk = s.reshape(n_rows // 32, 32, -1)
            if bool(mx.all(s_blk == s_blk[:, :1, :]).item()):
                s_out = s[::32, :]
        bias = getattr(layer, "bias", None)
        return cls(w_u32, s_out, bias=bias)

    from_quantized = from_quantized_linear

    @classmethod
    def from_switch_slice(
        cls,
        weight_u32: mx.array,
        scales_u8: mx.array,
        *,
        group_idx: int,
        col_start: int,
        col_end: int,
    ) -> FastFP8Linear:
        """Extract one [N, col_end - col_start] FastFP8Linear from a SwitchLinear's group."""
        w_g = weight_u32[group_idx, :, col_start // 4 : col_end // 4]
        n_rows = int(w_g.shape[0])
        s_g = scales_u8[group_idx, :, col_start // 32 : col_end // 32]
        if int(s_g.shape[0]) == n_rows and n_rows >= 32 and (n_rows % 32) == 0:
            s_blk = s_g.reshape(n_rows // 32, 32, -1)
            if bool(mx.all(s_blk == s_blk[:, :1, :]).item()):
                s_g = s_g[::32, :]
        return cls(w_g, s_g)

    def slice_rows(self, row_start: int, row_end: int) -> FastFP8Linear:
        """Slice output rows [row_start:row_end]."""
        w = self.weight[row_start:row_end, :]
        if self._row_shift == 5:
            assert row_start % 32 == 0, f"row_start={row_start} must be 32-aligned"
            s = self.scales[row_start // 32 : (row_end + 31) // 32, :]
        else:
            s = self.scales[row_start:row_end, :]
        b = self.bias[row_start:row_end] if self.bias is not None else None
        return FastFP8Linear(w, s, bias=b)

    def slice_cols(self, col_start: int, col_end: int) -> FastFP8Linear:
        """Slice input columns [col_start:col_end] (must align to 32)."""
        assert col_start % 32 == 0 and col_end % 32 == 0
        w = self.weight[:, col_start // 4 : col_end // 4]
        s = self.scales[:, col_start // 32 : col_end // 32]
        return FastFP8Linear(w, s, bias=self.bias)

    @classmethod
    def concat_rows(cls, layers: list[FastFP8Linear]) -> FastFP8Linear:
        """Vertically fuse multiple FastFP8Linear layers sharing the same input X."""
        w = mx.concatenate([l.weight for l in layers], axis=0)
        if all(l._row_shift == 5 for l in layers) and all(
            l._out_features % 32 == 0 for l in layers[:-1]
        ):
            s = mx.concatenate([l.scales for l in layers], axis=0)
        else:
            full_s = [
                mx.repeat(l.scales, 32, axis=0)[: l._out_features, :]
                if l._row_shift == 5
                else l.scales
                for l in layers
            ]
            s = mx.concatenate(full_s, axis=0)
        b = (
            mx.concatenate([l.bias for l in layers if l.bias is not None], axis=0)
            if all(l.bias is not None for l in layers)
            else None
        )
        return cls(w, s, bias=b)

    def _quantized_matmul_fallback(self, x: mx.array) -> mx.array:
        n_rows = self._out_features
        if self._row_shift == 5:
            s_full = mx.repeat(self.scales, 32, axis=0)[:n_rows, :]
        else:
            s_full = self.scales
        out = mx.quantized_matmul(
            x,
            self.weight,
            scales=s_full,
            transpose=True,
            group_size=32,
            bits=8,
            mode="mxfp8",
        )
        if self.bias is not None:
            out = out + self.bias
        return out

    def __call__(self, x: mx.array) -> mx.array:
        n_rows = self._out_features
        k_dim = self._in_features
        orig_shape = x.shape
        tokens = int(x.size // k_dim)

        if (
            not _gpu_kernels_enabled()
            or tokens == 0
            or tokens > 8
            or (k_dim & 31) != 0
            or x.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        ):
            return self._quantized_matmul_fallback(x)

        x_2d = x.reshape(tokens, k_dim)
        num_tg = (n_rows + 3) >> 2
        if tokens == 1:
            shape_arr = _u32_buf(n_rows, k_dim, self._row_shift)
            out = _fp8_s1_kernel()(
                inputs=[x_2d.reshape(k_dim), self.weight, self.scales, shape_arr],
                template=[("T", x.dtype)],
                grid=(num_tg * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, n_rows)],
                output_dtypes=[x.dtype],
            )[0]
        else:
            shape_arr = _u32_buf(n_rows, k_dim, tokens, self._row_shift)
            out = _fp8_sn_kernel()(
                inputs=[x_2d, self.weight, self.scales, shape_arr],
                template=[("T", x.dtype)],
                grid=(num_tg * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(tokens, n_rows)],
                output_dtypes=[x.dtype],
            )[0]

        out = out.reshape(*orig_shape[:-1], n_rows)
        if self.bias is not None:
            out = out + self.bias
        return out


def bf16_head_logits(x: mx.array, w_bf16: mx.array) -> mx.array:
    """Compute exact FP32 logits from a BF16 lm_head weight shard [V_local, H]."""
    v_rows = int(w_bf16.shape[0])
    k_dim = int(w_bf16.shape[1])
    orig_shape = x.shape
    tokens = int(x.size // k_dim)

    if (
        _gpu_kernels_enabled()
        and tokens == 1
        and (k_dim & 3) == 0
        and w_bf16.dtype == mx.bfloat16
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
    ):
        num_tg = (v_rows + 3) >> 2
        shape_arr = _u32_buf(v_rows, k_dim)
        out = _bf16_head_s1_kernel()(
            inputs=[x.reshape(k_dim), w_bf16, shape_arr],
            template=[("T", x.dtype)],
            grid=(num_tg * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, v_rows)],
            output_dtypes=[mx.float32],
        )[0]
        return out.reshape(*orig_shape[:-1], v_rows)

    return (x.astype(w_bf16.dtype) @ w_bf16.T).astype(mx.float32)


def fake_quant_fp8_fast(x: mx.array, block_size: int = 32) -> mx.array | None:
    """Single-launch SIMD Metal fake-quant E4M3 (block_size=32); returns None if fallback needed."""
    if (
        block_size != 32
        or not _gpu_kernels_enabled()
        or x.size == 0
        or (x.shape[-1] & 31) != 0
        or x.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return None
    total_blocks = int(x.size // 32)
    num_tg = (total_blocks + 3) >> 2
    shape_arr = _u32_buf(total_blocks)
    out = _fake_quant_fp8_kernel()(
        inputs=[x.reshape(-1), shape_arr],
        template=[("T", x.dtype)],
        grid=(num_tg * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(int(x.size),)],
        output_dtypes=[x.dtype],
    )[0]
    return out.reshape(x.shape)


def clamped_swiglu_fast(up: mx.array, gate: mx.array, limit: float) -> mx.array | None:
    """Single-launch fused clamped SwiGLU; returns None if fallback needed."""
    if (
        not _gpu_kernels_enabled()
        or up.size == 0
        or up.dtype != gate.dtype
        or up.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return None
    n = int(up.size)
    shape_arr = _u32_buf(n)
    limit_arr = _f32_buf(float(limit))
    out = _clamped_swiglu_kernel()(
        inputs=[up.reshape(-1), gate.reshape(-1), limit_arr, shape_arr],
        template=[("T", up.dtype)],
        grid=(n, 1, 1),
        threadgroup=(min(256, n), 1, 1),
        output_shapes=[(n,)],
        output_dtypes=[up.dtype],
    )[0]
    return out.reshape(up.shape)


def hc_collapse_fast(streams: mx.array, mix: mx.array) -> mx.array | None:
    """Fused HyperConnection stream collapse [B, L, M, H] x [B, L, M] -> [B, L, H]."""
    if (
        not _gpu_kernels_enabled()
        or streams.size == 0
        or streams.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return None
    b, l, m, h = streams.shape
    tokens = b * l
    total = tokens * h
    shape_arr = _u32_buf(tokens, h, m)
    out = _hc_collapse_kernel()(
        inputs=[
            streams.reshape(-1),
            mix.astype(mx.float32).reshape(-1),
            shape_arr,
        ],
        template=[("T", streams.dtype)],
        grid=(total, 1, 1),
        threadgroup=(min(256, total), 1, 1),
        output_shapes=[(b, l, h)],
        output_dtypes=[streams.dtype],
    )[0]
    return out


def hc_expand_fast(
    streams: mx.array,
    branch: mx.array,
    post: mx.array,
    comb: mx.array,
) -> mx.array | None:
    """Fused HyperConnection stream expand + residual mix."""
    if (
        not _gpu_kernels_enabled()
        or streams.size == 0
        or streams.dtype != branch.dtype
        or streams.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return None
    b, l, m, h = streams.shape
    tokens = b * l
    total = tokens * m * h
    shape_arr = _u32_buf(tokens, h, m)
    out = _hc_expand_kernel()(
        inputs=[
            streams.reshape(-1),
            branch.reshape(-1),
            post.astype(mx.float32).reshape(-1),
            comb.astype(mx.float32).reshape(-1),
            shape_arr,
        ],
        template=[("T", streams.dtype)],
        grid=(total, 1, 1),
        threadgroup=(min(256, total), 1, 1),
        output_shapes=[(b, l, m, h)],
        output_dtypes=[streams.dtype],
    )[0]
    return out


def mhc_mixes_sinkhorn_fast(
    mix: mx.array,
    scale: mx.array,
    base: mx.array,
    hc_eps: float,
    iters: int,
) -> tuple[mx.array, mx.array, mx.array] | None:
    """Single-launch fused mHC scale+base+split+sigmoid+softmax+Sinkhorn (hc=4)."""
    if (
        not _gpu_kernels_enabled()
        or mix.size == 0
        or mix.shape[-1] != 24
        or iters < 1
    ):
        return None
    lead = mix.shape[:-1]
    tokens = int(mix.size // 24)
    params = _u32_buf(tokens, int(iters))
    eps_buf = _f32_buf(float(hc_eps))
    pre, post, comb = _mhc_mixes_sinkhorn_kernel()(
        inputs=[
            mix.astype(mx.float32).reshape(-1),
            scale.astype(mx.float32).reshape(-1),
            base.astype(mx.float32).reshape(-1),
            eps_buf,
            params,
        ],
        grid=(tokens, 1, 1),
        threadgroup=(min(64, tokens), 1, 1),
        output_shapes=[(*lead, 4), (*lead, 4), (*lead, 4, 4)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    return pre, post, comb


def hc_collapse_rmsnorm_fast(
    streams: mx.array,
    mix: mx.array,
    weight: mx.array,
    eps: float,
) -> mx.array | None:
    """Single-launch fused mHC collapse + RMSNorm [B, L, M, H] -> [B, L, H]."""
    if (
        not _gpu_kernels_enabled()
        or streams.size == 0
        or streams.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or weight.dtype != streams.dtype
    ):
        return None
    b, l, m, h = streams.shape
    tokens = b * l
    shape_arr = _u32_buf(tokens, h, m)
    eps_buf = _f32_buf(float(eps))
    out = _hc_collapse_rmsnorm_kernel()(
        inputs=[
            streams.reshape(-1),
            mix.astype(mx.float32).reshape(-1),
            weight.reshape(-1),
            eps_buf,
            shape_arr,
        ],
        template=[("T", streams.dtype)],
        grid=(tokens * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(b, l, h)],
        output_dtypes=[streams.dtype],
    )[0]
    return out


def router_bf16_topk_fast(
    x: mx.array,
    weight: mx.array,
    bias: mx.array,
    *,
    score_func: str,
    gate_temp: float,
    top_k: int,
    norm_topk_prob: bool,
    route_scale: float,
) -> tuple[mx.array, mx.array] | None:
    """Fused BF16-native MoE router GEMV + sqrtsoftplus/sigmoid + bias + Top-K + norm.

    Reads weight directly in BF16 ONCE across all S<=8 tokens (eliminating both the
    314 MB/token FP32 weight cast and S-fold redundant weight reads during DSpark
    verify), and fuses scoring + exact Top-K into 2 Metal dispatches.
    """
    if (
        not _gpu_kernels_enabled()
        or x.size == 0
        or x.ndim != 2
        or score_func not in ("sqrtsoftplus", "sigmoid")
        or top_k < 1
        or top_k > 16
        or x.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or weight.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return None
    s_dim, h_dim = int(x.shape[0]), int(x.shape[1])
    e_dim = int(weight.shape[0])
    # Register-tiled weight reuse handles S <= 8 (decode + DSpark speculative verify);
    # for larger prefill batches (S > 8), MLX's tiled BF16 GEMM wins.
    if s_dim > 8:
        return None
    mode = 1 if score_func == "sigmoid" else 0
    num_tgs = (e_dim + 7) // 8
    score_params = _u32_buf(s_dim, e_dim, h_dim, mode)
    score_fparams = _f32_buf(1.0 / float(gate_temp))
    scores, biased = _router_bf16_score_kernel()(
        inputs=[
            x.reshape(-1),
            weight.reshape(-1),
            bias.astype(mx.float32).reshape(-1),
            score_fparams,
            score_params,
        ],
        grid=(num_tgs * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(s_dim, e_dim), (s_dim, e_dim)],
        output_dtypes=[mx.float32, mx.float32],
    )
    topk_params = _u32_buf(s_dim, e_dim, int(top_k), 1 if norm_topk_prob else 0)
    topk_fparams = _f32_buf(float(route_scale))
    chosen, weights = _router_topk_norm_kernel()(
        inputs=[
            scores.reshape(-1),
            biased.reshape(-1),
            topk_fparams,
            topk_params,
        ],
        grid=(s_dim * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(s_dim, int(top_k)), (s_dim, int(top_k))],
        output_dtypes=[mx.uint32, mx.float32],
    )
    return chosen, weights


def moe_weighted_sum_add_shared_fast(
    routed: mx.array,
    weights: mx.array,
    shared_out: mx.array,
) -> mx.array | None:
    """Single-launch fused sum_k(routed[s, k, h] * weights[s, k]) + shared_out[s, h]."""
    if (
        not _gpu_kernels_enabled()
        or routed.size == 0
        or routed.ndim != 3
        or routed.dtype != shared_out.dtype
        or routed.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return None
    s_dim, k_dim, h_dim = int(routed.shape[0]), int(routed.shape[1]), int(routed.shape[2])
    total = s_dim * h_dim
    shape_arr = _u32_buf(s_dim, k_dim, h_dim)
    out = _moe_weighted_sum_shared_kernel()(
        inputs=[
            routed.reshape(-1),
            weights.astype(mx.float32).reshape(-1),
            shared_out.reshape(-1),
            shape_arr,
        ],
        template=[("T", routed.dtype)],
        grid=(total, 1, 1),
        threadgroup=(min(256, total), 1, 1),
        output_shapes=[(s_dim, h_dim)],
        output_dtypes=[routed.dtype],
    )[0]
    return out


# ============================================================================
# Mission 1B Verified Bit-Exact Fused Metal Kernels (M3 Ultra)
# ============================================================================

_ROPE_TAIL_BODY = r"""
    uint32_t row = threadgroup_position_in_grid.x;
    uint32_t tid = thread_position_in_threadgroup.x;
    uint32_t total_rows = params[0];
    uint32_t L = params[1];
    uint32_t H = params[2];
    uint32_t D = params[3];
    uint32_t rope_dim = params[4];
    int32_t offset = (int32_t)params[5];
    uint32_t inv_flag = params[6];
    if (row >= total_rows) return;

    uint32_t l_idx = (row / H) % L;
    float pos = (float)(offset + (int32_t)l_idx) * scale_buf[0];
    float dir = (inv_flag != 0u) ? -1.0f : 1.0f;
    uint32_t head_dim = D - rope_dim;
    size_t base = (size_t)row * D;

    for (uint32_t d = tid; d < head_dim; d += 128u) {
        out[base + d] = x[base + d];
    }
    uint32_t half_r = rope_dim >> 1u;
    for (uint32_t p = tid; p < half_r; p += 128u) {
        uint32_t d0 = head_dim + (p << 1u);
        float e = (float)x[base + d0];
        float o = (float)x[base + d0 + 1u];
        float theta = dir * pos * inv_freq[p];
        float s = sin(theta);
        float c = cos(theta);
        out[base + d0]      = (T)(e * c - o * s);
        out[base + d0 + 1u] = (T)(e * s + o * c);
    }
"""

_KV_NORM_ROPE_FP8_BODY = r"""
    // 1 threadgroup (512 threads = 16 simdgroups of 32) per token row (D == 512).
    // Exact sequence: RMSNorm -> BF16 cast -> trailing RoPE -> BF16 cast -> FP8 E4M3 block-32 fake quant.
    uint32_t row = threadgroup_position_in_grid.x;
    uint32_t tid = thread_position_in_threadgroup.x;
    uint32_t lane = thread_index_in_simdgroup;
    uint32_t sg = simdgroup_index_in_threadgroup;
    uint32_t total_rows = params[0];
    uint32_t L = params[1];
    uint32_t rope_dim = params[2];
    int32_t offset = (int32_t)params[3];
    if (row >= total_rows) return;

    size_t base = (size_t)row * 512u;
    float v = (float)x[base + tid];
    float sg_sq = simd_sum(v * v);

    threadgroup float tg_sq[16];
    if (lane == 0u) tg_sq[sg] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float t = (lane < 16u) ? tg_sq[lane] : 0.0f;
        t = simd_sum(t);
        if (lane == 0u) tg_sq[0] = 1.0f / sqrt(t * (1.0f / 512.0f) + fparams[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = tg_sq[0];

    // Match MLX mx.fast.rms_norm exactly: cast normalized x to T, then multiply by weight in T.
    float nv = (float)((T)((float)((T)(v * inv_rms)) * (float)weight[tid]));

    // Trailing RoPE via 1-cycle simd_shuffle_xor(1) — zero shared memory!
    uint32_t head_dim = 512u - rope_dim;
    if (tid >= head_dim) {
        uint32_t l_idx = row % L;
        uint32_t pair_idx = (tid - head_dim) >> 1u;
        float theta = ((float)(offset + (int32_t)l_idx) * fparams[1]) * inv_freq[pair_idx];
        float s = sin(theta);
        float c = cos(theta);
        float other = simd_shuffle_xor(nv, 1u);
        float rot = ((tid & 1u) != 0u) ? (other * s + nv * c) : (nv * c - other * s);
        nv = (float)((T)rot);
    }

    // Exact FP8 E4M3 block-32 fake quant (1 simdgroup == 32 elements)
    float amax = max(simd_max(fabs(nv)), 1e-4f);
    float s_raw = amax * (1.0f / 448.0f);
    uint32_t bits = as_type<uint32_t>(s_raw);
    uint32_t ceil_bits = (bits + 0x007FFFFFu) & 0xFF800000u;
    float scale = as_type<float>(ceil_bits);
    float q = clamp(nv * (1.0f / scale), -448.0f, 448.0f);
    float aq = fabs(q);
    float rq;
    if (aq == 0.0f) {
        rq = 0.0f;
    } else if (aq < ldexp(1.0f, -6)) {
        rq = rint(aq * 512.0f) / 512.0f;
    } else {
        int e;
        float m = frexp(aq, e);
        float qm = rint(m * 16.0f) / 16.0f;
        rq = ldexp(qm, e);
    }
    rq = (q < 0.0f) ? -rq : rq;
    out[base + tid] = (T)(rq * scale);
"""

_FAKE_QUANT_FP4_B32_POW2_BODY = r"""
    uint32_t total_blocks = shape[0];
    uint32_t blk = threadgroup_position_in_grid.x * 4u + (thread_position_in_threadgroup.x >> 5);
    uint32_t lane = thread_position_in_threadgroup.x & 31u;
    if (blk >= total_blocks) return;

    size_t idx = (size_t)blk * 32u + lane;
    float v = (float)x[idx];
    float amax = max(simd_max(fabs(v)), 6.0f * ldexp(1.0f, -126));
    float s = amax * (1.0f / 6.0f);
    uint32_t bits = as_type<uint32_t>(s);
    uint32_t ceil_bits = (bits + 0x007FFFFFu) & 0xFF800000u;
    float scale = as_type<float>(ceil_bits);

    float q = clamp(v / scale, -6.0f, 6.0f);
    float mag = fabs(q);
    uint32_t code = (uint32_t)(mag > 0.25f) + (uint32_t)(mag > 1.25f)
                  + (uint32_t)(mag > 2.5f)  + (uint32_t)(mag > 5.0f)
                  + (uint32_t)(mag >= 0.75f) + (uint32_t)(mag >= 1.75f)
                  + (uint32_t)(mag >= 3.5f);
    float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float val = (q < 0.0f) ? -lut[code] : lut[code];
    out[idx] = (T)(val * scale);
"""

_FAKE_QUANT_FP4_B16_E4M3_BODY = r"""
    uint32_t total_blocks = shape[0];
    uint32_t sg_global = threadgroup_position_in_grid.x * 4u + (thread_position_in_threadgroup.x >> 5);
    uint32_t lane = thread_position_in_threadgroup.x & 31u;
    uint32_t half_id = lane >> 4u;
    uint32_t blk = sg_global * 2u + half_id;
    if (blk >= total_blocks) return;

    size_t idx = (size_t)blk * 16u + (lane & 15u);
    float v = (float)x[idx];
    float am = fabs(v);
    am = max(am, simd_shuffle_xor(am, 8u));
    am = max(am, simd_shuffle_xor(am, 4u));
    am = max(am, simd_shuffle_xor(am, 2u));
    am = max(am, simd_shuffle_xor(am, 1u));
    float amax = max(am, 6.0f * ldexp(1.0f, -9));
    float s_in = clamp(amax / 6.0f, -448.0f, 448.0f);
    float scale;
    if (s_in == 0.0f) {
        scale = 0.0f;
    } else if (s_in < ldexp(1.0f, -6)) {
        scale = rint(s_in * 512.0f) / 512.0f;
    } else {
        int e;
        float m = frexp(s_in, e);
        float qm = rint(m * 16.0f) / 16.0f;
        scale = ldexp(qm, e);
    }

    float q = clamp(v / scale, -6.0f, 6.0f);
    float mag = fabs(q);
    uint32_t code = (uint32_t)(mag > 0.25f) + (uint32_t)(mag > 1.25f)
                  + (uint32_t)(mag > 2.5f)  + (uint32_t)(mag > 5.0f)
                  + (uint32_t)(mag >= 0.75f) + (uint32_t)(mag >= 1.75f)
                  + (uint32_t)(mag >= 3.5f);
    float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float val = (q < 0.0f) ? -lut[code] : lut[code];
    out[idx] = (T)(val * scale);
"""


@lru_cache(maxsize=1)
def _rope_tail_kernel():
    return mx.fast.metal_kernel(
        name="exo_rope_tail_fast",
        input_names=["x", "inv_freq", "scale_buf", "params"],
        output_names=["out"],
        source=_ROPE_TAIL_BODY,
    )


@lru_cache(maxsize=1)
def _kv_norm_rope_fp8_kernel():
    return mx.fast.metal_kernel(
        name="exo_kv_norm_rope_fp8_fast",
        input_names=["x", "weight", "inv_freq", "fparams", "params"],
        output_names=["out"],
        source=_KV_NORM_ROPE_FP8_BODY,
    )


@lru_cache(maxsize=1)
def _fake_quant_fp4_b32_pow2_kernel():
    return mx.fast.metal_kernel(
        name="exo_fake_quant_fp4_b32_pow2",
        input_names=["x", "shape"],
        output_names=["out"],
        source=_FAKE_QUANT_FP4_B32_POW2_BODY,
    )


@lru_cache(maxsize=1)
def _fake_quant_fp4_b16_e4m3_kernel():
    return mx.fast.metal_kernel(
        name="exo_fake_quant_fp4_b16_e4m3",
        input_names=["x", "shape"],
        output_names=["out"],
        source=_FAKE_QUANT_FP4_B16_E4M3_BODY,
    )


def rope_tail_fast(
    x: mx.array,
    inv_freq: mx.array,
    *,
    rope_dim: int,
    offset: int = 0,
    scale: float = 1.0,
    inverse: bool = False,
) -> mx.array | None:
    """Single-launch in-place-layout trailing RoPE for 3D [B,L,D] or 4D [B,L,H,D] tensors."""
    if (
        not _gpu_kernels_enabled()
        or x.size == 0
        or x.ndim not in (3, 4)
        or (rope_dim & 1) != 0
        or rope_dim > int(x.shape[-1])
        or x.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return None
    if x.ndim == 4:
        b, l_dim, h_dim, d_dim = (int(v) for v in x.shape)
    else:
        b, l_dim, d_dim = (int(v) for v in x.shape)
        h_dim = 1
    total_rows = b * l_dim * h_dim
    params = mx.array(
        [total_rows, l_dim, h_dim, d_dim, int(rope_dim), int(offset) & 0xFFFFFFFF, 1 if inverse else 0],
        dtype=mx.uint32,
    )
    scale_buf = _f32_buf(float(scale))
    out = _rope_tail_kernel()(
        inputs=[x.reshape(-1), inv_freq, scale_buf, params],
        template=[("T", x.dtype)],
        grid=(total_rows * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
    return out


def kv_norm_rope_fp8_fast(
    x: mx.array,
    weight: mx.array,
    inv_freq: mx.array,
    *,
    eps: float,
    rope_dim: int,
    offset: int = 0,
    scale: float = 1.0,
) -> mx.array | None:
    """Single-launch fused RMSNorm + trailing RoPE + FP8 E4M3 block-32 fake quant for D=512 KV."""
    if (
        not _gpu_kernels_enabled()
        or x.size == 0
        or x.ndim != 3
        or int(x.shape[-1]) != 512
        or (rope_dim & 31) != 0
        or rope_dim > 512
        or x.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or weight.dtype != x.dtype
    ):
        return None
    b, l_dim, _ = (int(v) for v in x.shape)
    total_rows = b * l_dim
    params = mx.array(
        [total_rows, l_dim, int(rope_dim), int(offset) & 0xFFFFFFFF],
        dtype=mx.uint32,
    )
    fparams = _f32_buf(float(eps), float(scale))
    out = _kv_norm_rope_fp8_kernel()(
        inputs=[x.reshape(-1), weight.reshape(-1), inv_freq, fparams, params],
        template=[("T", x.dtype)],
        grid=(total_rows * 512, 1, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
    return out


def fake_quant_fp4_fast(
    x: mx.array,
    *,
    block_size: int,
    e4m3_scale: bool = False,
) -> mx.array | None:
    """Single-launch bit-exact Metal FP4 E2M1 fake quant (block=32 pow2 or block=16 e4m3)."""
    if (
        not _gpu_kernels_enabled()
        or x.size == 0
        or x.dtype not in (mx.bfloat16, mx.float16, mx.float32)
    ):
        return None
    if block_size == 32 and not e4m3_scale and (int(x.shape[-1]) & 31) == 0:
        total_blocks = int(x.size // 32)
        num_tg = (total_blocks + 3) >> 2
        shape_arr = _u32_buf(total_blocks)
        out = _fake_quant_fp4_b32_pow2_kernel()(
            inputs=[x.reshape(-1), shape_arr],
            template=[("T", x.dtype)],
            grid=(num_tg * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(int(x.size),)],
            output_dtypes=[x.dtype],
        )[0]
        return out.reshape(x.shape)
    if block_size == 16 and e4m3_scale and (int(x.shape[-1]) & 15) == 0:
        total_blocks = int(x.size // 16)
        num_tg = (total_blocks + 7) >> 3
        shape_arr = _u32_buf(total_blocks)
        out = _fake_quant_fp4_b16_e4m3_kernel()(
            inputs=[x.reshape(-1), shape_arr],
            template=[("T", x.dtype)],
            grid=(num_tg * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(int(x.size),)],
            output_dtypes=[x.dtype],
        )[0]
        return out.reshape(x.shape)
    return None

