#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace dsv41 {
namespace quant {

// ============================================================================
// Exact IEEE-754 BF16 <-> FP32 Round-to-Nearest-Even (bit-exact with Metal & ARM64)
// ============================================================================

inline float bf16_to_f32(uint16_t bits) noexcept {
  uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline uint16_t f32_to_bf16(float x) noexcept {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  // Preserve NaN as quiet NaN
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  const uint32_t rounding_bias = 0x00007FFFu + lsb;
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline uint16_t bf16_add(uint16_t a, uint16_t b) noexcept {
  return f32_to_bf16(bf16_to_f32(a) + bf16_to_f32(b));
}

// ============================================================================
// Exact UE8M0 Scale Decoding (2^(e - 127)), matching DeepSeek-V4.1 MXFP4/MXFP8
// ============================================================================

inline float ue8m0_to_f32(uint8_t e) noexcept {
  if (e == 0u) return std::ldexp(1.0f, -127);
  if (e == 255u) return 0.0f;  // NaN / reserved in OCP MX spec treated safely
  const uint32_t bits = static_cast<uint32_t>(e) << 23;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline uint8_t f32_to_ue8m0_ceil(float max_abs, float max_representable) noexcept {
  if (max_abs <= 0.0f || !std::isfinite(max_abs)) return 127u;
  const float ratio = max_abs / max_representable;
  int exp_val = 0;
  float m = std::frexp(ratio, &exp_val);
  // frexp returns m in [0.5, 1.0) with ratio = m * 2^exp_val.
  // If m > 0.5, ceil(log2(ratio)) == exp_val; if m == 0.5, log2(ratio) == exp_val - 1.
  int e = (m > 0.5f) ? exp_val : (exp_val - 1);
  int biased = e + 127;
  if (biased < 1) biased = 1;
  if (biased > 254) biased = 254;
  return static_cast<uint8_t>(biased);
}

// ============================================================================
// Exact OCP MXFP4 (E2M1) 4-bit LUT: sign(1), exp(2, bias=1), mant(1)
// ============================================================================

inline constexpr std::array<float, 16> kFp4E2M1Lut = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float fp4_e2m1_to_f32(uint8_t nibble) noexcept {
  return kFp4E2M1Lut[nibble & 0x0Fu];
}

inline uint8_t f32_to_fp4_e2m1(float x) noexcept {
  const uint8_t sign = (x < 0.0f) ? 8u : 0u;
  const float a = std::fabs(x);
  // Midpoints between {0, 0.5, 1, 1.5, 2, 3, 4, 6} with round-to-even ties
  uint8_t mag = 0;
  if (a < 0.25f) mag = 0;
  else if (a <= 0.75f) mag = (a == 0.25f) ? 0 : ((a == 0.75f) ? 2 : 1);
  else if (a < 1.25f) mag = 2;
  else if (a <= 1.75f) mag = (a == 1.25f) ? 2 : ((a == 1.75f) ? 4 : 3);
  else if (a < 2.5f) mag = 4;
  else if (a <= 3.5f) mag = (a == 2.5f) ? 4 : ((a == 3.5f) ? 6 : 5);
  else if (a < 5.0f) mag = 6;
  else mag = 7;
  return static_cast<uint8_t>(sign | mag);
}

// ============================================================================
// Exact FP8 E4M3FN LUT (sign=1, exp=4 bias=7, mant=3, max=448.0, 0x7F/0xFF=NaN)
// ============================================================================

inline float decode_fp8_e4m3fn_scalar(uint8_t code) noexcept {
  const uint32_t s = (code >> 7) & 1u;
  const uint32_t e = (code >> 3) & 0x0Fu;
  const uint32_t m = code & 0x07u;
  if (e == 15u && m == 7u) return 0.0f;  // NaN mapped safely to 0
  float val = 0.0f;
  if (e == 0u) {
    val = std::ldexp(static_cast<float>(m), -9);  // m * 2^-9 (subnormal)
  } else {
    val = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
  }
  return s ? -val : val;
}

inline const std::array<float, 256>& fp8_e4m3_lut() noexcept {
  static const std::array<float, 256> lut = []() {
    std::array<float, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      t[i] = decode_fp8_e4m3fn_scalar(static_cast<uint8_t>(i));
    }
    return t;
  }();
  return lut;
}

inline float fp8_e4m3_to_f32(uint8_t code) noexcept {
  return fp8_e4m3_lut()[code];
}

inline uint8_t f32_to_fp8_e4m3(float x) noexcept {
  if (!std::isfinite(x)) return 0u;
  const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
  float a = std::fabs(x);
  if (a == 0.0f) return sign;
  if (a >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  const auto& lut = fp8_e4m3_lut();
  // Exact nearest positive code in [0..126] (0x7F is NaN)
  uint8_t best = 0;
  float best_err = a;
  for (uint8_t c = 1; c < 127; ++c) {
    const float err = std::fabs(a - lut[c]);
    if (err < best_err) {
      best_err = err;
      best = c;
    }
  }
  return static_cast<uint8_t>(sign | best);
}

// ============================================================================
// Block Fake-Quantization (1x32 FP8 for KV / CSA2, 1x32 FP4 for Indexer Q/K)
// ============================================================================

inline void fake_quant_fp8_1x32(const float* in, float* out, size_t n) noexcept {
  for (size_t base = 0; base < n; base += 32) {
    const size_t cnt = std::min<size_t>(32, n - base);
    float amax = 0.0f;
    for (size_t i = 0; i < cnt; ++i) {
      amax = std::max(amax, std::fabs(in[base + i]));
    }
    const uint8_t e = f32_to_ue8m0_ceil(amax, 448.0f);
    const float scale = ue8m0_to_f32(e);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    for (size_t i = 0; i < cnt; ++i) {
      const uint8_t q = f32_to_fp8_e4m3(in[base + i] * inv_scale);
      out[base + i] = fp8_e4m3_to_f32(q) * scale;
    }
  }
}

inline void fake_quant_fp4_1x32(const float* in, float* out, size_t n) noexcept {
  for (size_t base = 0; base < n; base += 32) {
    const size_t cnt = std::min<size_t>(32, n - base);
    float amax = 0.0f;
    for (size_t i = 0; i < cnt; ++i) {
      amax = std::max(amax, std::fabs(in[base + i]));
    }
    const uint8_t e = f32_to_ue8m0_ceil(amax, 6.0f);
    const float scale = ue8m0_to_f32(e);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    for (size_t i = 0; i < cnt; ++i) {
      const uint8_t q = f32_to_fp4_e2m1(in[base + i] * inv_scale);
      out[base + i] = fp4_e2m1_to_f32(q) * scale;
    }
  }
}

// Quantize a [M, K] matrix into DeepSeek-V4.1 MXFP8 (32x32 UE8M0) layout
inline void quantize_mxfp8_32x32(
    const float* src,
    uint32_t M,
    uint32_t K,
    uint8_t* out_q,
    uint8_t* out_scales) noexcept {
  const uint32_t kb = (K + 31u) / 32u;
  const uint32_t mb = (M + 31u) / 32u;
  for (uint32_t rblk = 0; rblk < mb; ++rblk) {
    for (uint32_t cblk = 0; cblk < kb; ++cblk) {
      float amax = 0.0f;
      for (uint32_t dr = 0; dr < 32 && rblk * 32 + dr < M; ++dr) {
        const uint32_t r = rblk * 32 + dr;
        for (uint32_t dc = 0; dc < 32 && cblk * 32 + dc < K; ++dc) {
          amax = std::max(amax, std::fabs(src[size_t(r) * K + cblk * 32 + dc]));
        }
      }
      const uint8_t e = f32_to_ue8m0_ceil(amax, 448.0f);
      out_scales[size_t(rblk) * kb + cblk] = e;
      const float inv = 1.0f / ue8m0_to_f32(e);
      for (uint32_t dr = 0; dr < 32 && rblk * 32 + dr < M; ++dr) {
        const uint32_t r = rblk * 32 + dr;
        for (uint32_t dc = 0; dc < 32 && cblk * 32 + dc < K; ++dc) {
          const uint32_t c = cblk * 32 + dc;
          out_q[size_t(r) * K + c] = f32_to_fp8_e4m3(src[size_t(r) * K + c] * inv);
        }
      }
    }
  }
}

// Quantize a [M, K] matrix into DeepSeek-V4.1 MXFP4 (1x32 UE8M0, 2 nibbles/byte) layout
inline void quantize_mxfp4_1x32(
    const float* src,
    uint32_t M,
    uint32_t K,
    uint8_t* out_packed,
    uint8_t* out_scales) noexcept {
  const uint32_t kb = K / 32u;
  for (uint32_t r = 0; r < M; ++r) {
    for (uint32_t cblk = 0; cblk < kb; ++cblk) {
      float amax = 0.0f;
      const float* row = src + size_t(r) * K + size_t(cblk) * 32u;
      for (uint32_t i = 0; i < 32; ++i) {
        amax = std::max(amax, std::fabs(row[i]));
      }
      const uint8_t e = f32_to_ue8m0_ceil(amax, 6.0f);
      out_scales[size_t(r) * kb + cblk] = e;
      const float inv = 1.0f / ue8m0_to_f32(e);
      uint8_t* dst = out_packed + size_t(r) * (K / 2u) + size_t(cblk) * 16u;
      for (uint32_t i = 0; i < 16; ++i) {
        const uint8_t lo = f32_to_fp4_e2m1(row[2 * i] * inv) & 0x0Fu;
        const uint8_t hi = f32_to_fp4_e2m1(row[2 * i + 1] * inv) & 0x0Fu;
        dst[i] = static_cast<uint8_t>(lo | (hi << 4));
      }
    }
  }
}

// ============================================================================
// Rank-Ordered Multi-Way BF16 / FP32 / Int32 Sum (ARM64 NEON + Portable C++20)
// Single cache pass over all K ranks -> 100% bit-exact rank order ((((s0+s1)+s2)+...)+s_{K-1})
// ============================================================================

inline void reduce_sum_bf16_k(
    const uint16_t* const* srcs,
    int K,
    uint16_t* __restrict out,
    size_t N) noexcept {
  if (N == 0 || K <= 0) return;
  if (K == 1) {
    if (out != srcs[0]) std::memcpy(out, srcs[0], N * sizeof(uint16_t));
    return;
  }
#if defined(__aarch64__)
  auto add8 = [](uint16x8_t a, uint16x8_t b) __attribute__((target("arch=armv8.6-a+bf16"))) -> uint16x8_t {
    float32x4_t alo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a), 16));
    float32x4_t ahi = vreinterpretq_f32_u32(vshll_high_n_u16(a, 16));
    float32x4_t blo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
    float32x4_t bhi = vreinterpretq_f32_u32(vshll_high_n_u16(b, 16));
    bfloat16x8_t rlo = vcvtq_low_bf16_f32(vaddq_f32(alo, blo));
    bfloat16x8_t r = vcvtq_high_bf16_f32(rlo, vaddq_f32(ahi, bhi));
    return vreinterpretq_u16_bf16(r);
  };
  size_t i = 0;
  for (; i + 32 <= N; i += 32) {
    uint16x8_t a0 = vld1q_u16(srcs[0] + i);
    uint16x8_t a1 = vld1q_u16(srcs[0] + i + 8);
    uint16x8_t a2 = vld1q_u16(srcs[0] + i + 16);
    uint16x8_t a3 = vld1q_u16(srcs[0] + i + 24);
    for (int r = 1; r < K; ++r) {
      a0 = add8(a0, vld1q_u16(srcs[r] + i));
      a1 = add8(a1, vld1q_u16(srcs[r] + i + 8));
      a2 = add8(a2, vld1q_u16(srcs[r] + i + 16));
      a3 = add8(a3, vld1q_u16(srcs[r] + i + 24));
    }
    vst1q_u16(out + i, a0);
    vst1q_u16(out + i + 8, a1);
    vst1q_u16(out + i + 16, a2);
    vst1q_u16(out + i + 24, a3);
  }
  for (; i + 8 <= N; i += 8) {
    uint16x8_t a = vld1q_u16(srcs[0] + i);
    for (int r = 1; r < K; ++r) a = add8(a, vld1q_u16(srcs[r] + i));
    vst1q_u16(out + i, a);
  }
  for (; i < N; ++i) {
    uint16_t acc = srcs[0][i];
    for (int r = 1; r < K; ++r) acc = bf16_add(acc, srcs[r][i]);
    out[i] = acc;
  }
#else
  for (size_t i = 0; i < N; ++i) {
    uint16_t acc = srcs[0][i];
    for (int r = 1; r < K; ++r) {
      acc = bf16_add(acc, srcs[r][i]);
    }
    out[i] = acc;
  }
#endif
}

inline void reduce_sum_f32_k(
    const float* const* srcs,
    int K,
    float* __restrict out,
    size_t N) noexcept {
  if (N == 0 || K <= 0) return;
  if (K == 1) {
    if (out != srcs[0]) std::memcpy(out, srcs[0], N * sizeof(float));
    return;
  }
#if defined(__aarch64__)
  size_t i = 0;
  for (; i + 16 <= N; i += 16) {
    float32x4_t a0 = vld1q_f32(srcs[0] + i);
    float32x4_t a1 = vld1q_f32(srcs[0] + i + 4);
    float32x4_t a2 = vld1q_f32(srcs[0] + i + 8);
    float32x4_t a3 = vld1q_f32(srcs[0] + i + 12);
    for (int r = 1; r < K; ++r) {
      a0 = vaddq_f32(a0, vld1q_f32(srcs[r] + i));
      a1 = vaddq_f32(a1, vld1q_f32(srcs[r] + i + 4));
      a2 = vaddq_f32(a2, vld1q_f32(srcs[r] + i + 8));
      a3 = vaddq_f32(a3, vld1q_f32(srcs[r] + i + 12));
    }
    vst1q_f32(out + i, a0);
    vst1q_f32(out + i + 4, a1);
    vst1q_f32(out + i + 8, a2);
    vst1q_f32(out + i + 12, a3);
  }
  for (; i + 4 <= N; i += 4) {
    float32x4_t a = vld1q_f32(srcs[0] + i);
    for (int r = 1; r < K; ++r) a = vaddq_f32(a, vld1q_f32(srcs[r] + i));
    vst1q_f32(out + i, a);
  }
  for (; i < N; ++i) {
    float acc = srcs[0][i];
    for (int r = 1; r < K; ++r) acc += srcs[r][i];
    out[i] = acc;
  }
#else
  for (size_t i = 0; i < N; ++i) {
    float acc = srcs[0][i];
    for (int r = 1; r < K; ++r) acc += srcs[r][i];
    out[i] = acc;
  }
#endif
}

}  // namespace quant
}  // namespace dsv41
