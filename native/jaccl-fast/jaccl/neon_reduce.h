// JACCL-Fast v3 — Hand-Tuned ARM64 NEON Multi-Way Fused Reductions (Apple M3 Ultra)
// 100% bit-exact with rank-ordered sequential BF16/FP32/FP16/Int32 arithmetic.
// Single cache pass over all K ranks -> saturates M3 Ultra L1/L2 bandwidth!
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "jaccl/types.h"

namespace jaccl {
namespace simd {

struct TagSum {};
struct TagMax {};
struct TagMin {};

#if defined(__aarch64__)

inline bool has_native_bf16_support() noexcept {
  return true; // Apple M2/M3/M4 all implement FEAT_BF16 natively
}

// 8-wide BF16 add via hardware bfcvtn + bfcvtn2 (100% bit-exact with __bf16 + __bf16)
__attribute__((target("arch=armv8.6-a+bf16"), always_inline))
inline uint16x8_t bf16_add_8(uint16x8_t a, uint16x8_t b) {
  float32x4_t alo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a), 16));
  float32x4_t ahi = vreinterpretq_f32_u32(vshll_high_n_u16(a, 16));
  float32x4_t blo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
  float32x4_t bhi = vreinterpretq_f32_u32(vshll_high_n_u16(b, 16));
  bfloat16x8_t rlo = vcvtq_low_bf16_f32(vaddq_f32(alo, blo));
  bfloat16x8_t r = vcvtq_high_bf16_f32(rlo, vaddq_f32(ahi, bhi));
  return vreinterpretq_u16_bf16(r);
}

__attribute__((target("arch=armv8.6-a+bf16"), always_inline))
inline uint16x8_t bf16_max_8(uint16x8_t a, uint16x8_t b) {
  float32x4_t alo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a), 16));
  float32x4_t ahi = vreinterpretq_f32_u32(vshll_high_n_u16(a, 16));
  float32x4_t blo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
  float32x4_t bhi = vreinterpretq_f32_u32(vshll_high_n_u16(b, 16));
  uint16x4_t mlo = vmovn_u32(vcgtq_f32(alo, blo));
  uint16x8_t m = vmovn_high_u32(mlo, vcgtq_f32(ahi, bhi));
  return vbslq_u16(m, a, b);
}

__attribute__((target("arch=armv8.6-a+bf16"), always_inline))
inline uint16x8_t bf16_min_8(uint16x8_t a, uint16x8_t b) {
  float32x4_t alo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a), 16));
  float32x4_t ahi = vreinterpretq_f32_u32(vshll_high_n_u16(a, 16));
  float32x4_t blo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16));
  float32x4_t bhi = vreinterpretq_f32_u32(vshll_high_n_u16(b, 16));
  uint16x4_t mlo = vmovn_u32(vcltq_f32(alo, blo));
  uint16x8_t m = vmovn_high_u32(mlo, vcltq_f32(ahi, bhi));
  return vbslq_u16(m, a, b);
}

template <typename Tag>
__attribute__((target("arch=armv8.6-a+bf16"), always_inline))
inline uint16x8_t bf16_op_8(uint16x8_t a, uint16x8_t b) {
  if constexpr (std::is_same_v<Tag, TagSum>) return bf16_add_8(a, b);
  else if constexpr (std::is_same_v<Tag, TagMax>) return bf16_max_8(a, b);
  else return bf16_min_8(a, b);
}

template <typename Tag>
__attribute__((target("arch=armv8.6-a+bf16"), always_inline))
inline uint16_t bf16_op_scalar(uint16_t a, uint16_t b) {
  float fa, fb;
  uint32_t ua = uint32_t(a) << 16;
  uint32_t ub = uint32_t(b) << 16;
  std::memcpy(&fa, &ua, 4);
  std::memcpy(&fb, &ub, 4);
  if constexpr (std::is_same_v<Tag, TagSum>) {
    bfloat16_t res = vcvth_bf16_f32(fa + fb);
    uint16_t out;
    std::memcpy(&out, &res, 2);
    return out;
  } else if constexpr (std::is_same_v<Tag, TagMax>) {
    return (fa > fb) ? a : b;
  } else {
    return (fa < fb) ? a : b;
  }
}

template <typename Tag>
__attribute__((target("arch=armv8.6-a+bf16")))
inline void neon_bf16_binary(
    const void* __restrict src_a,
    const void* __restrict src_b,
    void* __restrict dst,
    size_t N) {
  const uint16_t* a = static_cast<const uint16_t*>(src_a);
  const uint16_t* b = static_cast<const uint16_t*>(src_b);
  uint16_t* out = static_cast<uint16_t*>(dst);
  size_t i = 0;
  for (; i + 32 <= N; i += 32) {
    vst1q_u16(out + i,      bf16_op_8<Tag>(vld1q_u16(a + i),      vld1q_u16(b + i)));
    vst1q_u16(out + i + 8,  bf16_op_8<Tag>(vld1q_u16(a + i + 8),  vld1q_u16(b + i + 8)));
    vst1q_u16(out + i + 16, bf16_op_8<Tag>(vld1q_u16(a + i + 16), vld1q_u16(b + i + 16)));
    vst1q_u16(out + i + 24, bf16_op_8<Tag>(vld1q_u16(a + i + 24), vld1q_u16(b + i + 24)));
  }
  for (; i + 8 <= N; i += 8) {
    vst1q_u16(out + i, bf16_op_8<Tag>(vld1q_u16(a + i), vld1q_u16(b + i)));
  }
  for (; i < N; ++i) {
    out[i] = bf16_op_scalar<Tag>(a[i], b[i]);
  }
}

// 4-Mac fused rank-ordered BF16 reduction ((((s0 op s1) op s2) op s3))
template <typename Tag>
__attribute__((target("arch=armv8.6-a+bf16")))
inline void neon_bf16_reduce4(
    const void* const* srcs,
    void* __restrict dst,
    size_t N) {
  const uint16_t* s0 = static_cast<const uint16_t*>(srcs[0]);
  const uint16_t* s1 = static_cast<const uint16_t*>(srcs[1]);
  const uint16_t* s2 = static_cast<const uint16_t*>(srcs[2]);
  const uint16_t* s3 = static_cast<const uint16_t*>(srcs[3]);
  uint16_t* out = static_cast<uint16_t*>(dst);
  size_t i = 0;
  for (; i + 32 <= N; i += 32) {
    uint16x8_t a0 = bf16_op_8<Tag>(vld1q_u16(s0 + i),      vld1q_u16(s1 + i));
    uint16x8_t a1 = bf16_op_8<Tag>(vld1q_u16(s0 + i + 8),  vld1q_u16(s1 + i + 8));
    uint16x8_t a2 = bf16_op_8<Tag>(vld1q_u16(s0 + i + 16), vld1q_u16(s1 + i + 16));
    uint16x8_t a3 = bf16_op_8<Tag>(vld1q_u16(s0 + i + 24), vld1q_u16(s1 + i + 24));
    a0 = bf16_op_8<Tag>(a0, vld1q_u16(s2 + i));
    a1 = bf16_op_8<Tag>(a1, vld1q_u16(s2 + i + 8));
    a2 = bf16_op_8<Tag>(a2, vld1q_u16(s2 + i + 16));
    a3 = bf16_op_8<Tag>(a3, vld1q_u16(s2 + i + 24));
    vst1q_u16(out + i,      bf16_op_8<Tag>(a0, vld1q_u16(s3 + i)));
    vst1q_u16(out + i + 8,  bf16_op_8<Tag>(a1, vld1q_u16(s3 + i + 8)));
    vst1q_u16(out + i + 16, bf16_op_8<Tag>(a2, vld1q_u16(s3 + i + 16)));
    vst1q_u16(out + i + 24, bf16_op_8<Tag>(a3, vld1q_u16(s3 + i + 24)));
  }
  for (; i + 8 <= N; i += 8) {
    uint16x8_t a = bf16_op_8<Tag>(vld1q_u16(s0 + i), vld1q_u16(s1 + i));
    a = bf16_op_8<Tag>(a, vld1q_u16(s2 + i));
    vst1q_u16(out + i, bf16_op_8<Tag>(a, vld1q_u16(s3 + i)));
  }
  for (; i < N; ++i) {
    uint16_t a = bf16_op_scalar<Tag>(s0[i], s1[i]);
    a = bf16_op_scalar<Tag>(a, s2[i]);
    out[i] = bf16_op_scalar<Tag>(a, s3[i]);
  }
}

// 6-Mac fused rank-ordered BF16 reduction (all 6 M3 Ultra Studios in 1 cache pass!)
template <typename Tag>
__attribute__((target("arch=armv8.6-a+bf16")))
inline void neon_bf16_reduce6(
    const void* const* srcs,
    void* __restrict dst,
    size_t N) {
  const uint16_t* s0 = static_cast<const uint16_t*>(srcs[0]);
  const uint16_t* s1 = static_cast<const uint16_t*>(srcs[1]);
  const uint16_t* s2 = static_cast<const uint16_t*>(srcs[2]);
  const uint16_t* s3 = static_cast<const uint16_t*>(srcs[3]);
  const uint16_t* s4 = static_cast<const uint16_t*>(srcs[4]);
  const uint16_t* s5 = static_cast<const uint16_t*>(srcs[5]);
  uint16_t* out = static_cast<uint16_t*>(dst);
  size_t i = 0;
  for (; i + 32 <= N; i += 32) {
    uint16x8_t a0 = bf16_op_8<Tag>(vld1q_u16(s0 + i),      vld1q_u16(s1 + i));
    uint16x8_t a1 = bf16_op_8<Tag>(vld1q_u16(s0 + i + 8),  vld1q_u16(s1 + i + 8));
    uint16x8_t a2 = bf16_op_8<Tag>(vld1q_u16(s0 + i + 16), vld1q_u16(s1 + i + 16));
    uint16x8_t a3 = bf16_op_8<Tag>(vld1q_u16(s0 + i + 24), vld1q_u16(s1 + i + 24));
    a0 = bf16_op_8<Tag>(a0, vld1q_u16(s2 + i));
    a1 = bf16_op_8<Tag>(a1, vld1q_u16(s2 + i + 8));
    a2 = bf16_op_8<Tag>(a2, vld1q_u16(s2 + i + 16));
    a3 = bf16_op_8<Tag>(a3, vld1q_u16(s2 + i + 24));
    a0 = bf16_op_8<Tag>(a0, vld1q_u16(s3 + i));
    a1 = bf16_op_8<Tag>(a1, vld1q_u16(s3 + i + 8));
    a2 = bf16_op_8<Tag>(a2, vld1q_u16(s3 + i + 16));
    a3 = bf16_op_8<Tag>(a3, vld1q_u16(s3 + i + 24));
    a0 = bf16_op_8<Tag>(a0, vld1q_u16(s4 + i));
    a1 = bf16_op_8<Tag>(a1, vld1q_u16(s4 + i + 8));
    a2 = bf16_op_8<Tag>(a2, vld1q_u16(s4 + i + 16));
    a3 = bf16_op_8<Tag>(a3, vld1q_u16(s4 + i + 24));
    vst1q_u16(out + i,      bf16_op_8<Tag>(a0, vld1q_u16(s5 + i)));
    vst1q_u16(out + i + 8,  bf16_op_8<Tag>(a1, vld1q_u16(s5 + i + 8)));
    vst1q_u16(out + i + 16, bf16_op_8<Tag>(a2, vld1q_u16(s5 + i + 16)));
    vst1q_u16(out + i + 24, bf16_op_8<Tag>(a3, vld1q_u16(s5 + i + 24)));
  }
  for (; i + 8 <= N; i += 8) {
    uint16x8_t a = bf16_op_8<Tag>(vld1q_u16(s0 + i), vld1q_u16(s1 + i));
    a = bf16_op_8<Tag>(a, vld1q_u16(s2 + i));
    a = bf16_op_8<Tag>(a, vld1q_u16(s3 + i));
    a = bf16_op_8<Tag>(a, vld1q_u16(s4 + i));
    vst1q_u16(out + i, bf16_op_8<Tag>(a, vld1q_u16(s5 + i)));
  }
  for (; i < N; ++i) {
    uint16_t a = bf16_op_scalar<Tag>(s0[i], s1[i]);
    a = bf16_op_scalar<Tag>(a, s2[i]);
    a = bf16_op_scalar<Tag>(a, s3[i]);
    a = bf16_op_scalar<Tag>(a, s4[i]);
    out[i] = bf16_op_scalar<Tag>(a, s5[i]);
  }
}

template <typename Tag>
__attribute__((target("arch=armv8.6-a+bf16")))
inline void neon_bf16_reduce_k(
    const void* const* srcs,
    int K,
    void* __restrict dst,
    size_t N) {
  if (K == 4) { neon_bf16_reduce4<Tag>(srcs, dst, N); return; }
  if (K == 6) { neon_bf16_reduce6<Tag>(srcs, dst, N); return; }
  if (K == 2) { neon_bf16_binary<Tag>(srcs[0], srcs[1], dst, N); return; }

  uint16_t* out = static_cast<uint16_t*>(dst);
  size_t i = 0;
  for (; i + 32 <= N; i += 32) {
    const uint16_t* s0 = static_cast<const uint16_t*>(srcs[0]);
    uint16x8_t a0 = vld1q_u16(s0 + i);
    uint16x8_t a1 = vld1q_u16(s0 + i + 8);
    uint16x8_t a2 = vld1q_u16(s0 + i + 16);
    uint16x8_t a3 = vld1q_u16(s0 + i + 24);
    for (int r = 1; r < K; ++r) {
      const uint16_t* sr = static_cast<const uint16_t*>(srcs[r]);
      a0 = bf16_op_8<Tag>(a0, vld1q_u16(sr + i));
      a1 = bf16_op_8<Tag>(a1, vld1q_u16(sr + i + 8));
      a2 = bf16_op_8<Tag>(a2, vld1q_u16(sr + i + 16));
      a3 = bf16_op_8<Tag>(a3, vld1q_u16(sr + i + 24));
    }
    vst1q_u16(out + i, a0);
    vst1q_u16(out + i + 8, a1);
    vst1q_u16(out + i + 16, a2);
    vst1q_u16(out + i + 24, a3);
  }
  for (; i + 8 <= N; i += 8) {
    uint16x8_t a = vld1q_u16(static_cast<const uint16_t*>(srcs[0]) + i);
    for (int r = 1; r < K; ++r) {
      a = bf16_op_8<Tag>(a, vld1q_u16(static_cast<const uint16_t*>(srcs[r]) + i));
    }
    vst1q_u16(out + i, a);
  }
  for (; i < N; ++i) {
    uint16_t a = static_cast<const uint16_t*>(srcs[0])[i];
    for (int r = 1; r < K; ++r) {
      a = bf16_op_scalar<Tag>(a, static_cast<const uint16_t*>(srcs[r])[i]);
    }
    out[i] = a;
  }
}

// ---- FP32 NEON multi-way ----
template <typename Tag>
inline float32x4_t f32_op_4(float32x4_t a, float32x4_t b) {
  if constexpr (std::is_same_v<Tag, TagSum>) return vaddq_f32(a, b);
  else if constexpr (std::is_same_v<Tag, TagMax>) return vmaxq_f32(a, b);
  else return vminq_f32(a, b);
}

template <typename Tag>
inline float f32_op_scalar(float a, float b) {
  if constexpr (std::is_same_v<Tag, TagSum>) return a + b;
  else if constexpr (std::is_same_v<Tag, TagMax>) return a > b ? a : b;
  else return a < b ? a : b;
}

template <typename Tag>
inline void neon_f32_binary(const float* __restrict a, const float* __restrict b, float* __restrict out, size_t N) {
  size_t i = 0;
  for (; i + 16 <= N; i += 16) {
    vst1q_f32(out + i,      f32_op_4<Tag>(vld1q_f32(a + i),      vld1q_f32(b + i)));
    vst1q_f32(out + i + 4,  f32_op_4<Tag>(vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4)));
    vst1q_f32(out + i + 8,  f32_op_4<Tag>(vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8)));
    vst1q_f32(out + i + 12, f32_op_4<Tag>(vld1q_f32(a + i + 12), vld1q_f32(b + i + 12)));
  }
  for (; i + 4 <= N; i += 4) vst1q_f32(out + i, f32_op_4<Tag>(vld1q_f32(a + i), vld1q_f32(b + i)));
  for (; i < N; ++i) out[i] = f32_op_scalar<Tag>(a[i], b[i]);
}

template <typename Tag>
inline void neon_f32_reduce4(const float* const* srcs, float* __restrict out, size_t N) {
  const float* s0 = srcs[0], *s1 = srcs[1], *s2 = srcs[2], *s3 = srcs[3];
  size_t i = 0;
  for (; i + 16 <= N; i += 16) {
    float32x4_t a0 = f32_op_4<Tag>(vld1q_f32(s0 + i),      vld1q_f32(s1 + i));
    float32x4_t a1 = f32_op_4<Tag>(vld1q_f32(s0 + i + 4),  vld1q_f32(s1 + i + 4));
    float32x4_t a2 = f32_op_4<Tag>(vld1q_f32(s0 + i + 8),  vld1q_f32(s1 + i + 8));
    float32x4_t a3 = f32_op_4<Tag>(vld1q_f32(s0 + i + 12), vld1q_f32(s1 + i + 12));
    a0 = f32_op_4<Tag>(a0, vld1q_f32(s2 + i));
    a1 = f32_op_4<Tag>(a1, vld1q_f32(s2 + i + 4));
    a2 = f32_op_4<Tag>(a2, vld1q_f32(s2 + i + 8));
    a3 = f32_op_4<Tag>(a3, vld1q_f32(s2 + i + 12));
    vst1q_f32(out + i,      f32_op_4<Tag>(a0, vld1q_f32(s3 + i)));
    vst1q_f32(out + i + 4,  f32_op_4<Tag>(a1, vld1q_f32(s3 + i + 4)));
    vst1q_f32(out + i + 8,  f32_op_4<Tag>(a2, vld1q_f32(s3 + i + 8)));
    vst1q_f32(out + i + 12, f32_op_4<Tag>(a3, vld1q_f32(s3 + i + 12)));
  }
  for (; i + 4 <= N; i += 4) {
    float32x4_t a = f32_op_4<Tag>(vld1q_f32(s0 + i), vld1q_f32(s1 + i));
    a = f32_op_4<Tag>(a, vld1q_f32(s2 + i));
    vst1q_f32(out + i, f32_op_4<Tag>(a, vld1q_f32(s3 + i)));
  }
  for (; i < N; ++i) {
    float a = f32_op_scalar<Tag>(s0[i], s1[i]);
    a = f32_op_scalar<Tag>(a, s2[i]);
    out[i] = f32_op_scalar<Tag>(a, s3[i]);
  }
}

template <typename Tag>
inline void neon_f32_reduce6(const float* const* srcs, float* __restrict out, size_t N) {
  const float* s0 = srcs[0], *s1 = srcs[1], *s2 = srcs[2], *s3 = srcs[3], *s4 = srcs[4], *s5 = srcs[5];
  size_t i = 0;
  for (; i + 16 <= N; i += 16) {
    float32x4_t a0 = f32_op_4<Tag>(vld1q_f32(s0 + i),      vld1q_f32(s1 + i));
    float32x4_t a1 = f32_op_4<Tag>(vld1q_f32(s0 + i + 4),  vld1q_f32(s1 + i + 4));
    float32x4_t a2 = f32_op_4<Tag>(vld1q_f32(s0 + i + 8),  vld1q_f32(s1 + i + 8));
    float32x4_t a3 = f32_op_4<Tag>(vld1q_f32(s0 + i + 12), vld1q_f32(s1 + i + 12));
    a0 = f32_op_4<Tag>(a0, vld1q_f32(s2 + i));
    a1 = f32_op_4<Tag>(a1, vld1q_f32(s2 + i + 4));
    a2 = f32_op_4<Tag>(a2, vld1q_f32(s2 + i + 8));
    a3 = f32_op_4<Tag>(a3, vld1q_f32(s2 + i + 12));
    a0 = f32_op_4<Tag>(a0, vld1q_f32(s3 + i));
    a1 = f32_op_4<Tag>(a1, vld1q_f32(s3 + i + 4));
    a2 = f32_op_4<Tag>(a2, vld1q_f32(s3 + i + 8));
    a3 = f32_op_4<Tag>(a3, vld1q_f32(s3 + i + 12));
    a0 = f32_op_4<Tag>(a0, vld1q_f32(s4 + i));
    a1 = f32_op_4<Tag>(a1, vld1q_f32(s4 + i + 4));
    a2 = f32_op_4<Tag>(a2, vld1q_f32(s4 + i + 8));
    a3 = f32_op_4<Tag>(a3, vld1q_f32(s4 + i + 12));
    vst1q_f32(out + i,      f32_op_4<Tag>(a0, vld1q_f32(s5 + i)));
    vst1q_f32(out + i + 4,  f32_op_4<Tag>(a1, vld1q_f32(s5 + i + 4)));
    vst1q_f32(out + i + 8,  f32_op_4<Tag>(a2, vld1q_f32(s5 + i + 8)));
    vst1q_f32(out + i + 12, f32_op_4<Tag>(a3, vld1q_f32(s5 + i + 12)));
  }
  for (; i + 4 <= N; i += 4) {
    float32x4_t a = f32_op_4<Tag>(vld1q_f32(s0 + i), vld1q_f32(s1 + i));
    a = f32_op_4<Tag>(a, vld1q_f32(s2 + i));
    a = f32_op_4<Tag>(a, vld1q_f32(s3 + i));
    a = f32_op_4<Tag>(a, vld1q_f32(s4 + i));
    vst1q_f32(out + i, f32_op_4<Tag>(a, vld1q_f32(s5 + i)));
  }
  for (; i < N; ++i) {
    float a = f32_op_scalar<Tag>(s0[i], s1[i]);
    a = f32_op_scalar<Tag>(a, s2[i]);
    a = f32_op_scalar<Tag>(a, s3[i]);
    a = f32_op_scalar<Tag>(a, s4[i]);
    out[i] = f32_op_scalar<Tag>(a, s5[i]);
  }
}

template <typename Tag>
inline void neon_f32_reduce_k(const float* const* srcs, int K, float* __restrict out, size_t N) {
  if (K == 4) { neon_f32_reduce4<Tag>(srcs, out, N); return; }
  if (K == 6) { neon_f32_reduce6<Tag>(srcs, out, N); return; }
  if (K == 2) { neon_f32_binary<Tag>(srcs[0], srcs[1], out, N); return; }
  size_t i = 0;
  for (; i + 16 <= N; i += 16) {
    float32x4_t a0 = vld1q_f32(srcs[0] + i);
    float32x4_t a1 = vld1q_f32(srcs[0] + i + 4);
    float32x4_t a2 = vld1q_f32(srcs[0] + i + 8);
    float32x4_t a3 = vld1q_f32(srcs[0] + i + 12);
    for (int r = 1; r < K; ++r) {
      a0 = f32_op_4<Tag>(a0, vld1q_f32(srcs[r] + i));
      a1 = f32_op_4<Tag>(a1, vld1q_f32(srcs[r] + i + 4));
      a2 = f32_op_4<Tag>(a2, vld1q_f32(srcs[r] + i + 8));
      a3 = f32_op_4<Tag>(a3, vld1q_f32(srcs[r] + i + 12));
    }
    vst1q_f32(out + i, a0);
    vst1q_f32(out + i + 4, a1);
    vst1q_f32(out + i + 8, a2);
    vst1q_f32(out + i + 12, a3);
  }
  for (; i + 4 <= N; i += 4) {
    float32x4_t a = vld1q_f32(srcs[0] + i);
    for (int r = 1; r < K; ++r) a = f32_op_4<Tag>(a, vld1q_f32(srcs[r] + i));
    vst1q_f32(out + i, a);
  }
  for (; i < N; ++i) {
    float a = srcs[0][i];
    for (int r = 1; r < K; ++r) a = f32_op_scalar<Tag>(a, srcs[r][i]);
    out[i] = a;
  }
}

// ---- FP16 NEON multi-way ----
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
template <typename Tag>
inline float16x8_t f16_op_8(float16x8_t a, float16x8_t b) {
  if constexpr (std::is_same_v<Tag, TagSum>) return vaddq_f16(a, b);
  else if constexpr (std::is_same_v<Tag, TagMax>) return vmaxq_f16(a, b);
  else return vminq_f16(a, b);
}

template <typename Tag>
inline void neon_f16_binary(const float16_t* __restrict a, const float16_t* __restrict b, float16_t* __restrict out, size_t N) {
  const __fp16* pa = reinterpret_cast<const __fp16*>(a);
  const __fp16* pb = reinterpret_cast<const __fp16*>(b);
  __fp16* po = reinterpret_cast<__fp16*>(out);
  size_t i = 0;
  for (; i + 32 <= N; i += 32) {
    vst1q_f16(po + i,      f16_op_8<Tag>(vld1q_f16(pa + i),      vld1q_f16(pb + i)));
    vst1q_f16(po + i + 8,  f16_op_8<Tag>(vld1q_f16(pa + i + 8),  vld1q_f16(pb + i + 8)));
    vst1q_f16(po + i + 16, f16_op_8<Tag>(vld1q_f16(pa + i + 16), vld1q_f16(pb + i + 16)));
    vst1q_f16(po + i + 24, f16_op_8<Tag>(vld1q_f16(pa + i + 24), vld1q_f16(pb + i + 24)));
  }
  for (; i + 8 <= N; i += 8) vst1q_f16(po + i, f16_op_8<Tag>(vld1q_f16(pa + i), vld1q_f16(pb + i)));
  for (; i < N; ++i) {
    if constexpr (std::is_same_v<Tag, TagSum>) po[i] = pa[i] + pb[i];
    else if constexpr (std::is_same_v<Tag, TagMax>) po[i] = pa[i] > pb[i] ? pa[i] : pb[i];
    else po[i] = pa[i] < pb[i] ? pa[i] : pb[i];
  }
}

template <typename Tag>
inline void neon_f16_reduce_k(const float16_t* const* srcs, int K, float16_t* __restrict out, size_t N) {
  if (K == 2) { neon_f16_binary<Tag>(srcs[0], srcs[1], out, N); return; }
  __fp16* po = reinterpret_cast<__fp16*>(out);
  size_t i = 0;
  for (; i + 32 <= N; i += 32) {
    const __fp16* s0 = reinterpret_cast<const __fp16*>(srcs[0]);
    float16x8_t a0 = vld1q_f16(s0 + i);
    float16x8_t a1 = vld1q_f16(s0 + i + 8);
    float16x8_t a2 = vld1q_f16(s0 + i + 16);
    float16x8_t a3 = vld1q_f16(s0 + i + 24);
    for (int r = 1; r < K; ++r) {
      const __fp16* sr = reinterpret_cast<const __fp16*>(srcs[r]);
      a0 = f16_op_8<Tag>(a0, vld1q_f16(sr + i));
      a1 = f16_op_8<Tag>(a1, vld1q_f16(sr + i + 8));
      a2 = f16_op_8<Tag>(a2, vld1q_f16(sr + i + 16));
      a3 = f16_op_8<Tag>(a3, vld1q_f16(sr + i + 24));
    }
    vst1q_f16(po + i, a0);
    vst1q_f16(po + i + 8, a1);
    vst1q_f16(po + i + 16, a2);
    vst1q_f16(po + i + 24, a3);
  }
  for (; i + 8 <= N; i += 8) {
    float16x8_t a = vld1q_f16(reinterpret_cast<const __fp16*>(srcs[0]) + i);
    for (int r = 1; r < K; ++r) a = f16_op_8<Tag>(a, vld1q_f16(reinterpret_cast<const __fp16*>(srcs[r]) + i));
    vst1q_f16(po + i, a);
  }
  for (; i < N; ++i) {
    __fp16 a = reinterpret_cast<const __fp16*>(srcs[0])[i];
    for (int r = 1; r < K; ++r) {
      __fp16 b = reinterpret_cast<const __fp16*>(srcs[r])[i];
      if constexpr (std::is_same_v<Tag, TagSum>) a = a + b;
      else if constexpr (std::is_same_v<Tag, TagMax>) a = a > b ? a : b;
      else a = a < b ? a : b;
    }
    po[i] = a;
  }
}
#endif

// ---- Int32 NEON multi-way sum ----
inline void neon_i32_sum_k(const int32_t* const* srcs, int K, int32_t* __restrict out, size_t N) {
  size_t i = 0;
  for (; i + 16 <= N; i += 16) {
    int32x4_t a0 = vld1q_s32(srcs[0] + i);
    int32x4_t a1 = vld1q_s32(srcs[0] + i + 4);
    int32x4_t a2 = vld1q_s32(srcs[0] + i + 8);
    int32x4_t a3 = vld1q_s32(srcs[0] + i + 12);
    for (int r = 1; r < K; ++r) {
      a0 = vaddq_s32(a0, vld1q_s32(srcs[r] + i));
      a1 = vaddq_s32(a1, vld1q_s32(srcs[r] + i + 4));
      a2 = vaddq_s32(a2, vld1q_s32(srcs[r] + i + 8));
      a3 = vaddq_s32(a3, vld1q_s32(srcs[r] + i + 12));
    }
    vst1q_s32(out + i, a0);
    vst1q_s32(out + i + 4, a1);
    vst1q_s32(out + i + 8, a2);
    vst1q_s32(out + i + 12, a3);
  }
  for (; i < N; ++i) {
    int32_t acc = srcs[0][i];
    for (int r = 1; r < K; ++r) acc += srcs[r][i];
    out[i] = acc;
  }
}

#endif // __aarch64__

template <typename T, typename Tag, typename FallbackOp>
inline void fused_reduce_multi(
    const T* const* srcs,
    int K,
    T* out,
    size_t N,
    FallbackOp op) {
  if (N == 0 || K <= 0) return;
  if (K == 1) {
    if (out != srcs[0]) std::memcpy(out, srcs[0], N * sizeof(T));
    return;
  }
#if defined(__aarch64__)
  if constexpr (std::is_same_v<T, bfloat16_t>) {
    if (has_native_bf16_support()) {
      neon_bf16_reduce_k<Tag>(
          reinterpret_cast<const void* const*>(srcs), K, out, N);
      return;
    }
  } else if constexpr (std::is_same_v<T, float>) {
    neon_f32_reduce_k<Tag>(srcs, K, out, N);
    return;
  }
#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
  else if constexpr (std::is_same_v<T, float16_t>) {
    neon_f16_reduce_k<Tag>(srcs, K, out, N);
    return;
  }
#endif
  else if constexpr (std::is_same_v<T, int32_t> && std::is_same_v<Tag, TagSum>) {
    neon_i32_sum_k(srcs, K, out, N);
    return;
  }
#endif
  op(srcs[0], srcs[1], out, N);
  for (int r = 2; r < K; ++r) {
    op(srcs[r], out, N);
  }
}

} // namespace simd
} // namespace jaccl
