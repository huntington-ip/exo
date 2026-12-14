// JACCL-Fast v3 — Reduction operators backed by ARM64 NEON SIMD
#pragma once

#include <cstddef>

#include "jaccl/neon_reduce.h"
#include "jaccl/types.h"

namespace jaccl {

template <typename T>
struct SumOp {
  using tag_type = simd::TagSum;

  void operator()(const T* input, T* output, size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = output[i] + input[i];
    }
  }
  void operator()(
      const T* __restrict a,
      const T* __restrict b,
      T* __restrict output,
      size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = a[i] + b[i];
    }
  }
};

template <typename T>
struct MaxOp {
  using tag_type = simd::TagMax;

  void operator()(const T* input, T* output, size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = (output[i] > input[i]) ? output[i] : input[i];
    }
  }
  void operator()(
      const T* __restrict a,
      const T* __restrict b,
      T* __restrict output,
      size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = (a[i] > b[i]) ? a[i] : b[i];
    }
  }
};

template <typename T>
struct MinOp {
  using tag_type = simd::TagMin;

  void operator()(const T* input, T* output, size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = (output[i] < input[i]) ? output[i] : input[i];
    }
  }
  void operator()(
      const T* __restrict a,
      const T* __restrict b,
      T* __restrict output,
      size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = (a[i] < b[i]) ? a[i] : b[i];
    }
  }
};

#if defined(__aarch64__)

template <>
struct SumOp<float> {
  using tag_type = simd::TagSum;
  void operator()(const float* input, float* output, size_t N) const {
    simd::neon_f32_binary<simd::TagSum>(output, input, output, N);
  }
  void operator()(
      const float* __restrict a,
      const float* __restrict b,
      float* __restrict output,
      size_t N) const {
    simd::neon_f32_binary<simd::TagSum>(a, b, output, N);
  }
};

template <>
struct MaxOp<float> {
  using tag_type = simd::TagMax;
  void operator()(const float* input, float* output, size_t N) const {
    simd::neon_f32_binary<simd::TagMax>(output, input, output, N);
  }
  void operator()(
      const float* __restrict a,
      const float* __restrict b,
      float* __restrict output,
      size_t N) const {
    simd::neon_f32_binary<simd::TagMax>(a, b, output, N);
  }
};

template <>
struct MinOp<float> {
  using tag_type = simd::TagMin;
  void operator()(const float* input, float* output, size_t N) const {
    simd::neon_f32_binary<simd::TagMin>(output, input, output, N);
  }
  void operator()(
      const float* __restrict a,
      const float* __restrict b,
      float* __restrict output,
      size_t N) const {
    simd::neon_f32_binary<simd::TagMin>(a, b, output, N);
  }
};

#ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
template <>
struct SumOp<float16_t> {
  using tag_type = simd::TagSum;
  void operator()(const float16_t* input, float16_t* output, size_t N) const {
    simd::neon_f16_binary<simd::TagSum>(output, input, output, N);
  }
  void operator()(
      const float16_t* __restrict a,
      const float16_t* __restrict b,
      float16_t* __restrict output,
      size_t N) const {
    simd::neon_f16_binary<simd::TagSum>(a, b, output, N);
  }
};

template <>
struct MaxOp<float16_t> {
  using tag_type = simd::TagMax;
  void operator()(const float16_t* input, float16_t* output, size_t N) const {
    simd::neon_f16_binary<simd::TagMax>(output, input, output, N);
  }
  void operator()(
      const float16_t* __restrict a,
      const float16_t* __restrict b,
      float16_t* __restrict output,
      size_t N) const {
    simd::neon_f16_binary<simd::TagMax>(a, b, output, N);
  }
};

template <>
struct MinOp<float16_t> {
  using tag_type = simd::TagMin;
  void operator()(const float16_t* input, float16_t* output, size_t N) const {
    simd::neon_f16_binary<simd::TagMin>(output, input, output, N);
  }
  void operator()(
      const float16_t* __restrict a,
      const float16_t* __restrict b,
      float16_t* __restrict output,
      size_t N) const {
    simd::neon_f16_binary<simd::TagMin>(a, b, output, N);
  }
};
#endif

template <>
struct SumOp<bfloat16_t> {
  using tag_type = simd::TagSum;
  void operator()(const bfloat16_t* input, bfloat16_t* output, size_t N) const {
    if (has_native_bf16_support()) {
      simd::neon_bf16_binary<simd::TagSum>(output, input, output, N);
    } else {
      for (size_t i = 0; i < N; i++) output[i] = output[i] + input[i];
    }
  }
  void operator()(
      const bfloat16_t* __restrict a,
      const bfloat16_t* __restrict b,
      bfloat16_t* __restrict output,
      size_t N) const {
    if (has_native_bf16_support()) {
      simd::neon_bf16_binary<simd::TagSum>(a, b, output, N);
    } else {
      for (size_t i = 0; i < N; i++) output[i] = a[i] + b[i];
    }
  }
};

template <>
struct MaxOp<bfloat16_t> {
  using tag_type = simd::TagMax;
  void operator()(const bfloat16_t* input, bfloat16_t* output, size_t N) const {
    if (has_native_bf16_support()) {
      simd::neon_bf16_binary<simd::TagMax>(output, input, output, N);
    } else {
      for (size_t i = 0; i < N; i++)
        output[i] = (output[i] > input[i]) ? output[i] : input[i];
    }
  }
  void operator()(
      const bfloat16_t* __restrict a,
      const bfloat16_t* __restrict b,
      bfloat16_t* __restrict output,
      size_t N) const {
    if (has_native_bf16_support()) {
      simd::neon_bf16_binary<simd::TagMax>(a, b, output, N);
    } else {
      for (size_t i = 0; i < N; i++) output[i] = (a[i] > b[i]) ? a[i] : b[i];
    }
  }
};

template <>
struct MinOp<bfloat16_t> {
  using tag_type = simd::TagMin;
  void operator()(const bfloat16_t* input, bfloat16_t* output, size_t N) const {
    if (has_native_bf16_support()) {
      simd::neon_bf16_binary<simd::TagMin>(output, input, output, N);
    } else {
      for (size_t i = 0; i < N; i++)
        output[i] = (output[i] < input[i]) ? output[i] : input[i];
    }
  }
  void operator()(
      const bfloat16_t* __restrict a,
      const bfloat16_t* __restrict b,
      bfloat16_t* __restrict output,
      size_t N) const {
    if (has_native_bf16_support()) {
      simd::neon_bf16_binary<simd::TagMin>(a, b, output, N);
    } else {
      for (size_t i = 0; i < N; i++) output[i] = (a[i] < b[i]) ? a[i] : b[i];
    }
  }
};

#endif // __aarch64__

} // namespace jaccl
