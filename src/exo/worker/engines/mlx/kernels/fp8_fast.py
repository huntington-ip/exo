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
            shape_arr = mx.array([n_rows, k_dim, self._row_shift], dtype=mx.uint32)
            out = _fp8_s1_kernel()(
                inputs=[x_2d.reshape(k_dim), self.weight, self.scales, shape_arr],
                template=[("T", x.dtype)],
                grid=(num_tg * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, n_rows)],
                output_dtypes=[x.dtype],
            )[0]
        else:
            shape_arr = mx.array(
                [n_rows, k_dim, tokens, self._row_shift], dtype=mx.uint32
            )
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
        shape_arr = mx.array([v_rows, k_dim], dtype=mx.uint32)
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
    shape_arr = mx.array([total_blocks], dtype=mx.uint32)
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
    shape_arr = mx.array([n], dtype=mx.uint32)
    limit_arr = mx.array([float(limit)], dtype=mx.float32)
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
    shape_arr = mx.array([tokens, h, m], dtype=mx.uint32)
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
    shape_arr = mx.array([tokens, h, m], dtype=mx.uint32)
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
