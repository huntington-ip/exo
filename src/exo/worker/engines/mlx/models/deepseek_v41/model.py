"""DeepSeek-V4.1 (text): MLX model definition.

Provenance:
- Ported from ml-explore/mlx-lm `mlx_lm/models/deepseek_v41.py`
  (https://github.com/ml-explore/mlx-lm/blob/94cdcae/mlx_lm/models/deepseek_v41.py, added in
  commit 94cdcae "Add DeepSeek-V4.1 model (#1895)", unchanged up to 6b572ab1), MIT licence,
  Copyright (c) 2023-2026 Apple Inc. Copied 2026-10-30.
- Engram (conditional n-gram memory), the n-gram hashing and the RoPE / quantization
  arithmetic follow DeepSeek's reference implementation, inference/model.py and
  inference/engram.py of https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash at revision
  314113f8a7dadb388215396ba5fbee2c610a04d6, MIT licence, Copyright (c) 2023 DeepSeek.

Local changes against mlx-lm's file:
- Engram at engram_layer_ids (mlx-lm raises on the official config and drops the engram
  weights). The tables stay in the checkpoint files, memory-mapped and read on the host
  (engram_tables="host", the default: no GPU memory), or are loaded and gathered on the GPU
  (engram_tables="device"). Model.load_engram(model_path) attaches the tokenizer's
  compressed token map and the memory maps once the weights are loaded.
- RoPE frequencies are computed as the reference computes them, rather than by mlx-lm's
  YarnRoPE (so global rope patches do not change them).
- Power-of-two quantization scales are computed on the float32 bits, as the reference
  kernels do (log2 + ceil can be one off just above a power of two).
- The logits are float32, from a float32 head, as the reference's ParallelHead.
- Pipeline stages can be laid out in either rank order (exo gives rank 0 the first layers)
  and evaluate around their sends and receives.
- LayerCache can be snapshotted for exo's prefix cache (prefix_cache_snapshot).
- Strict typing; the generic n-gram hash is written out for numpy and for MLX.
"""

import fcntl
import json
import math
import os
import re
import struct
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Self, cast

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import numpy.typing as npt
from loguru import logger
from mlx.nn.layers.distributed import shard_inplace, shard_linear, sum_gradients
from mlx_lm.models.base import BaseModelArgs
from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchGLU, SwitchLinear

from exo.worker.engines.mlx.kernels.fp8_fast import (
    FastFP8Linear,
    bf16_head_logits,
    clamped_swiglu_fast,
    fake_quant_fp4_fast,
    fake_quant_fp8_fast,
    hc_collapse_fast,
    hc_collapse_rmsnorm_fast,
    hc_expand_fast,
    kv_norm_rope_fp8_fast,
    mhc_mixes_sinkhorn_fast,
    moe_weighted_sum_add_shared_fast,
    rope_tail_fast,
    router_bf16_topk_fast,
)

IntArray = npt.NDArray[np.int64]
ByteArray = npt.NDArray[np.uint8]


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "deepseek_v41"
    vocab_size: int = 129280
    hidden_size: int = 5120
    num_hidden_layers: int = 40
    num_attention_heads: int = 64
    head_dim: int = 512
    q_lora_rank: int = 1280
    qk_rope_head_dim: int = 64
    o_groups: int = 8
    o_lora_rank: int = 1024
    moe_intermediate_size: int = 2304
    n_routed_experts: int = 384
    num_experts_per_tok: int = 6
    scoring_func: str = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.5
    swiglu_limit: float = 10.0
    rms_norm_eps: float = 1e-20

    sliding_window: int = 128
    compress_ratios: tuple[int, ...] = ()
    kv_source_layer_ids: tuple[int, ...] = ()
    index_source_layer_ids: tuple[int, ...] = ()
    compress_rope_theta: float = 160000.0
    candidate_source_layer_id: int = -1
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512

    rope_theta: float = 10000.0
    rope_scaling: dict[str, float | int | str] | None = None
    max_position_embeddings: int = 1048576
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    engram_layer_ids: tuple[int, ...] = ()
    engram_num_embeddings: tuple[int, ...] = ()
    engram_max_ngram_size: int = 1
    engram_vocab_size: int = 0
    engram_n_heads: int = 0
    engram_head_dim: int = 0
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 0
    # "host": the engram tables stay in the checkpoint files and their rows are read
    # through a memory map (no GPU memory); "device": they are loaded and gathered on
    # the GPU.
    engram_tables: str = "host"

    # Native DSpark speculative drafter config (optional; present in V4.1-Flash-1017).
    num_nextn_predict_layers: int = 0
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: tuple[int, ...] = ()
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 0
    dspark_num_experts_per_tok: int = 0

    @classmethod
    def from_dict(cls, params: dict[str, object]) -> Self:
        text_config = params.get("text_config")
        if isinstance(text_config, dict):
            params = {
                **cast(dict[str, object], text_config),
                "model_type": params["model_type"],
            }
        return cast(Self, super().from_dict(params))  # pyright: ignore[reportUnknownMemberType]

    def __post_init__(self) -> None:
        self.compress_ratios = tuple(self.compress_ratios)
        self.kv_source_layer_ids = tuple(self.kv_source_layer_ids)
        self.index_source_layer_ids = tuple(self.index_source_layer_ids)
        self.engram_layer_ids = tuple(self.engram_layer_ids)
        self.engram_num_embeddings = tuple(self.engram_num_embeddings)
        self.dspark_target_layer_ids = tuple(self.dspark_target_layer_ids)
        if len(self.engram_num_embeddings) != len(self.engram_layer_ids):
            raise ValueError("engram_num_embeddings needs one entry per engram layer")
        if self.engram_tables not in ("host", "device"):
            raise ValueError(
                f"engram_tables must be 'host' or 'device', not {self.engram_tables!r}"
            )


# ---------------------------------------------------------------------------------------
# Reference arithmetic


def rope_periods(
    dims: int, base: float, scaling: dict[str, float | int | str] | None
) -> mx.array:
    """precompute_freqs_cis of the reference: the base frequencies, with YaRN's ramp
    between the beta_fast and beta_slow dimensions when the layer uses YaRN. Returned as
    periods (1 / frequency), which is what mx.fast.rope takes."""
    freqs = 1.0 / (base ** (np.arange(0, dims, 2, dtype=np.float32) / dims))
    if scaling:
        original = int(scaling["original_max_position_embeddings"])
        factor = float(scaling["factor"])
        beta_fast = float(scaling.get("beta_fast", 32))
        beta_slow = float(scaling.get("beta_slow", 1))

        def corrected_dim(rotations: float) -> float:
            return (
                dims
                * math.log(original / (rotations * 2 * math.pi))
                / (2 * math.log(base))
            )

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dims - 1)
        ramp = np.clip(
            (np.arange(dims // 2, dtype=np.float32) - low) / max(high - low, 1e-3), 0, 1
        )
        smooth = 1 - ramp
        freqs = (freqs / factor * (1 - smooth) + freqs * smooth).astype(np.float32)
    return mx.array((1.0 / freqs).astype(np.float32))


class RoPE(nn.Module):
    """Interleaved-pair rotary embedding of the last `dims` features at the reference's
    frequencies; `scale` multiplies the positions (a compressed group sits at index x
    ratio)."""

    def __init__(
        self, dims: int, base: float, scaling: dict[str, float | int | str] | None
    ):
        super().__init__()
        self.dims = dims
        self._periods = rope_periods(dims, base, scaling)
        self._inv_freq = (1.0 / self._periods).astype(mx.float32)

    def __call__(
        self, x: mx.array, offset: int = 0, scale: float = 1.0, inverse: bool = False
    ) -> mx.array:
        periods = -self._periods if inverse else self._periods
        return mx.fast.rope(
            x,
            self.dims,
            traditional=True,
            base=None,
            scale=scale,
            offset=offset,
            freqs=periods,
        )


def _apply_rope(
    x: mx.array,
    rope: RoPE,
    *,
    rope_dim: int,
    offset: int = 0,
    scale: float = 1.0,
    inverse: bool = False,
) -> mx.array:
    """Rotate the trailing rope_dim features by position, in float32 (as the reference)."""
    fast = rope_tail_fast(
        x,
        rope._inv_freq,  # pyright: ignore[reportPrivateUsage]
        rope_dim=rope_dim,
        offset=offset,
        scale=scale,
        inverse=inverse,
    )
    if fast is not None:
        return fast
    head = x[..., :-rope_dim]
    tail = x[..., -rope_dim:].astype(mx.float32)
    if x.ndim == 4:  # [B, L, H, D]: rotate along L
        tail = rope(
            tail.transpose(0, 2, 1, 3), offset=offset, scale=scale, inverse=inverse
        ).transpose(0, 2, 1, 3)
    else:
        tail = rope(tail, offset=offset, scale=scale, inverse=inverse)
    return mx.concatenate([head, tail.astype(x.dtype)], axis=-1)


def _pow2_ceil(x: mx.array) -> mx.array:
    """2 ** ceil(log2(x)) for positive float32 x, exact on the bits (the reference
    kernels' fast_round_scale)."""
    bits = x.astype(mx.float32).view(mx.uint32)
    exponent = mx.bitwise_and(mx.right_shift(bits, 23), 0xFF).astype(mx.int32)
    rounds_up = mx.not_equal(mx.bitwise_and(bits, 0x7FFFFF), 0).astype(mx.int32)
    return mx.left_shift((exponent + rounds_up).astype(mx.uint32), 23).view(mx.float32)


def fake_quant_fp8(x: mx.array, block_size: int = 32) -> mx.array:
    """Round to FP8 E4M3 and back, with a power-of-two scale per block (the reference's
    in-place act_quant with ue8m0 scales): what the sliding-window KV stores."""
    fast = fake_quant_fp8_fast(x, block_size)
    if fast is not None:
        return fast
    dtype, shape = x.dtype, x.shape
    blocks = x.astype(mx.float32).reshape(*shape[:-1], -1, block_size)
    amax = mx.maximum(mx.max(mx.abs(blocks), axis=-1, keepdims=True), 1e-4)
    scale = _pow2_ceil(amax * mx.array(1.0 / 448.0, dtype=mx.float32))
    q = mx.clip(blocks / scale, -448.0, 448.0)
    return mx.reshape(mx.from_fp8(mx.to_fp8(q), mx.float32) * scale, shape).astype(
        dtype
    )


_FP4_VALUES = mx.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=mx.float32)


def _round_fp4(x: mx.array) -> mx.array:
    """Round to the nearest E2M1 value, ties to the even code."""
    magnitude = mx.abs(x)
    index = mx.zeros(magnitude.shape, dtype=mx.int32)
    for threshold in (0.25, 1.25, 2.5, 5.0):
        index = index + (magnitude > threshold).astype(mx.int32)
    for threshold in (0.75, 1.75, 3.5):
        index = index + (magnitude >= threshold).astype(mx.int32)
    value = _FP4_VALUES[index]
    return mx.where(x < 0, -value, value)


def fake_quant_fp4(
    x: mx.array, *, block_size: int, e4m3_scale: bool = False
) -> mx.array:
    """Round to FP4 E2M1 and back: an E4M3 scale per block (the compressed KV) or a power
    of two (the indexer's queries and keys), as the reference's fp4_act_quant."""
    fast = fake_quant_fp4_fast(x, block_size=block_size, e4m3_scale=e4m3_scale)
    if fast is not None:
        return fast
    dtype, shape = x.dtype, x.shape
    blocks = x.astype(mx.float32).reshape(*shape[:-1], -1, block_size)
    amax = mx.max(mx.abs(blocks), axis=-1, keepdims=True)
    if e4m3_scale:
        amax = mx.maximum(amax, 6.0 * 2.0**-9)
        scale = mx.from_fp8(mx.to_fp8(amax / 6.0), mx.float32)
    else:
        amax = mx.maximum(amax, 6.0 * 2.0**-126)
        scale = _pow2_ceil(amax * mx.array(1.0 / 6.0, dtype=mx.float32))
    q = _round_fp4(mx.clip(blocks / scale, -6.0, 6.0)) * scale
    return mx.reshape(q, shape).astype(dtype)


def _make_sinkhorn_kernel() -> "mx.fast.MetalKernel | None":
    if not mx.metal.is_available():
        return None
    # The loop of _sinkhorn in one launch, one thread per matrix, in the same order.
    source = """
        uint n = thread_position_in_grid.x;
        if (n >= comb_shape[0]) {
            return;
        }
        float m[HC * HC];
        for (int k = 0; k < HC * HC; k++) {
            m[k] = comb[n * HC * HC + k];
        }
        float e = eps[0];
        for (int t = 0; t < 2 * ITERS - 1; t++) {
            bool rows = t % 2 == 1;
            for (int a = 0; a < HC; a++) {
                float s = 0.0f;
                for (int b = 0; b < HC; b++) {
                    s += rows ? m[a * HC + b] : m[b * HC + a];
                }
                float d = s + e;
                for (int b = 0; b < HC; b++) {
                    int k = rows ? a * HC + b : b * HC + a;
                    m[k] = m[k] / d;
                }
            }
        }
        for (int k = 0; k < HC * HC; k++) {
            out[n * HC * HC + k] = m[k];
        }
    """
    return mx.fast.metal_kernel(
        name="deepseek_v41_sinkhorn",
        input_names=["comb", "eps"],
        output_names=["out"],
        source=source,
    )


_sinkhorn_kernel = _make_sinkhorn_kernel()


def _sinkhorn(comb: mx.array, *, iters: int, eps: mx.array) -> mx.array:
    """Normalize the columns, then the rows and columns iters - 1 more times."""
    if (
        _sinkhorn_kernel is None
        or mx.default_device() != mx.gpu
        or iters < 1
        or comb.size == 0
    ):
        comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
        for _ in range(iters - 1):
            comb = comb / (mx.sum(comb, axis=-1, keepdims=True) + eps)
            comb = comb / (mx.sum(comb, axis=-2, keepdims=True) + eps)
        return comb
    hc = comb.shape[-1]
    flat = comb.reshape(-1, hc, hc)
    (out,) = _sinkhorn_kernel(
        inputs=[flat, eps],
        template=[("HC", hc), ("ITERS", iters)],
        grid=(flat.shape[0], 1, 1),
        threadgroup=(min(flat.shape[0], 256), 1, 1),
        output_shapes=[flat.shape],
        output_dtypes=[mx.float32],
    )
    return mx.reshape(out, comb.shape)


class HyperConnection(nn.Module):
    """The pre / post / comb mixes of one sublayer, from its stream (mHC)."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.hc = args.hc_mult
        self.iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps
        self.norm_eps = args.rms_norm_eps
        self._eps = mx.array([args.hc_eps], dtype=mx.float32)
        self._scale_ids = mx.array([0] * self.hc + [1] * self.hc + [2] * self.hc**2)
        mix = (2 + self.hc) * self.hc
        self.fn = mx.zeros((mix, self.hc * args.hidden_size), dtype=mx.float32)
        self.base = mx.zeros((mix,), dtype=mx.float32)
        self.scale = mx.ones((3,), dtype=mx.float32)

    def mixes(self, streams: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        flat = streams.reshape(*streams.shape[:2], -1).astype(mx.float32)
        flat = mx.fast.rms_norm(flat, None, self.norm_eps)
        raw = flat @ self.fn.T
        if self.hc == 4:
            fast = mhc_mixes_sinkhorn_fast(
                raw, self.scale, self.base, self.hc_eps, self.iters
            )
            if fast is not None:
                return fast
        mix = raw * self.scale[self._scale_ids] + self.base
        pre, post, comb = mx.split(mix, [self.hc, 2 * self.hc], axis=-1)
        pre = mx.sigmoid(pre) + self.hc_eps
        post = 2.0 * mx.sigmoid(post)
        comb = comb.reshape(*comb.shape[:-1], self.hc, self.hc)
        comb = mx.softmax(comb, axis=-1, precise=True) + self.hc_eps
        return pre, post, _sinkhorn(comb, iters=self.iters, eps=self._eps)


def _collapse(streams: mx.array, mix: mx.array) -> mx.array:
    fast = hc_collapse_fast(streams, mix)
    if fast is not None:
        return fast
    out = mx.sum(mix[..., None] * streams.astype(mx.float32), axis=2)
    return out.astype(streams.dtype)


def _collapse_norm(
    streams: mx.array, mix: mx.array, norm: nn.RMSNorm
) -> mx.array:
    weight = getattr(norm, "weight", None)
    if weight is not None:
        fast = hc_collapse_rmsnorm_fast(streams, mix, weight, norm.eps)
        if fast is not None:
            return fast
    return norm(_collapse(streams, mix))


def _expand(
    x: mx.array, residual: mx.array, post: mx.array, comb: mx.array
) -> mx.array:
    fast = hc_expand_fast(residual, x, post, comb)
    if fast is not None:
        return fast
    mixed = mx.sum(comb[..., None] * residual[..., :, None, :], axis=2)
    out = post[..., None] * x[..., None, :] + mixed
    return out.astype(residual.dtype)


def _append(cached: mx.array | None, new: mx.array) -> mx.array:
    if cached is None:
        return new
    return mx.concatenate([cached, new], axis=1)


# ---------------------------------------------------------------------------------------
# Engram


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return True


@dataclass(frozen=True)
class EngramLayout:
    """The reference's EngramLayout: per engram layer, a prime-sized bucket range for every
    (n-gram size, head) pair, the primes drawn in order across all the engram layers and
    never reused."""

    layer_ids: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]  # [layer][n-gram size - 2][head]
    max_ngram_size: int

    @classmethod
    def from_args(cls, args: ModelArgs) -> "EngramLayout":
        primes: list[tuple[tuple[int, ...], ...]] = []
        seen: set[int] = set()
        for _ in args.engram_layer_ids:
            per_ngram: list[tuple[int, ...]] = []
            for _ in range(args.engram_max_ngram_size - 1):
                sizes: list[int] = []
                current = args.engram_vocab_size - 1
                for _ in range(args.engram_n_heads):
                    current += 1
                    while not _is_prime(current) or current in seen:
                        current += 1
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            tuple(args.engram_layer_ids), tuple(primes), args.engram_max_ngram_size
        )


class _Backend(Protocol):
    def get_vocab_size(self, with_added_tokens: bool) -> int: ...
    def decode(self, ids: list[int], skip_special_tokens: bool) -> str: ...
    def id_to_token(self, token_id: int) -> str | None: ...


class _Normalizer(Protocol):
    def normalize_str(self, sequence: str) -> str: ...


def build_compressed_token_map(tokenizer_json: Path) -> tuple[list[int], int]:
    """The reference's build_compressed_token_map, on the raw `tokenizers` backend: token
    ids whose decoded text normalizes alike share one compressed id."""
    from tokenizers import Regex, Tokenizer, normalizers

    # a private-use character, so a token that is exactly one space survives Strip()
    sentinel = ""
    normalizer = cast(
        _Normalizer,
        normalizers.Sequence(
            [
                normalizers.NFKC(),
                normalizers.NFD(),
                normalizers.StripAccents(),
                normalizers.Lowercase(),
                normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
                normalizers.Replace(Regex(r"^ $"), sentinel),
                normalizers.Strip(),
                normalizers.Replace(sentinel, " "),
            ]
        ),
    )
    backend = cast(_Backend, Tokenizer.from_file(str(tokenizer_json)))  # pyright: ignore[reportUnknownMemberType]
    size = backend.get_vocab_size(with_added_tokens=True)
    key_to_new: dict[str, int] = {}
    lookup = [0] * size
    for token_id in range(size):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "�" in text:
            # a partial UTF-8 byte token: key it by its raw form
            key = backend.id_to_token(token_id) or text
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


_INT64_MAX = 2**63 - 1


class NgramHasher:
    """The hash ids of one engram layer (the reference's NgramHashState, for one layer).

    Position p hashes the compressed tokens p, p-1, ..., p-(max_ngram_size-1); positions
    before the sequence start read the pad token. The XOR of the multiplied ids after each
    look-back is the hash of that n-gram, reduced into its (n-gram size, head) prime's
    bucket range of the layer's table."""

    def __init__(
        self,
        layout: EngramLayout,
        layer_index: int,
        token_map: list[int],
        vocab_size: int,
        pad_token_id: int,
    ):
        layer_id = layout.layer_ids[layer_index]
        # odd, and small enough that token id x multiplier cannot overflow int64
        bound = max(1, (_INT64_MAX // vocab_size) // 2)
        rng = np.random.default_rng(10007 * layer_id)
        multipliers = rng.integers(
            0, bound, size=(layout.max_ngram_size,), dtype=np.int64
        )
        self.multipliers: IntArray = multipliers * 2 + 1
        self.primes: IntArray = np.array(layout.primes[layer_index], dtype=np.int64)
        flat = self.primes.reshape(-1)
        self.offsets: IntArray = np.concatenate([[0], np.cumsum(flat)[:-1]]).astype(
            np.int64
        )
        self.token_map: IntArray = np.array(token_map, dtype=np.int64)
        self.pad = token_map[pad_token_id]
        self.history_length = layout.max_ngram_size - 1
        self._device: tuple[mx.array, mx.array, mx.array, mx.array] | None = None

    def initial_history(self, batch: int) -> IntArray:
        return np.full((batch, self.history_length), self.pad, dtype=np.int64)

    def hash_host(
        self, tokens: IntArray, history: IntArray
    ) -> tuple[IntArray, IntArray]:
        """tokens [B, L] (token ids) and history [B, n-1] (compressed ids) ->
        ([B, L, (n-1) * heads] hash ids, the new history)."""
        n = self.history_length
        compressed: IntArray = self.token_map[tokens]
        window: IntArray = np.concatenate([history, compressed], axis=1)
        length = np.size(tokens, 1)
        # slices rather than scalars, so numpy's types stay arrays
        rolling: IntArray = window[:, n:] * self.multipliers[0:1]
        hashes: list[IntArray] = []
        for shift in range(1, n + 1):
            back: IntArray = window[:, n - shift : n - shift + length]
            rolling = np.bitwise_xor(
                rolling, back * self.multipliers[shift : shift + 1]
            )
            hashes.append(rolling[..., None] % self.primes[shift - 1 : shift])
        ids: IntArray = np.concatenate(hashes, axis=-1) + self.offsets
        return ids, window[:, -n:]

    def hash_device(
        self, tokens: mx.array, history: mx.array
    ) -> tuple[mx.array, mx.array]:
        """hash_host on the GPU (int64 arithmetic), so decode never waits for the host."""
        if self._device is None:
            self._device = (
                mx.array(self.token_map),
                mx.array(self.multipliers),
                mx.array(self.primes),
                mx.array(self.offsets),
            )
        token_map, multipliers, primes, offsets = self._device
        n = self.history_length
        window = mx.concatenate([history, token_map[tokens]], axis=1)
        length = tokens.shape[1]
        rolling = window[:, n:] * multipliers[0]
        hashes: list[mx.array] = []
        for shift in range(1, n + 1):
            back = window[:, n - shift : n - shift + length]
            rolling = mx.bitwise_xor(rolling, back * multipliers[shift])
            hashes.append(rolling[..., None] % primes[shift - 1])
        ids = mx.concatenate(hashes, axis=-1) + offsets
        return ids, window[:, -n:]


_ENGRAM_CHUNK_SHIFT = 23  # 8,388,608 rows/chunk (~2.15 GB < 2^31 bytes -> zero 32-bit Metal overflow)
_ENGRAM_CHUNK_ROWS = 1 << _ENGRAM_CHUNK_SHIFT
_ENGRAM_CHUNK_MASK = _ENGRAM_CHUNK_ROWS - 1
_F_NOCACHE = 48  # macOS fcntl F_NOCACHE
_ENGRAM_IO_POOL: ThreadPoolExecutor | None = None


def _get_engram_io_pool() -> ThreadPoolExecutor:
    global _ENGRAM_IO_POOL
    if _ENGRAM_IO_POOL is None:
        _ENGRAM_IO_POOL = ThreadPoolExecutor(max_workers=16, thread_name_prefix="engram-io")
    return _ENGRAM_IO_POOL


def _safetensors_tensor_meta(
    model_path: Path, key: str
) -> tuple[Path, int, tuple[int, ...]]:
    index_file = model_path / "model.safetensors.index.json"
    index = cast(dict[str, object], json.loads(index_file.read_text()))
    weight_map = cast(dict[str, str], index["weight_map"])
    path = model_path / weight_map[key]
    with open(path, "rb") as fh:
        header_length = cast(int, struct.unpack("<Q", fh.read(8))[0])
        header = cast(
            dict[str, dict[str, object]], json.loads(fh.read(header_length))
        )
    meta = header[key]
    start, end = cast(list[int], meta["data_offsets"])
    shape = tuple(cast(list[int], meta["shape"]))
    if end - start != math.prod(shape):
        raise ValueError(f"{key}: expected one byte per element, got {meta}")
    return path, 8 + header_length + start, shape


def _pread_exact(fd: int, nbytes: int, offset: int) -> bytearray:
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    done = 0
    step = 64 * 1024 * 1024
    while done < nbytes:
        chunk = os.pread(fd, min(step, nbytes - done), offset + done)
        if not chunk:
            raise EOFError(f"Short pread at offset {offset + done} (wanted {nbytes})")
        mv[done : done + len(chunk)] = chunk
        done += len(chunk)
    return buf


@dataclass
class HostEngramTable:
    """An engram table left in its safetensors file: the rows a step needs are read
    in parallel via pread (fallback when RAM-sharded GPU Engram does not fit)."""

    weight: ByteArray  # [rows, dim] E4M3 values
    scale: ByteArray  # [rows, dim / 32] E8M0 scales
    weight_fd: int = -1
    scale_fd: int = -1
    weight_offset: int = 0
    scale_offset: int = 0
    row_bytes: int = 256
    scale_bytes: int = 8

    @classmethod
    def open(
        cls, model_path: Path, weight_key: str, scale_key: str
    ) -> "HostEngramTable":
        w_path, w_off, w_shape = _safetensors_tensor_meta(model_path, weight_key)
        s_path, s_off, s_shape = _safetensors_tensor_meta(model_path, scale_key)
        w_map = np.memmap(
            w_path, dtype=np.uint8, mode="r", offset=w_off, shape=w_shape
        )
        s_map = np.memmap(
            s_path, dtype=np.uint8, mode="r", offset=s_off, shape=s_shape
        )
        w_fd = os.open(w_path, os.O_RDONLY)
        s_fd = os.open(s_path, os.O_RDONLY)
        if sys.platform == "darwin":
            for fd in (w_fd, s_fd):
                try:
                    fcntl.fcntl(fd, _F_NOCACHE, 1)
                except OSError:
                    pass
        return cls(
            weight=w_map,
            scale=s_map,
            weight_fd=w_fd,
            scale_fd=s_fd,
            weight_offset=w_off,
            scale_offset=s_off,
            row_bytes=int(w_shape[1]),
            scale_bytes=int(s_shape[1]),
        )

    def close(self) -> None:
        if self.weight_fd >= 0:
            try:
                os.close(self.weight_fd)
            except OSError:
                pass
            self.weight_fd = -1
        if self.scale_fd >= 0:
            try:
                os.close(self.scale_fd)
            except OSError:
                pass
            self.scale_fd = -1
        for arr in (self.weight, self.scale):
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass

    def __del__(self) -> None:
        self.close()

    def gather(self, ids: IntArray) -> tuple[mx.array, mx.array]:
        shape = [np.size(ids, axis) for axis in range(ids.ndim)]
        flat = ids.reshape(-1)
        n = len(flat)
        if self.weight_fd >= 0 and self.scale_fd >= 0 and n >= 8:
            rb = self.row_bytes
            sb = self.scale_bytes
            w_fd = self.weight_fd
            s_fd = self.scale_fd
            w_off = self.weight_offset
            s_off = self.scale_offset
            out_w = np.empty((n, rb), dtype=np.uint8)
            out_s = np.empty((n, sb), dtype=np.uint8)
            ids_list = flat.tolist()

            def _read_slice(start_end: tuple[int, int]) -> None:
                lo, hi = start_end
                for i in range(lo, hi):
                    rid = ids_list[i]
                    out_w[i] = np.frombuffer(
                        os.pread(w_fd, rb, w_off + rid * rb), dtype=np.uint8
                    )
                    out_s[i] = np.frombuffer(
                        os.pread(s_fd, sb, s_off + rid * sb), dtype=np.uint8
                    )

            workers = min(16, n)
            step = (n + workers - 1) // workers
            ranges = [(i, min(n, i + step)) for i in range(0, n, step)]
            list(_get_engram_io_pool().map(_read_slice, ranges))
            return (
                mx.reshape(mx.array(out_w), [*shape, rb]),
                mx.reshape(mx.array(out_s), [*shape, sb]),
            )

        rows = np.take(self.weight, flat, axis=0)
        scales = np.take(self.scale, flat, axis=0)
        return (
            mx.reshape(mx.array(rows), [*shape, -1]),
            mx.reshape(mx.array(scales), [*shape, -1]),
        )


def _e8m0_to_float(scale: mx.array) -> mx.array:
    """E8M0 bytes -> float32 powers of two, 2 ** (byte - 127)."""
    bits = scale.astype(mx.uint32)
    normal = (bits << 23).view(mx.float32)
    return mx.where(bits == 0, mx.array(2.0**-127, dtype=mx.float32), normal)


class EngramEmbedding(nn.Module):
    """The engram n-gram table: [rows, head_dim] E4M3 with an E8M0 scale per 32 values."""

    def __init__(self, rows: int, dim: int, on_device: bool):
        super().__init__()
        self.num_rows = rows
        self.dim = dim
        self.on_device = on_device
        if on_device:
            self.weight = mx.zeros((rows, dim), dtype=mx.uint8)
            self.scale = mx.zeros((rows, dim // 32), dtype=mx.uint8)
        self._host: HostEngramTable | None = None
        # Sharded in-RAM GPU chunks (< 2.15 GB each -> zero 32-bit Metal overflow, zero NVMe I/O)
        self._shard_weights: list[mx.array] | None = None
        self._shard_scales: list[mx.array] | None = None
        self._shard_row_start: int = 0
        self._shard_row_end: int = 0
        self._shard_group: mx.distributed.Group | None = None
        self._shard_u32: bool = False

    @property
    def has_sharded_device(self) -> bool:
        return self._shard_weights is not None and self._shard_scales is not None

    def load_sharded_device(
        self,
        model_path: Path,
        weight_key: str,
        scale_key: str,
        group: mx.distributed.Group,
    ) -> None:
        size, rank = group.size(), group.rank()
        w_path, w_off, w_shape = _safetensors_tensor_meta(model_path, weight_key)
        s_path, s_off, s_shape = _safetensors_tensor_meta(model_path, scale_key)
        total_rows, dim = int(w_shape[0]), int(w_shape[1])
        s_dim = int(s_shape[1])
        rows_per_rank = (total_rows + size - 1) // size
        row_start = min(total_rows, rank * rows_per_rank)
        row_end = min(total_rows, row_start + rows_per_rank)
        local_rows = row_end - row_start
        use_u32 = (dim & 3) == 0

        w_chunks: list[mx.array] = []
        s_chunks: list[mx.array] = []
        w_fd = os.open(w_path, os.O_RDONLY)
        s_fd = os.open(s_path, os.O_RDONLY)
        try:
            if sys.platform == "darwin":
                try:
                    fcntl.fcntl(w_fd, _F_NOCACHE, 1)
                    fcntl.fcntl(s_fd, _F_NOCACHE, 1)
                except OSError:
                    pass
            offset_rows = 0
            while offset_rows < local_rows:
                n = min(_ENGRAM_CHUNK_ROWS, local_rows - offset_rows)
                g_row = row_start + offset_rows
                w_buf = _pread_exact(w_fd, n * dim, w_off + g_row * dim)
                if use_u32:
                    w_arr = mx.array(
                        np.frombuffer(w_buf, dtype=np.uint32).reshape(n, dim // 4)
                    )
                else:
                    w_arr = mx.array(
                        np.frombuffer(w_buf, dtype=np.uint8).reshape(n, dim)
                    )
                del w_buf
                s_buf = _pread_exact(s_fd, n * s_dim, s_off + g_row * s_dim)
                s_arr = mx.array(
                    np.frombuffer(s_buf, dtype=np.uint8).reshape(n, s_dim)
                )
                del s_buf
                mx.eval(w_arr, s_arr)
                w_chunks.append(w_arr)
                s_chunks.append(s_arr)
                if len(w_chunks) % 4 == 0:
                    mx.clear_cache()
                offset_rows += n
        finally:
            os.close(w_fd)
            os.close(s_fd)

        self._shard_weights = w_chunks
        self._shard_scales = s_chunks
        self._shard_row_start = row_start
        self._shard_row_end = row_end
        self._shard_group = group
        self._shard_u32 = use_u32
        mx.clear_cache()

    def close(self) -> None:
        if self._host is not None:
            self._host.close()
            self._host = None
        self._shard_weights = None
        self._shard_scales = None
        self._shard_group = None

    @staticmethod
    def dequantize(rows: mx.array, scales: mx.array, dtype: mx.Dtype) -> mx.array:
        # E4M3 times a power of two is exact in bf16; dtype only matters downstream
        values = mx.from_fp8(rows, mx.float32).reshape(*rows.shape[:-1], -1, 32)
        values = values * _e8m0_to_float(scales)[..., None]
        return mx.reshape(values, rows.shape).astype(dtype)

    def lookup_device(self, ids: mx.array, dtype: mx.Dtype) -> mx.array:
        return self.dequantize(self.weight[ids], self.scale[ids], dtype)

    def lookup_sharded_device(self, ids: mx.array, dtype: mx.Dtype) -> mx.array:
        assert self._shard_weights is not None and self._shard_scales is not None
        assert self._shard_group is not None
        in_shard = (ids >= self._shard_row_start) & (ids < self._shard_row_end)
        rel = mx.where(in_shard, ids - self._shard_row_start, 0).astype(mx.uint32)
        chunk_idx = rel >> _ENGRAM_CHUNK_SHIFT
        in_chunk = rel & _ENGRAM_CHUNK_MASK
        acc_w: mx.array | None = None
        acc_s: mx.array | None = None
        for c, (w_chunk, s_chunk) in enumerate(
            zip(self._shard_weights, self._shard_scales, strict=True)
        ):
            mask_c = in_shard & (chunk_idx == c)
            safe_r = mx.where(mask_c, in_chunk, 0)
            w_c = w_chunk[safe_r].view(mx.uint8) if self._shard_u32 else w_chunk[safe_r]
            s_c = s_chunk[safe_r]
            if acc_w is None or acc_s is None:
                acc_w = w_c
                acc_s = s_c
            else:
                m = mask_c[..., None]
                acc_w = mx.where(m, w_c, acc_w)
                acc_s = mx.where(m, s_c, acc_s)
        assert acc_w is not None and acc_s is not None
        deq = self.dequantize(acc_w, acc_s, dtype)
        masked = mx.where(in_shard[..., None], deq, mx.zeros((), dtype=dtype))
        if self._shard_group.size() == 1:
            return masked
        return mx.distributed.all_sum(masked, group=self._shard_group)

    def lookup_host(self, ids: IntArray, dtype: mx.Dtype) -> mx.array:
        if self._host is None:
            raise RuntimeError(
                "The engram table is not attached: call Model.load_engram(model_path) "
                "after loading the weights"
            )
        rows, scales = self._host.gather(ids)
        return self.dequantize(rows, scales, dtype)


class Engram(nn.Module):
    """Writes an n-gram lookup into the residual streams, gated per stream (the
    reference's Engram)."""

    def __init__(self, args: ModelArgs, layer_index: int):
        super().__init__()
        self.layer_index = layer_index
        self.dim = args.hidden_size
        self.hc = args.hc_mult
        self.eps = args.rms_norm_eps
        n_cols = (args.engram_max_ngram_size - 1) * args.engram_n_heads
        self.embed = EngramEmbedding(
            args.engram_num_embeddings[layer_index],
            args.engram_head_dim,
            on_device=args.engram_tables == "device",
        )
        self.wkv = nn.Linear(
            n_cols * args.engram_head_dim,
            args.hidden_size * (args.hc_mult + 1),
            bias=False,
        )
        self.q_weight = mx.ones((args.hc_mult, args.hidden_size))
        self.k_weight = mx.ones((args.hc_mult, args.hidden_size))
        self._hasher: NgramHasher | None = None

    def attach(self, hasher: NgramHasher, table: HostEngramTable | None) -> None:
        self._hasher = hasher
        if table is not None:
            self.embed._host = table  # pyright: ignore[reportPrivateUsage]

    def _rows(self, inputs: mx.array, cache: "LayerCache", dtype: mx.Dtype) -> mx.array:
        hasher = self._hasher
        if hasher is None:
            raise RuntimeError(
                "The engram hasher is not attached: call Model.load_engram(model_path) "
                "after loading the weights"
            )
        batch = inputs.shape[0]
        length = inputs.shape[1]
        if self.embed.on_device or self.embed.has_sharded_device:
            history = cache.ngram_history
            if history is None:
                history = mx.array(hasher.initial_history(batch))
            ids, cache.ngram_history = hasher.hash_device(inputs, history)
            if 1 < length <= 16 and hasher._device is not None:  # pyright: ignore[reportPrivateUsage]
                cache._step_ngram_window = mx.concatenate(  # pyright: ignore[reportPrivateUsage]
                    [history, hasher._device[0][inputs]], axis=1  # pyright: ignore[reportPrivateUsage]
                )
            else:
                cache._step_ngram_window = None  # pyright: ignore[reportPrivateUsage]
            if self.embed.has_sharded_device:
                return self.embed.lookup_sharded_device(ids, dtype)
            return self.embed.lookup_device(ids, dtype)
        history_host = (
            hasher.initial_history(batch)
            if cache.ngram_history is None
            else np.array(cache.ngram_history, dtype=np.int64)
        )
        tokens = np.array(inputs, dtype=np.int64)
        ids_host, new_history = hasher.hash_host(tokens, history_host)
        cache.ngram_history = mx.array(new_history)
        if 1 < length <= 16:
            cache._step_ngram_window = mx.array(  # pyright: ignore[reportPrivateUsage]
                np.concatenate([history_host, hasher.token_map[tokens]], axis=1)
            )
        else:
            cache._step_ngram_window = None  # pyright: ignore[reportPrivateUsage]
        return self.embed.lookup_host(ids_host, dtype)

    def __call__(
        self, streams: mx.array, inputs: mx.array, cache: "LayerCache"
    ) -> mx.array:
        batch, length = streams.shape[:2]
        rows = self._rows(inputs, cache, streams.dtype)  # [B, L, cols, head_dim]
        kv = self.wkv(rows.reshape(batch, length, -1))
        key = (
            kv[..., : self.hc * self.dim]
            .astype(mx.float32)
            .reshape(batch, length, self.hc, self.dim)
        )
        value = kv[..., self.hc * self.dim :].astype(mx.float32)
        weight = self.q_weight.astype(mx.float32) * self.k_weight.astype(mx.float32)
        h = streams.astype(mx.float32)
        rstd = mx.rsqrt(mx.mean(h * h, axis=-1) + self.eps) * mx.rsqrt(
            mx.mean(key * key, axis=-1) + self.eps
        )
        dot = mx.sum(h * weight * key, axis=-1) * rstd / math.sqrt(self.dim)
        # signed square root before the sigmoid
        root = mx.sqrt(mx.maximum(mx.abs(dot), 1e-6))
        gate = mx.sigmoid(mx.where(dot < 0, -root, root))
        return (h + gate[..., None] * value[..., None, :]).astype(streams.dtype)


# ---------------------------------------------------------------------------------------
# Attention


class LayerCache:
    """Cache for one layer: the sliding window, the closed compressed groups and their
    index keys, the rows of the group still filling up, and, for an engram layer, the
    n-gram history (the last compressed token ids).

    Uses step-256 pre-allocated buffers for ``compress_kv`` and ``index_k`` to eliminate
    O(N^2) per-token Metal buffer reallocation and allocator cache fragmentation.
    """

    _CHUNK_STEP: int = 256

    def __init__(self, window_size: int):
        self.window_size = window_size
        self.offset = 0
        self.window: mx.array | None = None
        self._ckv_buf: mx.array | None = None
        self._ckv_len: int = 0
        self._ik_buf: mx.array | None = None
        self._ik_len: int = 0
        self.pending_kv: mx.array | None = None
        self.pending_gate: mx.array | None = None
        self.ngram_history: mx.array | None = None
        # Transient step buffers captured only on short multi-token verify steps (1 < L <= 16)
        # so speculative rollback is O(1) and bit-exact with zero recomputation.
        self._step_kv: mx.array | None = None
        self._step_gate: mx.array | None = None
        self._step_old_pending: int = 0
        self._step_ratio: int = 0
        self._step_ngram_window: mx.array | None = None

    @property
    def compress_kv(self) -> mx.array | None:
        if self._ckv_buf is None or self._ckv_len <= 0:
            return None
        return self._ckv_buf[:, : self._ckv_len]

    @compress_kv.setter
    def compress_kv(self, value: mx.array | None) -> None:
        self._ckv_buf = value
        self._ckv_len = 0 if value is None else int(value.shape[1])

    @property
    def index_k(self) -> mx.array | None:
        if self._ik_buf is None or self._ik_len <= 0:
            return None
        return self._ik_buf[:, : self._ik_len]

    @index_k.setter
    def index_k(self, value: mx.array | None) -> None:
        self._ik_buf = value
        self._ik_len = 0 if value is None else int(value.shape[1])

    @classmethod
    def _append_chunked(
        cls, buf: mx.array | None, cur_len: int, new: mx.array
    ) -> tuple[mx.array, int]:
        add = int(new.shape[1])
        if add == 0 and buf is not None:
            return buf, cur_len
        new_len = cur_len + add
        if buf is None or new_len > int(buf.shape[1]):
            step = cls._CHUNK_STEP
            alloc = ((new_len + step - 1) // step) * step
            new_shape = (new.shape[0], alloc, *new.shape[2:])
            grown = mx.zeros(new_shape, dtype=new.dtype)
            if buf is not None and cur_len > 0:
                grown[:, :cur_len] = buf[:, :cur_len]
            buf = grown
        buf[:, cur_len:new_len] = new
        return buf, new_len

    def append_compress_kv(self, kv: mx.array) -> None:
        self._ckv_buf, self._ckv_len = self._append_chunked(
            self._ckv_buf, self._ckv_len, kv
        )

    def append_index_k(self, k: mx.array) -> None:
        self._ik_buf, self._ik_len = self._append_chunked(
            self._ik_buf, self._ik_len, k
        )

    def update_window(self, kv: mx.array) -> mx.array:
        """The window with kv appended; keeps the last window_size rows."""
        window = _append(self.window, kv)
        self.window = window[:, -self.window_size :]
        self.offset += kv.shape[1]
        return window

    def _arrays(self) -> list[mx.array | None]:
        return [
            self.window,
            self.compress_kv,
            self.index_k,
            self.pending_kv,
            self.pending_gate,
            self.ngram_history,
        ]

    @property
    def state(self) -> list[mx.array]:
        out: list[mx.array] = []
        for a in (
            self.window,
            self._ckv_buf if self._ckv_len > 0 else None,
            self._ik_buf if self._ik_len > 0 else None,
            self.pending_kv,
            self.pending_gate,
            self.ngram_history,
        ):
            if a is not None:
                out.append(a)
        return out

    def is_trimmable(self) -> bool:
        # Evicted window rows and closed compressed groups cannot be restored.
        return False

    def empty(self) -> bool:
        return self.offset == 0

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.state)

    def prefix_cache_snapshot(self) -> Self:
        """An independent compact copy (exo's prefix cache) holding no mutable backing slack."""
        copy = type(self)(self.window_size)
        copy.offset = self.offset
        copy.window = self.window
        if self._ckv_buf is not None and self._ckv_len > 0:
            # Materialize an exact-length copy so active decode never aliases cached slack.
            copy.compress_kv = mx.array(self._ckv_buf[:, : self._ckv_len])
        if self._ik_buf is not None and self._ik_len > 0:
            copy.index_k = mx.array(self._ik_buf[:, : self._ik_len])
        copy.pending_kv = self.pending_kv
        copy.pending_gate = self.pending_gate
        copy.ngram_history = self.ngram_history
        if copy.state:
            mx.eval(*copy.state)
        return copy

    def __deepcopy__(self, memo: dict[int, object]) -> Self:
        snap = self.prefix_cache_snapshot()
        memo[id(self)] = snap
        return snap

    def shallow_snapshot(self) -> tuple[int, mx.array | None, int, int, mx.array | None, mx.array | None, mx.array | None]:
        """O(1) snapshot for speculative verification rollback."""
        return (
            self.offset,
            self.window,
            self._ckv_len,
            self._ik_len,
            self.pending_kv,
            self.pending_gate,
            self.ngram_history,
        )

    def restore_shallow(
        self,
        snap: tuple[int, mx.array | None, int, int, mx.array | None, mx.array | None, mx.array | None],
    ) -> None:
        (
            self.offset,
            self.window,
            self._ckv_len,
            self._ik_len,
            self.pending_kv,
            self.pending_gate,
            self.ngram_history,
        ) = snap
        if self._ckv_len == 0:
            self._ckv_buf = None
        if self._ik_len == 0:
            self._ik_buf = None
        self._step_kv = None
        self._step_gate = None
        self._step_old_pending = 0
        self._step_ratio = 0
        self._step_ngram_window = None

    def rollback_speculative(
        self,
        snap: tuple[int, mx.array | None, int, int, mx.array | None, mx.array | None, mx.array | None],
        *,
        n_commit: int,
        total_len: int,
    ) -> None:
        """Exact O(1) zero-recomputation rollback after a multi-token speculative verify."""
        if n_commit >= total_len:
            self._step_kv = None
            self._step_gate = None
            self._step_old_pending = 0
            self._step_ratio = 0
            self._step_ngram_window = None
            return
        if n_commit <= 0:
            self.restore_shallow(snap)
            return
        old_offset, old_win, old_ckv_len, old_ik_len, _old_pkv, _old_pgate, _old_ngram = snap
        assert total_len <= self.window_size, (
            f"rollback_speculative requires total_len={total_len} <= window_size={self.window_size}"
        )
        self.offset = old_offset + n_commit
        if self.window is not None:
            new_rows = self.window[:, -total_len : -total_len + n_commit]
            self.window = _append(old_win, new_rows)[:, -self.window_size :]

        if (
            self._step_ratio > 1
            and self._step_kv is not None
            and self._step_gate is not None
        ):
            ratio = self._step_ratio
            keep_total = self._step_old_pending + n_commit
            keep_groups = keep_total // ratio
            full_keep = keep_groups * ratio
            if self._ckv_buf is not None:
                self._ckv_len = old_ckv_len + keep_groups
                if self._ckv_len == 0:
                    self._ckv_buf = None
            if self._ik_buf is not None:
                self._ik_len = old_ik_len + keep_groups
                if self._ik_len == 0:
                    self._ik_buf = None
            self.pending_kv = self._step_kv[:, full_keep:keep_total]
            self.pending_gate = self._step_gate[:, full_keep:keep_total]
        else:
            if self._ckv_buf is not None:
                self._ckv_len = old_ckv_len + n_commit
                if self._ckv_len == 0:
                    self._ckv_buf = None
            if self._ik_buf is not None:
                self._ik_len = old_ik_len + n_commit
                if self._ik_len == 0:
                    self._ik_buf = None

        if self._step_ngram_window is not None and self.ngram_history is not None:
            h_len = int(self.ngram_history.shape[1])
            self.ngram_history = self._step_ngram_window[:, n_commit : n_commit + h_len]

        self._step_kv = None
        self._step_gate = None
        self._step_old_pending = 0
        self._step_ratio = 0
        self._step_ngram_window = None


class Compressor(nn.Module):
    def __init__(self, args: ModelArgs, layer_id: int):
        super().__init__()
        self.ratio = int(args.compress_ratios[layer_id])
        self.kv_proj = nn.Linear(args.hidden_size, args.head_dim, bias=False)
        if self.ratio > 1:
            self.gate_proj = nn.Linear(args.hidden_size, args.head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(args.head_dim, eps=args.rms_norm_eps)

    def pool(
        self, x: mx.array, start_pos: int, cache: LayerCache
    ) -> tuple[mx.array | None, int]:
        """Pool each full group of ratio tokens into one latent. Returns the latents (None
        if no group closed) and the index of the first one."""
        if self.ratio == 1:
            cache._step_kv = None  # pyright: ignore[reportPrivateUsage]
            cache._step_gate = None  # pyright: ignore[reportPrivateUsage]
            cache._step_ratio = 1  # pyright: ignore[reportPrivateUsage]
            return self.kv_norm(self.kv_proj(x)), start_pos
        h = x.astype(mx.float32)
        pending = 0 if cache.pending_kv is None else cache.pending_kv.shape[1]
        kv = _append(cache.pending_kv, self.kv_proj(h))
        gate = _append(cache.pending_gate, self.gate_proj(h))
        if 1 < x.shape[1] <= 16:
            cache._step_kv = kv  # pyright: ignore[reportPrivateUsage]
            cache._step_gate = gate  # pyright: ignore[reportPrivateUsage]
            cache._step_old_pending = pending  # pyright: ignore[reportPrivateUsage]
            cache._step_ratio = self.ratio  # pyright: ignore[reportPrivateUsage]
        else:
            cache._step_kv = None  # pyright: ignore[reportPrivateUsage]
            cache._step_gate = None  # pyright: ignore[reportPrivateUsage]
            cache._step_ratio = 0  # pyright: ignore[reportPrivateUsage]
        full = kv.shape[1] - kv.shape[1] % self.ratio
        cache.pending_kv = kv[:, full:]
        cache.pending_gate = gate[:, full:]
        # A group takes the position of its first token.
        first = (start_pos - pending) // self.ratio
        if full == 0:
            return None, first
        batch, _, dim = kv.shape
        kv = kv[:, :full].reshape(batch, -1, self.ratio, dim)
        gate = gate[:, :full].reshape(batch, -1, self.ratio, dim)
        latent = mx.sum(kv * mx.softmax(gate, axis=2, precise=True), axis=2)
        return self.kv_norm(latent.astype(x.dtype)), first


def _window_indices(*, previous: int, length: int, window: int) -> mx.array:
    """The window rows each query attends to, -1 for none. The window holds the previous
    rows, then the new ones."""
    width = min(window, previous + length)
    end = previous + mx.arange(length)
    start = mx.maximum(end - window + 1, 0)
    indices = start[:, None] + mx.arange(width)[None, :]
    return mx.where(indices > end[:, None], -1, indices)


def _gather_rows(values: mx.array, indices: mx.array) -> mx.array:
    batch, length, dim = values.shape
    safe = mx.maximum(indices, 0)
    base = (mx.arange(batch, dtype=mx.int32) * length).reshape(batch, 1, 1)
    flat = values.reshape(batch * length, dim)
    return flat[(safe + base).reshape(-1)].reshape(*indices.shape, dim)


_SPARSE_MLA_SPLITK_2KV_SRC = """
    uint s_idx = threadgroup_position_in_grid.x;
    uint p_idx = threadgroup_position_in_grid.y;
    uint tid   = thread_index_in_threadgroup;
    uint h     = tid >> 5;
    uint lane  = tid & 31;
    uint H     = Q_shape[1];
    uint W_len = W_idx_shape[1];
    uint C_len = C_idx_shape[1];
    uint W_rows = Win_shape[0];
    uint C_rows = Comp_shape[0];
    uint num_parts = (uint)Meta[0];
    uint total_k = W_len + C_len;
    uint total_threads = H * 32;

    uint chunk = (total_k + num_parts - 1) / num_parts;
    uint k_start = p_idx * chunk;
    uint k_end   = min(k_start + chunk, total_k);

    // 4-row BF16 tile (4 KB) cuts threadgroup barriers by 4x with bit-exact FP32 softmax.
    threadgroup bfloat16_t kv_sh[4][512];

    float q_reg[16];
    float acc[16];
    float scale = Scale[0];
    if (h < H) {
        size_t q_off = ((size_t)s_idx * H + h) * 512 + lane * 16;
        for (int i = 0; i < 16; ++i) {
            q_reg[i] = (float)Q[q_off + i] * scale;
            acc[i] = 0.0f;
        }
    }
    float m_val = (h < H && p_idx == 0) ? Sinks[h] : -INFINITY;
    float l_val = (h < H && p_idx == 0) ? 1.0f : 0.0f;

    size_t w_base = (size_t)s_idx * W_len;
    size_t c_base = (size_t)s_idx * C_len;

    for (uint j0 = k_start; j0 < k_end; j0 += 4) {
        uint cnt = 0;
        uint j_lim = min(j0 + 4, k_end);
        for (uint j = j0; j < j_lim; ++j) {
            if (j < W_len) {
                int r = W_idx[w_base + j];
                if (r < 0 || (uint)r >= W_rows) continue;
                size_t kv_off = (size_t)r * 512;
                for (uint d = tid; d < 512; d += total_threads) {
                    kv_sh[cnt][d] = Win[kv_off + d];
                }
                cnt++;
            } else {
                int r = C_idx[c_base + (j - W_len)];
                if (r < 0 || (uint)r >= C_rows) continue;
                size_t kv_off = (size_t)r * 512;
                for (uint d = tid; d < 512; d += total_threads) {
                    kv_sh[cnt][d] = Comp[kv_off + d];
                }
                cnt++;
            }
        }
        if (cnt == 0) continue;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (h < H) {
            uint base = lane * 16;
            for (uint t = 0; t < cnt; ++t) {
                float dot = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    dot += q_reg[i] * (float)kv_sh[t][base + i];
                }
                float score = simd_sum(dot);
                float m_new = fmax(m_val, score);
                float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
                float beta = exp(score - m_new);
                l_val = l_val * alpha + beta;
                for (int i = 0; i < 16; ++i) {
                    acc[i] = acc[i] * alpha + beta * (float)kv_sh[t][base + i];
                }
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (h < H) {
        size_t out_idx = ((size_t)s_idx * num_parts + p_idx) * H + h;
        size_t o_off = out_idx * 512 + lane * 16;
        for (int i = 0; i < 16; ++i) {
            out_acc[o_off + i] = acc[i];
        }
        if (lane == 0) {
            out_m[out_idx] = m_val;
            out_l[out_idx] = l_val;
        }
    }
"""

_SPARSE_MLA_SPLITK_1KV_SRC = """
    uint s_idx = threadgroup_position_in_grid.x;
    uint p_idx = threadgroup_position_in_grid.y;
    uint tid   = thread_index_in_threadgroup;
    uint h     = tid >> 5;
    uint lane  = tid & 31;
    uint H     = Q_shape[1];
    uint W_len = W_idx_shape[1];
    uint W_rows = Win_shape[0];
    uint num_parts = (uint)Meta[0];
    uint total_threads = H * 32;

    uint chunk = (W_len + num_parts - 1) / num_parts;
    uint k_start = p_idx * chunk;
    uint k_end   = min(k_start + chunk, W_len);

    threadgroup bfloat16_t kv_sh[4][512];

    float q_reg[16];
    float acc[16];
    float scale = Scale[0];
    if (h < H) {
        size_t q_off = ((size_t)s_idx * H + h) * 512 + lane * 16;
        for (int i = 0; i < 16; ++i) {
            q_reg[i] = (float)Q[q_off + i] * scale;
            acc[i] = 0.0f;
        }
    }
    float m_val = (h < H && p_idx == 0) ? Sinks[h] : -INFINITY;
    float l_val = (h < H && p_idx == 0) ? 1.0f : 0.0f;

    size_t w_base = (size_t)s_idx * W_len;

    for (uint j0 = k_start; j0 < k_end; j0 += 4) {
        uint cnt = 0;
        uint j_lim = min(j0 + 4, k_end);
        for (uint j = j0; j < j_lim; ++j) {
            int r = W_idx[w_base + j];
            if (r < 0 || (uint)r >= W_rows) continue;
            size_t kv_off = (size_t)r * 512;
            for (uint d = tid; d < 512; d += total_threads) {
                kv_sh[cnt][d] = Win[kv_off + d];
            }
            cnt++;
        }
        if (cnt == 0) continue;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (h < H) {
            uint base = lane * 16;
            for (uint t = 0; t < cnt; ++t) {
                float dot = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    dot += q_reg[i] * (float)kv_sh[t][base + i];
                }
                float score = simd_sum(dot);
                float m_new = fmax(m_val, score);
                float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
                float beta = exp(score - m_new);
                l_val = l_val * alpha + beta;
                for (int i = 0; i < 16; ++i) {
                    acc[i] = acc[i] * alpha + beta * (float)kv_sh[t][base + i];
                }
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (h < H) {
        size_t out_idx = ((size_t)s_idx * num_parts + p_idx) * H + h;
        size_t o_off = out_idx * 512 + lane * 16;
        for (int i = 0; i < 16; ++i) {
            out_acc[o_off + i] = acc[i];
        }
        if (lane == 0) {
            out_m[out_idx] = m_val;
            out_l[out_idx] = l_val;
        }
    }
"""

_SPARSE_MLA_COMBINE_SRC = """
    // 256 threads per (s_idx, h): each thread handles pair (2*tid, 2*tid+1) + optional fused inverse RoPE.
    uint s_idx = threadgroup_position_in_grid.x;
    uint h     = threadgroup_position_in_grid.y;
    uint tid   = thread_index_in_threadgroup;
    uint H     = in_m_shape[2];
    uint P     = in_m_shape[1];
    uint rope_dim  = (uint)rope_meta[0];
    int  start_pos = rope_meta[1];

    float m_max = -INFINITY;
    for (uint p = 0; p < P; ++p) {
        float mp = in_m[((size_t)s_idx * P + p) * H + h];
        m_max = fmax(m_max, mp);
    }
    float l_sum = 0.0f;
    float w_p[32];
    for (uint p = 0; p < P; ++p) {
        size_t idx = ((size_t)s_idx * P + p) * H + h;
        float mp = in_m[idx];
        float lp = in_l[idx];
        float scale_p = (mp == -INFINITY) ? 0.0f : exp(mp - m_max);
        w_p[p] = scale_p;
        l_sum += lp * scale_p;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint d0 = tid << 1;
    uint d1 = d0 + 1;
    float v0 = 0.0f;
    float v1 = 0.0f;
    for (uint p = 0; p < P; ++p) {
        size_t idx = ((size_t)s_idx * P + p) * H + h;
        v0 += in_acc[idx * 512 + d0] * w_p[p];
        v1 += in_acc[idx * 512 + d1] * w_p[p];
    }
    bfloat16_t b0 = (bfloat16_t)(v0 * inv_l);
    bfloat16_t b1 = (bfloat16_t)(v1 * inv_l);
    if (rope_dim > 0 && d0 >= (512u - rope_dim)) {
        uint rp = (d0 - (512u - rope_dim)) >> 1;
        float theta = -((float)(start_pos + (int)s_idx)) * inv_freq[rp];
        float s = sin(theta);
        float c = cos(theta);
        float e = (float)b0;
        float o = (float)b1;
        b0 = (bfloat16_t)(e * c - o * s);
        b1 = (bfloat16_t)(e * s + o * c);
    }
    size_t out_off = ((size_t)s_idx * H + h) * 512;
    out[out_off + d0] = b0;
    out[out_off + d1] = b1;
"""

_SPLITK_2KV_KERNEL: Any = None
_SPLITK_1KV_KERNEL: Any = None
_SPLITK_COMBINE_KERNEL: Any = None
_SCALE_ARR_CACHE: dict[float, mx.array] = {}
_META_ARR_CACHE: dict[int, mx.array] = {}
_DUMMY_INV_FREQ: mx.array | None = None


def _get_sparse_mla_kernels() -> tuple[Any, Any, Any]:
    global _SPLITK_2KV_KERNEL, _SPLITK_1KV_KERNEL, _SPLITK_COMBINE_KERNEL
    if _SPLITK_2KV_KERNEL is None:
        _SPLITK_2KV_KERNEL = mx.fast.metal_kernel(
            name="dsv41_sparse_mla_splitk_2kv_4r",
            input_names=["Q", "Win", "W_idx", "Comp", "C_idx", "Sinks", "Scale", "Meta"],
            output_names=["out_acc", "out_m", "out_l"],
            source=_SPARSE_MLA_SPLITK_2KV_SRC,
        )
        _SPLITK_1KV_KERNEL = mx.fast.metal_kernel(
            name="dsv41_sparse_mla_splitk_1kv_4r",
            input_names=["Q", "Win", "W_idx", "Sinks", "Scale", "Meta"],
            output_names=["out_acc", "out_m", "out_l"],
            source=_SPARSE_MLA_SPLITK_1KV_SRC,
        )
        _SPLITK_COMBINE_KERNEL = mx.fast.metal_kernel(
            name="dsv41_sparse_mla_combine_invrope",
            input_names=["in_acc", "in_m", "in_l", "inv_freq", "rope_meta"],
            output_names=["out"],
            source=_SPARSE_MLA_COMBINE_SRC,
        )
    return _SPLITK_2KV_KERNEL, _SPLITK_1KV_KERNEL, _SPLITK_COMBINE_KERNEL


def _fast_sparse_mla(
    q: mx.array,
    kvs: list[mx.array],
    indices: list[mx.array],
    sinks: mx.array,
    scale: float,
    *,
    inv_freq: mx.array | None = None,
    rope_dim: int = 0,
    start_pos: int = 0,
) -> mx.array | None:
    """Fused 4-row BF16-tiled Split-K Metal Sparse MLA + optional fused inverse RoPE."""
    global _DUMMY_INV_FREQ
    batch, length, heads, dim = q.shape
    if (
        batch != 1
        or length <= 0
        or dim != 512
        or not (1 <= heads <= 32)
        or q.dtype != mx.bfloat16
        or len(kvs) not in (1, 2)
        or any(kv.dtype != mx.bfloat16 or kv.shape[1] <= 0 for kv in kvs)
        or any(idx.shape[-1] <= 0 for idx in indices)
    ):
        return None

    total_k = sum(int(idx.shape[-1]) for idx in indices)
    if length <= 8:
        num_parts = min(16, max(1, (total_k + 31) // 32))
    elif length <= 32:
        num_parts = min(4, max(1, (total_k + 63) // 64))
    elif length <= 512:
        num_parts = 2 if total_k >= 256 else 1
    else:
        num_parts = 1

    scale_arr = _SCALE_ARR_CACHE.get(scale)
    if scale_arr is None:
        scale_arr = mx.array([scale], dtype=mx.float32)
        _SCALE_ARR_CACHE[scale] = scale_arr
    meta_arr = _META_ARR_CACHE.get(num_parts)
    if meta_arr is None:
        meta_arr = mx.array([num_parts], dtype=mx.int32)
        _META_ARR_CACHE[num_parts] = meta_arr

    k2, k1, combine = _get_sparse_mla_kernels()
    sinks_f32 = sinks.astype(mx.float32)
    if len(kvs) == 2:
        oa, om, ol = k2(
            inputs=[
                q[0],
                kvs[0][0],
                indices[0][0].astype(mx.int32),
                kvs[1][0],
                indices[1][0].astype(mx.int32),
                sinks_f32,
                scale_arr,
                meta_arr,
            ],
            grid=(length * heads * 32, num_parts, 1),
            threadgroup=(heads * 32, 1, 1),
            output_shapes=[
                (length, num_parts, heads, 512),
                (length, num_parts, heads),
                (length, num_parts, heads),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    else:
        oa, om, ol = k1(
            inputs=[
                q[0],
                kvs[0][0],
                indices[0][0].astype(mx.int32),
                sinks_f32,
                scale_arr,
                meta_arr,
            ],
            grid=(length * heads * 32, num_parts, 1),
            threadgroup=(heads * 32, 1, 1),
            output_shapes=[
                (length, num_parts, heads, 512),
                (length, num_parts, heads),
                (length, num_parts, heads),
            ],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    if inv_freq is None or rope_dim <= 0:
        if _DUMMY_INV_FREQ is None:
            _DUMMY_INV_FREQ = mx.zeros((32,), dtype=mx.float32)
        freq_in = _DUMMY_INV_FREQ
        r_meta = mx.array([0, 0], dtype=mx.int32)
    else:
        freq_in = inv_freq
        r_meta = mx.array([int(rope_dim), int(start_pos)], dtype=mx.int32)
    out = combine(
        inputs=[oa, om, ol, freq_in, r_meta],
        grid=(length * 256, heads, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(length, heads, 512)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return out[None]


def _sparse_attention(
    q: mx.array,
    kvs: list[mx.array],
    indices: list[mx.array],
    *,
    sinks: mx.array,
    scale: float,
    rope: RoPE | None = None,
    rope_dim: int = 0,
    start_pos: int = 0,
) -> mx.array:
    """Attend each query to the rows its indices pick from each KV array (K = V); -1 picks
    nothing. If `rope` is supplied, fuses inverse RoPE into the combine kernel."""
    fast = _fast_sparse_mla(
        q,
        kvs,
        indices,
        sinks,
        scale,
        inv_freq=rope._inv_freq if rope is not None else None,  # pyright: ignore[reportPrivateUsage]
        rope_dim=rope_dim if rope is not None else 0,
        start_pos=start_pos,
    )
    if fast is not None:
        return fast
    batch, length, heads, dim = q.shape
    rows = [_gather_rows(kv, idx) for kv, idx in zip(kvs, indices, strict=True)]
    keys = (
        mx.concatenate(rows, axis=2)
        .reshape(batch * length, 1, -1, dim)
        .astype(mx.float32)
    )
    mask = mx.concatenate(indices, axis=-1) >= 0
    # SDPA rounds the scores to the input dtype at this head size, so use fp32.
    out = mx.fast.scaled_dot_product_attention(
        q.reshape(batch * length, heads, 1, dim).astype(mx.float32),
        keys,
        keys,
        scale=scale,
        mask=mask.reshape(batch * length, 1, 1, -1),
        sinks=sinks.astype(mx.float32),
    )
    out = out.reshape(batch, length, heads, dim).astype(q.dtype)
    if rope is not None and rope_dim > 0:
        out = _apply_rope(out, rope, rope_dim=rope_dim, offset=start_pos, inverse=True)
    return out


@mx.compile
def _indexer_relu_wsum(scores: mx.array, w_scaled: mx.array) -> mx.array:
    return mx.sum(mx.maximum(scores, 0.0) * w_scaled, axis=2)


class Indexer(nn.Module):
    def __init__(self, args: ModelArgs, layer_id: int):
        super().__init__()
        self.ratio = int(args.compress_ratios[layer_id])
        self.is_candidate_source = layer_id == args.candidate_source_layer_id
        self.candidate_topk_blocks = args.candidate_topk_blocks
        self.candidate_block_size = args.candidate_block_size
        self.num_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.index_topk = args.index_topk
        self.rope_dim = args.qk_rope_head_dim
        self.q_b_proj = nn.Linear(
            args.q_lora_rank, self.num_heads * self.head_dim, bias=False
        )
        self.weights_proj = nn.Linear(args.hidden_size, self.num_heads, bias=False)
        if layer_id in args.kv_source_layer_ids:
            self.k_proj = nn.Linear(args.head_dim, args.index_head_dim, bias=False)
            self.k_norm = nn.RMSNorm(args.index_head_dim, eps=args.rms_norm_eps)

    def select(
        self,
        x: mx.array,
        q_residual: mx.array,
        *,
        index_k: mx.array | None,
        candidates: mx.array | None,
        rope: RoPE,
        start_pos: int,
    ) -> tuple[mx.array, mx.array | None]:
        """The top-k compressed entries of each query (-1 for none) and the candidate
        mask: the one this layer selects, or the given one."""
        batch, length, _ = x.shape
        if index_k is None or index_k.shape[1] == 0:
            return mx.zeros((batch, length, 0), dtype=mx.int32), candidates
        q = self.q_b_proj(q_residual).reshape(
            batch, length, self.num_heads, self.head_dim
        )
        q = _apply_rope(q, rope, rope_dim=self.rope_dim, offset=start_pos)
        q = fake_quant_fp4(q, block_size=32)
        num_keys = int(index_k.shape[1])
        lens = ((start_pos + 1 + mx.arange(length)) // self.ratio)[:, None]
        inv_scale = 1.0 / (math.sqrt(self.num_heads) * math.sqrt(self.head_dim))
        weights_f32 = self.weights_proj(x).astype(mx.float32) * inv_scale

        # Compact-16K candidate fast path for layers 24/28/32/36 when L > 16384:
        if (
            not self.is_candidate_source
            and candidates is not None
            and candidates.dtype == mx.int32
            and candidates.ndim == 3
            and candidates.shape[-1] < num_keys
        ):
            cand_idx = candidates
            cand_valid = (cand_idx >= 0) & (cand_idx < lens[None])
            use_f16 = q.dtype in (mx.bfloat16, mx.float16)
            compute_dtype = mx.float16 if use_f16 else mx.float32
            k_cand = _gather_rows(index_k.astype(compute_dtype), cand_idx)
            q_c = q.astype(compute_dtype)
            w_c = weights_f32.astype(compute_dtype)[..., None]
            sc = mx.matmul(q_c, k_cand.swapaxes(-1, -2))
            scores = _indexer_relu_wsum(sc, w_c).astype(mx.float32)
            scores = mx.where(cand_valid, scores, -mx.inf)
            k = min(self.index_topk, int(cand_idx.shape[-1]))
            rel_chosen = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
            chosen = mx.take_along_axis(cand_idx, rel_chosen, axis=-1).astype(mx.int32)
            chosen_ok = mx.take_along_axis(cand_valid, rel_chosen, axis=-1)
            return mx.where(chosen_ok, chosen, -1), candidates

        # 2D GEMM + compiled ReLU-sum + S=64 SLC chunking
        use_f16 = q.dtype in (mx.bfloat16, mx.float16) and num_keys >= 128
        compute_dtype = mx.float16 if use_f16 else mx.float32
        kt = index_k.astype(compute_dtype).swapaxes(-1, -2)
        q_c = q.astype(compute_dtype)
        w_c = weights_f32.astype(compute_dtype)[..., None]
        chunk_s = 64
        if length <= chunk_s:
            sc = mx.matmul(
                q_c.reshape(batch, length * self.num_heads, self.head_dim), kt
            ).reshape(batch, length, self.num_heads, num_keys)
            scores = _indexer_relu_wsum(sc, w_c).astype(mx.float32)
        else:
            parts: list[mx.array] = []
            for i in range(0, length, chunk_s):
                j = min(length, i + chunk_s)
                sc = mx.matmul(
                    q_c[:, i:j].reshape(batch, (j - i) * self.num_heads, self.head_dim),
                    kt,
                ).reshape(batch, j - i, self.num_heads, num_keys)
                parts.append(_indexer_relu_wsum(sc, w_c[:, i:j]).astype(mx.float32))
            scores = mx.concatenate(parts, axis=1)

        visible = mx.arange(num_keys)[None, :] < lens
        scores = mx.where(visible[None], scores, -mx.inf)

        if self.is_candidate_source and self.candidate_topk_blocks > 0:
            block = self.candidate_block_size
            num_blocks = (num_keys + block - 1) // block
            if num_blocks <= self.candidate_topk_blocks:
                candidates = None
            else:
                pad = (-num_keys) % block
                padded = mx.pad(
                    scores, [(0, 0), (0, 0), (0, pad)], constant_values=-mx.inf
                )
                block_scores = padded.reshape(batch, length, -1, block).max(axis=-1)
                last = mx.where(lens > 0, (lens - 1) // block, -1)
                block_scores = mx.where(
                    mx.arange(num_blocks) == last, mx.inf, block_scores
                )
                k_blocks = min(self.candidate_topk_blocks, num_blocks)
                chosen_blocks = mx.argpartition(-block_scores, k_blocks - 1, axis=-1)[
                    ..., :k_blocks
                ]
                reachable = (
                    mx.take_along_axis(block_scores, chosen_blocks, axis=-1) > -mx.inf
                )
                if length <= 8:
                    offsets = mx.arange(block, dtype=mx.int32)
                    cand_idx = (
                        chosen_blocks.astype(mx.int32)[..., :, None] * block + offsets
                    ).reshape(batch, length, k_blocks * block)
                    reach_exp = mx.repeat(reachable, block, axis=-1)
                    candidates = mx.where(
                        reach_exp & (cand_idx < num_keys), cand_idx, -1
                    ).astype(mx.int32)
                else:
                    cand_mask = mx.zeros(block_scores.shape, dtype=mx.bool_)
                    cand_mask = mx.put_along_axis(
                        cand_mask, chosen_blocks, reachable, axis=-1
                    )
                    candidates = mx.repeat(cand_mask, block, axis=-1)[..., :num_keys]
        elif candidates is not None:
            scores = mx.where(candidates, scores, -mx.inf)

        k = min(self.index_topk, num_keys)
        chosen = mx.argpartition(-scores, k - 1, axis=-1)[..., :k].astype(mx.int32)
        return mx.where(chosen < lens[None], chosen, -1), candidates


SharedState = dict[str, mx.array | None]


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, layer_id: int):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.head_dim = args.head_dim
        self.rope_dim = args.qk_rope_head_dim
        self.o_groups = args.o_groups
        ratios = args.compress_ratios
        self.ratio = int(ratios[layer_id]) if layer_id < len(ratios) else 0
        self.is_kv_source = layer_id in args.kv_source_layer_ids
        self.is_index_source = layer_id in args.index_source_layer_ids
        self.q_a_proj = nn.Linear(args.hidden_size, args.q_lora_rank, bias=False)
        self.q_a_norm = nn.RMSNorm(args.q_lora_rank, eps=args.rms_norm_eps)
        self.q_b_proj = nn.Linear(
            args.q_lora_rank, args.num_attention_heads * args.head_dim, bias=False
        )
        self.kv_proj = nn.Linear(args.hidden_size, args.head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(args.head_dim, eps=args.rms_norm_eps)
        # wo_a is block diagonal: one projection per output group.
        self.o_a_proj = SwitchLinear(
            args.num_attention_heads * args.head_dim // args.o_groups,
            args.o_lora_rank,
            args.o_groups,
            bias=False,
        )
        self.o_b_proj = nn.Linear(
            args.o_groups * args.o_lora_rank, args.hidden_size, bias=False
        )
        self.sinks = mx.zeros((args.num_attention_heads,), dtype=mx.float32)
        self._group_ids = mx.arange(args.o_groups)[None]
        self._local_o_a_spans: list[tuple[int, int]] | None = None
        self.local_o_a_projs: list[nn.Module] | None = None
        self._attn_sharding_group: mx.distributed.Group | None = None
        if self.is_kv_source:
            self.compressor = Compressor(args, layer_id)
        if self.is_index_source:
            self.indexer = Indexer(args, layer_id)
        if self.ratio:
            # layers with compressed KV: compress_rope_theta with YaRN
            self.rope = RoPE(
                args.qk_rope_head_dim, args.compress_rope_theta, args.rope_scaling
            )
        else:
            # window-only layers: rope_theta, no YaRN
            self.rope = RoPE(args.qk_rope_head_dim, args.rope_theta, None)

    def __call__(
        self,
        x: mx.array,
        *,
        start_pos: int,
        window_idx: mx.array,
        cache: LayerCache,
        shared: SharedState,
    ) -> mx.array:
        batch, length, _ = x.shape
        q_residual = self.q_a_norm(self.q_a_proj(x))
        q = self.q_b_proj(q_residual).reshape(
            batch, length, self.num_heads, self.head_dim
        )
        q = _apply_rope(q, self.rope, rope_dim=self.rope_dim, offset=start_pos)

        kv_raw = self.kv_proj(x)
        kv = kv_norm_rope_fp8_fast(
            kv_raw,
            self.kv_norm.weight,
            self.rope._inv_freq,  # pyright: ignore[reportPrivateUsage]
            eps=self.kv_norm.eps,
            rope_dim=self.rope_dim,
            offset=start_pos,
        )
        if kv is None:
            kv = self.kv_norm(kv_raw)
            kv = _apply_rope(kv, self.rope, rope_dim=self.rope_dim, offset=start_pos)
            kv = fake_quant_fp8(kv, 32)
        kvs = [cache.update_window(kv)]
        indices = [window_idx]
        if self.ratio:
            if self.is_kv_source:
                self._compress(x, start_pos=start_pos, cache=cache, shared=shared)
            if self.is_index_source:
                topk, candidates = self.indexer.select(
                    x,
                    q_residual,
                    index_k=shared.get("index_k"),
                    candidates=shared.get("candidates"),
                    rope=self.rope,
                    start_pos=start_pos,
                )
                shared["topk_idx"] = topk
                if self.indexer.is_candidate_source:
                    shared["candidates"] = candidates
            compressed = shared.get("compress_kv")
            topk_idx = shared.get("topk_idx")
            if (
                compressed is not None
                and topk_idx is not None
                and topk_idx.shape[-1] > 0
            ):
                kvs.append(compressed)
                indices.append(topk_idx)

        output = _sparse_attention(
            q,
            kvs,
            indices,
            sinks=self.sinks,
            scale=1.0 / math.sqrt(self.head_dim),
            rope=self.rope,
            rope_dim=self.rope_dim,
            start_pos=start_pos,
        )
        if self._local_o_a_spans is not None and self.local_o_a_projs is not None:
            group_latents = [
                proj(output[:, :, h0:h1, :].reshape(batch, length, -1))
                for (h0, h1), proj in zip(
                    self._local_o_a_spans, self.local_o_a_projs, strict=True
                )
            ]
            combined = (
                group_latents[0]
                if len(group_latents) == 1
                else mx.concatenate(group_latents, axis=-1)
            )
            out = self.o_b_proj(combined)
            if self._attn_sharding_group is not None:
                out = mx.distributed.all_sum(out, group=self._attn_sharding_group)
            return out
        output = output.reshape(batch * length, self.o_groups, 1, -1)
        output = cast(mx.array, self.o_a_proj(output, self._group_ids))
        return self.o_b_proj(output.reshape(batch, length, -1))

    def _compress(
        self, x: mx.array, *, start_pos: int, cache: LayerCache, shared: SharedState
    ) -> None:
        """Add the new compressed KV and index keys to the cache, and share them."""
        latent, first = self.compressor.pool(x, start_pos, cache)
        if latent is not None:
            kv = _apply_rope(
                latent,
                self.rope,
                rope_dim=self.rope_dim,
                offset=first,
                scale=self.ratio,
            )
            kv = fake_quant_fp4(kv, block_size=16, e4m3_scale=True)
            cache.append_compress_kv(kv)
            if self.is_index_source:
                k = self.indexer.k_norm(self.indexer.k_proj(latent))
                k = _apply_rope(
                    k, self.rope, rope_dim=self.rope_dim, offset=first, scale=self.ratio
                )
                k = fake_quant_fp4(k, block_size=32)
                cache.append_index_k(k)
        shared["compress_kv"] = cache.compress_kv
        if self.is_index_source:
            shared["index_k"] = cache.index_k


# ---------------------------------------------------------------------------------------
# MoE


class DeepseekV41SwiGLU(nn.Module):
    """DeepSeek-V4.1's clamped SwiGLU activation."""

    def __init__(self, limit: float):
        super().__init__()
        self.limit = limit

    def __call__(self, up: mx.array, gate: mx.array) -> mx.array:
        fast = clamped_swiglu_fast(up, gate, self.limit)
        if fast is not None:
            return fast
        dtype = up.dtype
        gate = gate.astype(mx.float32)
        up = up.astype(mx.float32)
        if self.limit > 0:
            gate = mx.minimum(gate, self.limit)
            up = mx.clip(up, -self.limit, self.limit)
        return (nn.silu(gate) * up).astype(dtype)


class SharedMLP(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.gate_proj = nn.Linear(
            args.hidden_size, args.moe_intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            args.hidden_size, args.moe_intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            args.moe_intermediate_size, args.hidden_size, bias=False
        )
        self.activation = DeepseekV41SwiGLU(args.swiglu_limit)
        self.gate_up_proj: nn.Module | None = None
        self._fused_mid: int = 0

    def fuse_fp8(self) -> None:
        """Fuse gate_proj + up_proj into one projection (native MLX mxfp8 or FastFP8)."""
        g = _maybe_fast_fp8(self.gate_proj)
        u = _maybe_fast_fp8(self.up_proj)
        self.down_proj = _maybe_fast_fp8(self.down_proj)
        if (
            isinstance(g, FastFP8Linear)
            and isinstance(u, FastFP8Linear)
            and g.weight.shape[0] % 32 == 0
        ):
            self._fused_mid = int(g.weight.shape[0])
            self.gate_up_proj = FastFP8Linear.concat_rows([g, u])
            self.gate_proj = None  # type: ignore[assignment]
            self.up_proj = None  # type: ignore[assignment]
        elif (
            isinstance(g, nn.QuantizedLinear)
            and isinstance(u, nn.QuantizedLinear)
            and g.bits == u.bits
            and g.mode == u.mode
            and g.group_size == u.group_size
            and getattr(g, "bias", None) is None
            and getattr(u, "bias", None) is None
        ):
            self._fused_mid = int(g.weight.shape[0])
            pack = 32 // g.bits
            in_dim = int(g.weight.shape[1]) * pack
            fused = nn.QuantizedLinear(
                in_dim,
                self._fused_mid * 2,
                bias=False,
                group_size=g.group_size,
                bits=g.bits,
                mode=g.mode,
            )
            fused.weight = mx.concatenate([g.weight, u.weight], axis=0)
            fused.scales = mx.concatenate([g.scales, u.scales], axis=0)
            if (
                hasattr(g, "biases")
                and g.biases is not None
                and hasattr(u, "biases")
                and u.biases is not None
            ):
                fused.biases = mx.concatenate([g.biases, u.biases], axis=0)
            self.gate_up_proj = fused
            self.gate_proj = None  # type: ignore[assignment]
            self.up_proj = None  # type: ignore[assignment]
        else:
            self.gate_proj = g
            self.up_proj = u

    def __call__(self, x: mx.array) -> mx.array:
        if self.gate_up_proj is not None:
            gu = self.gate_up_proj(x)
            gate = gu[..., : self._fused_mid]
            up = gu[..., self._fused_mid :]
            hidden = self.activation(up, gate)
        else:
            hidden = self.activation(self.up_proj(x), self.gate_proj(x))
        return self.down_proj(hidden.astype(x.dtype))


class Router(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.weight = mx.zeros(
            (args.n_routed_experts, args.hidden_size), dtype=mx.float32
        )
        self.e_score_correction_bias = mx.zeros(
            (args.n_routed_experts,), dtype=mx.float32
        )
        self.top_k = args.num_experts_per_tok
        self.score_func = args.scoring_func
        self.gate_temp = args.gate_temp
        self.norm_topk_prob = args.norm_topk_prob
        self.route_scale = args.routed_scaling_factor

    def route(self, x: mx.array) -> tuple[mx.array, mx.array]:
        fast = router_bf16_topk_fast(
            x,
            self.weight,
            self.e_score_correction_bias,
            score_func=self.score_func,
            gate_temp=self.gate_temp,
            top_k=self.top_k,
            norm_topk_prob=self.norm_topk_prob,
            route_scale=self.route_scale,
        )
        if fast is not None:
            return fast
        # Large prefill fallback: avoid casting [E, H] BF16 weights to FP32 every layer
        if self.weight.dtype == mx.bfloat16:
            logits = (x.astype(mx.bfloat16) @ self.weight.T).astype(mx.float32)
        else:
            logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        logits = logits / self.gate_temp
        if self.score_func == "sigmoid":
            scores = mx.sigmoid(logits)
        elif self.score_func == "softmax":
            scores = mx.softmax(logits, axis=-1, precise=True)
        else:
            scores = mx.sqrt(nn.softplus(logits))
        # the bias picks the experts; the weights come from the unbiased scores
        biased = scores + self.e_score_correction_bias
        chosen = mx.argpartition(-biased, self.top_k - 1, axis=-1)[..., : self.top_k]
        weights = mx.take_along_axis(scores, chosen, axis=-1)
        if self.norm_topk_prob and self.top_k > 1:
            weights = weights / (mx.sum(weights, axis=-1, keepdims=True) + 1e-20)
        return chosen, weights * self.route_scale


class Experts(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.switch_mlp = SwitchGLU(
            args.hidden_size,
            args.moe_intermediate_size,
            args.n_routed_experts,
            activation=DeepseekV41SwiGLU(args.swiglu_limit),
        )

    def __call__(self, x: mx.array, indices: mx.array, weights: mx.array) -> mx.array:
        routed = self.switch_mlp(x, indices)
        return mx.sum(
            routed.astype(mx.float32) * weights[..., None].astype(mx.float32), axis=1
        )


class MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.gate = Router(args)
        self.experts = Experts(args)
        self.shared_experts = SharedMLP(args)
        self.dim = args.hidden_size
        self.sharding_group: mx.distributed.Group | None = None
        self._ane_shared: Any = None

    def __call__(self, x: mx.array) -> mx.array:
        if self.sharding_group is not None:
            x = sum_gradients(self.sharding_group)(x)
        shape = x.shape
        flat = x.reshape(-1, self.dim)
        indices, weights = self.gate.route(flat)
        routed_raw = self.experts.switch_mlp(flat, indices)
        shared_out: mx.array | None = None
        if flat.shape[0] == 512 and x.dtype == mx.bfloat16:
            if self._ane_shared is None:
                from .ane_offload import ANESharedMLP

                self._ane_shared = ANESharedMLP(self.shared_experts, seq_len=512)
            if self._ane_shared.maybe_prepare():
                x_f16_t = flat.T.astype(mx.float16)
                mx.eval(x_f16_t)
                mx.async_eval(routed_raw)
                shared_out = self._ane_shared.execute_from_f16_t(x_f16_t, x.dtype)
        if shared_out is None:
            shared_out = self.shared_experts(flat)
        fused = moe_weighted_sum_add_shared_fast(
            routed_raw, weights, shared_out.astype(routed_raw.dtype)
        )
        if fused is not None:
            out = fused.astype(x.dtype)
        else:
            routed = mx.sum(
                routed_raw.astype(mx.float32) * weights[..., None].astype(mx.float32),
                axis=1,
            )
            out = (routed + shared_out.astype(mx.float32)).astype(x.dtype)
        if self.sharding_group is not None:
            out = mx.distributed.all_sum(out, group=self.sharding_group)
        return mx.reshape(out, shape)


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_id: int):
        super().__init__()
        self.layer_idx = layer_id
        self.self_attn = Attention(args, layer_id)
        self.mlp = MoE(args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.attn_hc = HyperConnection(args)
        self.ffn_hc = HyperConnection(args)
        self.engram: Engram | None = (
            Engram(args, args.engram_layer_ids.index(layer_id))
            if layer_id in args.engram_layer_ids
            else None
        )

    def forward(
        self,
        streams: mx.array,
        pre_mix: mx.array,
        *,
        inputs: mx.array,
        start_pos: int,
        window_idx: mx.array,
        cache: LayerCache,
        shared: SharedState,
    ) -> tuple[mx.array, mx.array]:
        if self.engram is not None:
            streams = self.engram(streams, inputs, cache)
        # The mix a sublayer computes is used by the next one.
        attn_pre, attn_post, attn_comb = self.attn_hc.mixes(streams)
        h = _collapse_norm(streams, pre_mix, self.input_layernorm)
        h = self.self_attn(
            h, start_pos=start_pos, window_idx=window_idx, cache=cache, shared=shared
        )
        streams = _expand(h, streams, attn_post, attn_comb)

        ffn_pre, ffn_post, ffn_comb = self.ffn_hc.mixes(streams)
        h = self.mlp(_collapse_norm(streams, attn_pre, self.post_attention_layernorm))
        streams = _expand(h, streams, ffn_post, ffn_comb)
        return streams, ffn_pre


# ---------------------------------------------------------------------------------------
# State shared between pipeline stages


def _shared_reads(args: ModelArgs, layer: int) -> dict[str, int]:
    """The shared state a layer reads, as {key: the layer that writes it}."""
    ratios = args.compress_ratios
    if layer >= len(ratios) or not ratios[layer]:
        return {}
    kv, index = set(args.kv_source_layer_ids), set(args.index_source_layer_ids)

    def last(match: Callable[[int], bool]) -> int | None:
        return max((j for j in range(layer + 1) if match(j)), default=None)

    reads = {"compress_kv": last(lambda j: j in kv and bool(ratios[j]))}
    if layer in index:
        reads["index_k"] = last(lambda j: j in kv and j in index)
        source = args.candidate_source_layer_id
        if 0 <= source < layer and args.candidate_topk_blocks > 0:
            reads["candidates"] = source
    else:
        reads["topk_idx"] = last(lambda j: j in index)
    return {key: source for key, source in reads.items() if source is not None}


def _crossing(args: ModelArgs, boundary: int) -> dict[str, int]:
    """The shared state that layers from `boundary` on read from layers before it."""
    crossing: dict[str, int] = {}
    for layer in range(boundary, args.num_hidden_layers):
        for key, source in _shared_reads(args, layer).items():
            if source < boundary:
                crossing[key] = source
    return crossing


def _entries(args: ModelArgs, source: int | None, position: int) -> int:
    return position // args.compress_ratios[source] if source is not None else 0


def _index_keys(args: ModelArgs, layer: int, position: int) -> int:
    return _entries(args, _shared_reads(args, layer).get("index_k"), position)


_CACHE_FIELDS = ("compress_kv", "index_k")
Layout = list[tuple[str, tuple[int, ...], mx.Dtype]]


def _layout(
    args: ModelArgs,
    crossing: dict[str, int],
    batch: int,
    length: int,
    start_pos: int,
    dtype: mx.Dtype,
) -> Layout:
    """The parts of the message at a stage boundary, as (key, shape, dtype). Compressed
    KV and index keys take the streams' dtype: the next stage cannot know the dtype the
    stage before makes them in."""
    end = start_pos + length
    layout: Layout = [
        ("streams", (batch, length, args.hc_mult, args.hidden_size), dtype),
        ("pre_mix", (batch, length, args.hc_mult), mx.float32),
    ]
    for key, source in crossing.items():
        if key in _CACHE_FIELDS:
            # Only the new entries: the next stage keeps the earlier ones.
            new = _entries(args, source, end) - _entries(args, source, start_pos)
            width = args.head_dim if key == "compress_kv" else args.index_head_dim
            layout.append((key, (batch, new, width), dtype))
        elif key == "candidates":
            # One flag for each candidate block.
            block = args.candidate_block_size
            blocks = (_index_keys(args, source, end) + block - 1) // block
            layout.append((key, (batch, length, blocks), mx.bool_))
        else:
            topk = min(args.index_topk, _index_keys(args, source, end))
            layout.append((key, (batch, length, topk), mx.int32))
    return layout


# A view at a byte offset that is not a multiple of its item size reads the wrong bytes,
# so each part of a message starts at a multiple of 8 bytes.
_ALIGN = 8


def _nbytes(shape: tuple[int, ...], dtype: mx.Dtype) -> int:
    size = math.prod(shape) * dtype.size
    return (size + _ALIGN - 1) // _ALIGN * _ALIGN


def _pack(parts: list[mx.array]) -> mx.array:
    """All parts in one byte array: two sends can run in a different order than the two
    receives on the other rank."""
    data: list[mx.array] = []
    for part in parts:
        flat = part.view(mx.uint8).reshape(-1)
        pad = _nbytes(part.shape, part.dtype) - flat.size
        data.append(mx.pad(flat, (0, pad)) if pad else flat)
    return mx.concatenate(data)


def _unpack(packed: mx.array, layout: Layout) -> dict[str, mx.array]:
    parts: dict[str, mx.array] = {}
    start = 0
    for key, shape, dtype in layout:
        data = packed[start : start + math.prod(shape) * dtype.size]
        parts[key] = data.reshape(*shape[:-1], shape[-1] * dtype.size).view(dtype)
        start += _nbytes(shape, dtype)
    return parts


@dataclass
class PipelineStage:
    """Where a rank sits in a pipeline: its layers [start, end) and its neighbours."""

    group: mx.distributed.Group
    start: int
    end: int
    previous_rank: int | None  # runs the layers before `start`
    next_rank: int | None  # runs the layers from `end`
    last_rank: int  # runs the final layer
    shared_in: dict[str, int] = field(default_factory=dict[str, int])
    shared_out: dict[str, int] = field(default_factory=dict[str, int])


class TextModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers: list[DecoderLayer | None] = [
            DecoderLayer(args, i) for i in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.args = args
        self._stage: PipelineStage | None = None
        # Set by Model.shard for tensor parallelism.
        self.tensor_group: mx.distributed.Group | None = None
        self._has_sharded_engram: bool = False

    @property
    def pipeline_layers(self) -> list[DecoderLayer]:
        return [layer for layer in self.layers if layer is not None]

    def set_pipeline_stage(self, stage: PipelineStage) -> None:
        """Keep layers [stage.start, stage.end) only. The others become None, so the kept
        ones keep their indices for weight loading."""
        stage.shared_in = _crossing(self.args, stage.start)
        stage.shared_out = _crossing(self.args, stage.end)
        self._stage = stage
        self.layers = [
            layer if stage.start <= i < stage.end else None
            for i, layer in enumerate(self.layers)
        ]

    def make_cache(self) -> list[LayerCache]:
        return [LayerCache(self.args.sliding_window) for _ in self.pipeline_layers]

    def _receive(
        self,
        stage: PipelineStage,
        like: mx.array,
        start_pos: int,
        cache: LayerCache,
        shared: SharedState,
    ) -> tuple[mx.array, mx.array]:
        """Receive the streams and pre_mix, and put the shared state in `shared`."""
        assert stage.previous_rank is not None
        batch, length = like.shape[:2]
        layout = _layout(
            self.args, stage.shared_in, batch, length, start_pos, like.dtype
        )
        size = sum(_nbytes(shape, dtype) for _, shape, dtype in layout)
        packed = mx.distributed.recv(
            (size,), mx.uint8, stage.previous_rank, group=stage.group
        )
        # Evaluate the receive on its own: a rank waiting for the previous stage must not
        # wait inside a GPU command buffer.
        mx.eval(packed)
        parts = _unpack(packed, layout)
        streams = parts.pop("streams")
        pre_mix = parts.pop("pre_mix")
        for key, part in parts.items():
            if key in _CACHE_FIELDS:
                # The first layer never writes this field, so it keeps the entries of the
                # source in the stage before.
                if part.shape[1]:
                    current = cast(mx.array | None, getattr(cache, key))
                    setattr(cache, key, _append(current, part))
                shared[key] = cast(mx.array | None, getattr(cache, key))
            elif key == "candidates":
                keys = _index_keys(self.args, stage.shared_in[key], start_pos + length)
                mask = mx.repeat(part, self.args.candidate_block_size, axis=-1)
                shared[key] = mask[..., :keys] if keys else None
            else:
                shared[key] = part
        return streams, pre_mix

    def _send(
        self,
        stage: PipelineStage,
        streams: mx.array,
        pre_mix: mx.array,
        start_pos: int,
        shared: SharedState,
    ) -> mx.array:
        """Send the streams, pre_mix and the shared state the next stages read."""
        assert stage.next_rank is not None
        batch, length = streams.shape[:2]
        layout = _layout(
            self.args, stage.shared_out, batch, length, start_pos, streams.dtype
        )
        state: SharedState = {**shared, "streams": streams, "pre_mix": pre_mix}
        parts: list[mx.array] = []
        for key, shape, dtype in layout:
            part = state.get(key)
            if part is None:
                # Not written yet, so the layout has no entries either.
                part = mx.zeros(shape, dtype)
            elif key in _CACHE_FIELDS:
                # It holds all entries so far; send only the new ones.
                part = part[:, part.shape[1] - shape[1] :]
            elif key == "candidates":
                part = part[..., :: self.args.candidate_block_size]
            if tuple(part.shape) != shape or part.dtype != dtype:
                raise ValueError(
                    f"The next pipeline stage expects {key} as {dtype} {shape}, "
                    f"not {part.dtype} {part.shape}."
                )
            parts.append(part)
        packed = _pack(parts)
        mx.eval(packed)
        sent = mx.distributed.send(packed, stage.next_rank, group=stage.group)
        mx.eval(sent)
        return sent

    def _forward_core(
        self,
        inputs: mx.array,
        cache: list[LayerCache] | None = None,
        capture_layer_ids: tuple[int, ...] = (),
    ) -> tuple[mx.array, list[mx.array]]:
        h = self.embed_tokens(inputs)
        batch, length, _ = h.shape
        layers = self.pipeline_layers
        caches = cache if cache is not None else self.make_cache()
        start_pos = caches[0].offset
        # Every layer's window holds the same rows, so all use the same indices.
        window = caches[0].window
        previous = 0 if window is None else window.shape[1]
        window_idx = _window_indices(
            previous=previous, length=length, window=self.args.sliding_window
        )
        window_idx = mx.broadcast_to(window_idx, (batch, *window_idx.shape))

        streams = mx.broadcast_to(
            h[:, :, None, :], (batch, length, self.args.hc_mult, self.args.hidden_size)
        )
        pre_mix = mx.zeros((batch, length, self.args.hc_mult), dtype=mx.float32)
        pre_mix[..., 0] = 1.0
        shared: SharedState = {}
        stage = self._stage
        if stage is not None and stage.previous_rank is not None:
            streams, pre_mix = self._receive(
                stage, streams, start_pos, caches[0], shared
            )

        capture_set = set(capture_layer_ids)
        captured: list[mx.array] = []
        for layer, layer_cache in zip(layers, caches, strict=True):
            if capture_set and layer.layer_idx in capture_set:
                captured.append(streams.mean(axis=2))
            streams, pre_mix = layer.forward(
                streams,
                pre_mix,
                inputs=inputs,
                start_pos=start_pos,
                window_idx=window_idx,
                cache=layer_cache,
                shared=shared,
            )

        if (
            self.tensor_group is not None
            and not self._has_sharded_engram
            and self.args.engram_tables == "host"
            and (
                length > 16
                or start_pos < 2
                or os.environ.get("EXO_ENGRAM_BARRIER_ALWAYS", "0") == "1"
            )
        ):
            # Only for disk-backed host engrams (never when 6-way GPU-sharded).
            # Always drain queued GPU collectives on the active stream BEFORE any
            # scalar sync so a 4-byte CPU all_sum can never race an in-flight GPU all_sum.
            mx.eval(streams)
            mx.eval(
                mx.distributed.all_sum(
                    mx.array(1.0),
                    group=self.tensor_group,
                    stream=mx.default_stream(mx.Device(mx.cpu)),
                )
            )
        if stage is not None and stage.next_rank is not None:
            sent = self._send(stage, streams, pre_mix, start_pos, shared)
            streams, pre_mix = mx.depends([streams, pre_mix], sent)
            last_window = caches[-1].window
            if last_window is not None:
                caches[-1].window = mx.depends(last_window, sent)
        out = _collapse(streams, pre_mix)
        if stage is not None and stage.group.size() > 1:
            # Every rank needs the last stage's output.
            gathered = mx.distributed.all_gather(out, group=stage.group)
            out = gathered[stage.last_rank * batch : (stage.last_rank + 1) * batch]
        return self.norm(out), captured

    def __call__(
        self, inputs: mx.array, cache: list[LayerCache] | None = None
    ) -> mx.array:
        out, _ = self._forward_core(inputs, cache)
        return out


# ---------------------------------------------------------------------------------------
# Checkpoint


_DROP_PREFIXES = ("vision.", "aligner.", "image_", "mtp.")
_EXPERT_KEY = r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)"
_EXPERT_PROJ = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
_RENAMES = (
    (".attn.", ".self_attn."),
    (".ffn.", ".mlp."),
    (".attn_norm.", ".input_layernorm."),
    (".ffn_norm.", ".post_attention_layernorm."),
    (".hc_attn_", ".attn_hc."),
    (".hc_ffn_", ".ffn_hc."),
    (".attn_sink", ".sinks"),
    (".wq_a.", ".q_a_proj."),
    (".wq_b.", ".q_b_proj."),
    (".wkv.", ".kv_proj."),
    (".wgate.", ".gate_proj."),
    (".wo_a.", ".o_a_proj."),
    (".wo_b.", ".o_b_proj."),
    (".q_norm.", ".q_a_norm."),
    (".compressor.norm.", ".compressor.kv_norm."),
    (".indexer.wk.", ".indexer.k_proj."),
    (".gate.bias", ".gate.e_score_correction_bias"),
    (".shared_experts.w1.", ".shared_experts.gate_proj."),
    (".shared_experts.w2.", ".shared_experts.down_proj."),
    (".shared_experts.w3.", ".shared_experts.up_proj."),
)


def _rename(key: str) -> str:
    """Map one DeepSeek checkpoint name to its MLX name."""
    if key == "head.weight":
        return "lm_head.weight"
    if key == "embed.weight":
        return "model.embed_tokens.weight"
    key = f"model.{key}"
    for old, new in _RENAMES:
        key = key.replace(old, new)
    # the engram's wkv was renamed with the attention's: restore it
    return key.replace(".engram.kv_proj.", ".engram.wkv.")


def _repack(weight: mx.array, scale: mx.array) -> tuple[mx.array, mx.array]:
    """An fp8 or fp4 weight and its ue8m0 scale in MLX's mxfp8 / mxfp4 layout."""
    if scale.dtype != mx.uint8:
        scale = (mx.log2(scale.astype(mx.float32)) + 127).astype(mx.uint8)
    if scale.shape[-2] != weight.shape[-2]:
        # fp8 keeps one scale per 32x32 tile, MLX one per output row.
        scale = mx.repeat(scale, 32, axis=-2)[..., : weight.shape[-2], :]
    return weight.view(mx.uint32), scale


def _shard_groups(_path: str, _weight: mx.array) -> int:
    """o_a_proj's weight is [groups, rank, in]: split it by group."""
    return 0


def _maybe_fast_fp8(layer: nn.Module) -> nn.Module:
    """Replace an mxfp8 QuantizedLinear with FastFP8Linear when explicitly opted in.

    MLX 0.31.1's native mxfp8 quantized_matmul is ~1.9-2.4x faster on M3 Ultra than
    the custom FastFP8Linear kernel, so default EXO_FAST_FP8 to '0'.
    """
    if os.environ.get("EXO_FAST_FP8", "0") != "1":
        return layer
    if (
        isinstance(layer, nn.QuantizedLinear)
        and layer.bits == 8
        and layer.mode == "mxfp8"
        and layer.group_size == 32
    ):
        return FastFP8Linear.from_quantized_linear(layer)
    return layer


def _slice_linear_rows(layer: nn.Module, row_start: int, row_end: int) -> nn.Module:
    """Slice output rows [row_start:row_end] of Linear / QuantizedLinear / FastFP8Linear."""
    layer = _maybe_fast_fp8(layer)
    if isinstance(layer, FastFP8Linear):
        return layer.slice_rows(row_start, row_end)
    if isinstance(layer, nn.QuantizedLinear):
        out = nn.QuantizedLinear(
            layer.weight.shape[1] * (32 // layer.bits),
            row_end - row_start,
            bias=getattr(layer, "bias", None) is not None,
            group_size=layer.group_size,
            bits=layer.bits,
            mode=layer.mode,
        )
        out.weight = layer.weight[row_start:row_end]
        out.scales = layer.scales[row_start:row_end]
        if hasattr(layer, "biases") and layer.biases is not None:
            out.biases = layer.biases[row_start:row_end]
        if getattr(layer, "bias", None) is not None:
            out.bias = layer.bias[row_start:row_end]
        return out
    assert isinstance(layer, nn.Linear)
    out_lin = nn.Linear(
        layer.weight.shape[1],
        row_end - row_start,
        bias="bias" in layer,
    )
    out_lin.weight = layer.weight[row_start:row_end]
    if "bias" in layer:
        out_lin.bias = layer.bias[row_start:row_end]
    return out_lin


def _slice_linear_cols(layer: nn.Module, col_start: int, col_end: int) -> nn.Module:
    """Slice input columns [col_start:col_end] of Linear / QuantizedLinear / FastFP8Linear."""
    layer = _maybe_fast_fp8(layer)
    if isinstance(layer, FastFP8Linear):
        return layer.slice_cols(col_start, col_end)
    if isinstance(layer, nn.QuantizedLinear):
        pack = 32 // layer.bits
        out = nn.QuantizedLinear(
            col_end - col_start,
            layer.weight.shape[0],
            bias=getattr(layer, "bias", None) is not None,
            group_size=layer.group_size,
            bits=layer.bits,
            mode=layer.mode,
        )
        out.weight = layer.weight[:, col_start // pack : col_end // pack]
        out.scales = layer.scales[:, col_start // layer.group_size : col_end // layer.group_size]
        if hasattr(layer, "biases") and layer.biases is not None:
            out.biases = layer.biases[:, col_start // layer.group_size : col_end // layer.group_size]
        if getattr(layer, "bias", None) is not None:
            out.bias = layer.bias
        return out
    assert isinstance(layer, nn.Linear)
    out_lin = nn.Linear(
        col_end - col_start,
        layer.weight.shape[0],
        bias="bias" in layer,
    )
    out_lin.weight = layer.weight[:, col_start:col_end]
    if "bias" in layer:
        out_lin.bias = layer.bias
    return out_lin


def _extract_oa_slice(
    o_a_proj: nn.Module,
    group_idx: int,
    slot_start: int,
    slot_end: int,
    head_dim: int,
) -> nn.Module:
    """Extract exact [o_lora_rank, (slot_end-slot_start)*head_dim] projection for one output group."""
    c0 = slot_start * head_dim
    c1 = slot_end * head_dim
    if (
        isinstance(o_a_proj, QuantizedSwitchLinear)
        and o_a_proj.bits == 8
        and o_a_proj.mode == "mxfp8"
        and o_a_proj.group_size == 32
        and os.environ.get("EXO_FAST_FP8", "0") == "1"
    ):
        return FastFP8Linear.from_switch_slice(
            o_a_proj.weight,
            o_a_proj.scales,
            group_idx=group_idx,
            col_start=c0,
            col_end=c1,
        )
    if isinstance(o_a_proj, QuantizedSwitchLinear):
        pack = 32 // o_a_proj.bits
        w = o_a_proj.weight[group_idx, :, c0 // pack : c1 // pack]
        s = o_a_proj.scales[group_idx, :, c0 // o_a_proj.group_size : c1 // o_a_proj.group_size]
        ql = nn.QuantizedLinear(
            c1 - c0,
            int(w.shape[0]),
            bias=False,
            group_size=o_a_proj.group_size,
            bits=o_a_proj.bits,
            mode=o_a_proj.mode,
        )
        ql.weight = w
        ql.scales = s
        if hasattr(o_a_proj, "biases") and o_a_proj.biases is not None:
            ql.biases = o_a_proj.biases[
                group_idx, :, c0 // o_a_proj.group_size : c1 // o_a_proj.group_size
            ]
        return ql
    assert isinstance(o_a_proj, SwitchLinear)
    w = o_a_proj.weight[group_idx, :, c0:c1]
    lin = nn.Linear(c1 - c0, int(w.shape[0]), bias=False)
    lin.weight = w
    return lin


def _head_partition(total_heads: int, size: int, rank: int) -> tuple[int, int]:
    """Balanced head slice [h_start, h_end) across arbitrary world size (e.g. 64 across 6 -> 11,11,10,11,11,10)."""
    base, rem = divmod(total_heads, size)
    h_start = rank * base + min(rank, rem)
    h_end = h_start + base + (1 if rank < rem else 0)
    return h_start, h_end


class Model(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.args = config
        self.model_type = config.model_type
        self.model = TextModel(config)
        # float32, as the reference's ParallelHead: the logits come out in float32
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head_shard: mx.array | None = None
        self._lm_head_group: mx.distributed.Group | None = None
        self.lm_head_shard_vocab: int = 0
        self._lm_head_valid_mask: mx.array | None = None
        self.dspark_drafter: object | None = None

    def _compute_local_logits(self, out: mx.array) -> mx.array:
        """Compute this rank's local vocab shard logits [B, L, shard_vocab] in float32,
        masking padded slots on the final rank to -inf."""
        if self.lm_head_shard is not None:
            local = bf16_head_logits(out, self.lm_head_shard)
            if self._lm_head_valid_mask is not None:
                local = mx.where(
                    self._lm_head_valid_mask,
                    local,
                    mx.array(-float("inf"), dtype=mx.float32),
                )
            return local
        return out.astype(mx.float32) @ self.lm_head.weight.astype(mx.float32).T

    def distributed_argmax(self, local_logits: mx.array) -> mx.array:
        """Exact global argmax over vocab-sharded logits using one 40-byte/rank all_gather
        instead of gathering the full 2.58 MB vocabulary logits."""
        if (
            self.lm_head_shard is None
            or self._lm_head_group is None
            or self._lm_head_group.size() == 1
        ):
            return mx.argmax(local_logits, axis=-1).astype(mx.int32)
        group = self._lm_head_group
        size, rank = group.size(), group.rank()
        sv = self.lm_head_shard_vocab
        b, length = int(local_logits.shape[0]), int(local_logits.shape[1])
        local_idx = mx.argmax(local_logits, axis=-1).astype(mx.uint32)
        local_val = mx.take_along_axis(
            local_logits, local_idx[..., None], axis=-1
        )[..., 0].astype(mx.float32)
        global_idx = local_idx + mx.array(rank * sv, dtype=mx.uint32)
        packed = mx.stack([local_val.view(mx.uint32), global_idx], axis=-1)
        gathered = mx.distributed.all_gather(packed, group=group).reshape(
            size, b, length, 2
        )
        all_vals = gathered[..., 0].view(mx.float32)
        all_ids = gathered[..., 1].astype(mx.int32)
        best_rank = mx.argmax(all_vals, axis=0)
        return mx.take_along_axis(all_ids, best_rank[None, ...], axis=0)[0]

    def distributed_topk_and_lse(
        self, local_logits: mx.array, k: int = 64
    ) -> tuple[mx.array, mx.array]:
        """Exact global top-k log-probabilities (log_softmax) and token IDs over
        vocab-sharded logits using a single packed uint32 all_gather (~15 KB vs 2.58 MB).
        Returns (cand_logprobs [B, L, k], cand_ids [B, L, k])."""
        b, length, v = (
            int(local_logits.shape[0]),
            int(local_logits.shape[1]),
            int(local_logits.shape[2]),
        )
        k_eff = min(max(1, k), v)
        if (
            self.lm_head_shard is None
            or self._lm_head_group is None
            or self._lm_head_group.size() == 1
        ):
            lse = mx.logsumexp(local_logits, axis=-1, keepdims=True)
            if k_eff < v:
                part_ids = mx.argpartition(-local_logits, kth=k_eff - 1, axis=-1)[
                    ..., :k_eff
                ]
            else:
                part_ids = mx.broadcast_to(
                    mx.arange(v, dtype=mx.uint32)[None, None, :], (b, length, v)
                )
            part_vals = mx.take_along_axis(local_logits, part_ids, axis=-1)
            order = mx.argsort(-part_vals, axis=-1)
            top_ids = mx.take_along_axis(part_ids, order, axis=-1).astype(mx.int32)
            top_lps = mx.take_along_axis(part_vals, order, axis=-1) - lse
            return top_lps, top_ids

        group = self._lm_head_group
        size, rank = group.size(), group.rank()
        sv = self.lm_head_shard_vocab
        local_lse = mx.logsumexp(local_logits, axis=-1, keepdims=True).astype(
            mx.float32
        )
        if k_eff < v:
            local_ids = mx.argpartition(-local_logits, kth=k_eff - 1, axis=-1)[
                ..., :k_eff
            ].astype(mx.uint32)
        else:
            local_ids = mx.broadcast_to(
                mx.arange(v, dtype=mx.uint32)[None, None, :], (b, length, v)
            )
        local_vals = mx.take_along_axis(local_logits, local_ids, axis=-1).astype(
            mx.float32
        )
        global_ids = local_ids + mx.array(rank * sv, dtype=mx.uint32)
        # Pack [k_eff vals_u32, k_eff global_ids_u32, 1 lse_u32] into one collective
        packed = mx.concatenate(
            [local_vals.view(mx.uint32), global_ids, local_lse.view(mx.uint32)],
            axis=-1,
        )
        gathered = mx.distributed.all_gather(packed, group=group).reshape(
            size, b, length, 2 * k_eff + 1
        )
        all_vals = (
            gathered[..., :k_eff]
            .view(mx.float32)
            .transpose(1, 2, 0, 3)
            .reshape(b, length, size * k_eff)
        )
        all_ids = (
            gathered[..., k_eff : 2 * k_eff]
            .astype(mx.int32)
            .transpose(1, 2, 0, 3)
            .reshape(b, length, size * k_eff)
        )
        all_lse = gathered[..., 2 * k_eff].view(mx.float32)  # [size, B, L]
        global_lse = mx.logsumexp(all_lse, axis=0)[..., None]  # [B, L, 1]
        order = mx.argsort(-all_vals, axis=-1)[..., :k_eff]
        top_vals = mx.take_along_axis(all_vals, order, axis=-1)
        top_ids = mx.take_along_axis(all_ids, order, axis=-1)
        return top_vals - global_lse, top_ids

    def _compute_logits(self, out: mx.array) -> mx.array:
        if self.lm_head_shard is not None and self._lm_head_group is not None:
            local = bf16_head_logits(out, self.lm_head_shard)
            size = self._lm_head_group.size()
            if size == 1:
                return local[..., : self.args.vocab_size]
            gathered = mx.distributed.all_gather(local, group=self._lm_head_group)
            b, l, _ = out.shape
            sv = self.lm_head_shard_vocab
            return (
                gathered.reshape(size, b, l, sv)
                .transpose(1, 2, 0, 3)
                .reshape(b, l, size * sv)[..., : self.args.vocab_size]
            )
        if self.lm_head_shard is not None:
            return bf16_head_logits(out, self.lm_head_shard)[..., : self.args.vocab_size]
        return out.astype(mx.float32) @ self.lm_head.weight.astype(mx.float32).T

    def __call__(
        self, inputs: mx.array, cache: list[LayerCache] | None = None
    ) -> mx.array:
        out = self.model(inputs, cache)
        return self._compute_logits(out)

    def forward_with_hidden(
        self,
        inputs: mx.array,
        cache: list[LayerCache] | None = None,
        capture_layer_ids: tuple[int, ...] = (),
    ) -> tuple[mx.array, list[mx.array]]:
        out, captured = self.model._forward_core(
            inputs, cache, capture_layer_ids=capture_layer_ids
        )
        return self._compute_logits(out), captured

    def forward_hidden_and_local_logits(
        self,
        inputs: mx.array,
        cache: list[LayerCache] | None = None,
        capture_layer_ids: tuple[int, ...] = (),
    ) -> tuple[mx.array, list[mx.array]]:
        out, captured = self.model._forward_core(
            inputs, cache, capture_layer_ids=capture_layer_ids
        )
        return self._compute_local_logits(out), captured

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.pipeline_layers

    def make_cache(self) -> list[LayerCache]:
        return self.model.make_cache()

    def load_engram(self, model_path: Path) -> None:
        """Attach what the engram layers need besides their weights: the hashing (from the
        tokenizer's compressed token map) and, for host tables, the memory maps into the
        checkpoint."""
        engrams = [layer.engram for layer in self.layers if layer.engram is not None]
        if not engrams:
            return
        token_map, vocab = build_compressed_token_map(model_path / "tokenizer.json")
        if vocab != self.args.engram_compressed_vocab_size:
            raise ValueError(
                f"The tokenizer compresses to {vocab} ids where the config expects "
                f"{self.args.engram_compressed_vocab_size}: the engram hashes would not "
                "match the tables."
            )
        layout = EngramLayout.from_args(self.args)
        group = self.model.tensor_group
        use_sharded_ram = False
        host_engrams = [e for e in engrams if not e.embed.on_device]
        if (
            host_engrams
            and group is not None
            and os.environ.get("EXO_ENGRAM_RAM", "1") != "0"
        ):
            world = group.size()
            total_shard_bytes = sum(
                ((e.embed.num_rows + world - 1) // world)
                * (e.embed.dim + e.embed.dim // 32)
                for e in host_engrams
            )
            max_ws = int(
                mx.metal.device_info().get("max_recommended_working_set_size", 0)
            )
            local_ok = 1 if (max_ws > 0 and total_shard_bytes <= int(0.35 * max_ws)) else 0
            if world > 1:
                agree = mx.distributed.all_sum(
                    mx.array([local_ok], dtype=mx.float32), group=group
                )
                mx.eval(agree)
                use_sharded_ram = bool(int(round(float(agree.item()))) == world)
            else:
                use_sharded_ram = local_ok == 1

        t0 = time.perf_counter()
        for engram in engrams:
            hasher = NgramHasher(
                layout,
                engram.layer_index,
                token_map,
                vocab,
                self.args.engram_pad_token_id,
            )
            table = None
            if not engram.embed.on_device:
                layer_id = self.args.engram_layer_ids[engram.layer_index]
                w_key = f"layers.{layer_id}.engram.embed.weight"
                s_key = f"layers.{layer_id}.engram.embed.scale"
                if use_sharded_ram and group is not None:
                    engram.embed.load_sharded_device(model_path, w_key, s_key, group)
                else:
                    table = HostEngramTable.open(model_path, w_key, s_key)
            engram.attach(hasher, table)
        if use_sharded_ram and group is not None:
            self.model._has_sharded_engram = True
            elapsed = time.perf_counter() - t0
            gb = sum(
                sum(c.nbytes for c in (e.embed._shard_weights or []))  # pyright: ignore[reportPrivateUsage]
                + sum(c.nbytes for c in (e.embed._shard_scales or []))  # pyright: ignore[reportPrivateUsage]
                for e in host_engrams
            ) / (1024**3)
            logger.info(
                f"Engram: loaded {len(host_engrams)} tables into {group.size()}-way sharded GPU RAM "
                f"({gb:.1f} GB/rank) in {elapsed:.2f}s"
            )

    def optimize_fp8(self) -> None:
        """Fuse shared MLP gate+up projections (and optionally convert FP8 layers if EXO_FAST_FP8=1)."""
        for layer in self.layers:
            attn = layer.self_attn
            attn.q_a_proj = _maybe_fast_fp8(attn.q_a_proj)  # type: ignore[assignment]
            attn.q_b_proj = _maybe_fast_fp8(attn.q_b_proj)  # type: ignore[assignment]
            attn.kv_proj = _maybe_fast_fp8(attn.kv_proj)  # type: ignore[assignment]
            attn.o_b_proj = _maybe_fast_fp8(attn.o_b_proj)  # type: ignore[assignment]
            if hasattr(attn, "compressor"):
                attn.compressor.kv_proj = _maybe_fast_fp8(attn.compressor.kv_proj)  # type: ignore[assignment]
                if hasattr(attn.compressor, "gate_proj"):
                    attn.compressor.gate_proj = _maybe_fast_fp8(attn.compressor.gate_proj)  # type: ignore[assignment]
            if hasattr(attn, "indexer"):
                attn.indexer.q_b_proj = _maybe_fast_fp8(attn.indexer.q_b_proj)  # type: ignore[assignment]
                attn.indexer.weights_proj = _maybe_fast_fp8(attn.indexer.weights_proj)  # type: ignore[assignment]
                if hasattr(attn.indexer, "k_proj"):
                    attn.indexer.k_proj = _maybe_fast_fp8(attn.indexer.k_proj)  # type: ignore[assignment]
            if layer.engram is not None:
                layer.engram.wkv = _maybe_fast_fp8(layer.engram.wkv)  # type: ignore[assignment]
            layer.mlp.shared_experts.fuse_fp8()

    def shard(self, group: mx.distributed.Group) -> None:
        """Arbitrary-world-size tensor parallelism (1, 2, 3, 4, 6, 8, ... ranks):
        - Attention heads partitioned cleanly across ranks (e.g. 64 across 6 -> 11,11,10,11,11,10)
          with exact per-group o_a_proj head slices and <=2 active o_b_proj groups + single all_sum
          (zero extra collective vs whole-group sharding, 3.88x less attention weight reads on 6 Macs).
        - MoE routed & shared experts sharded along intermediate dim (2304 = 72 * 32) with fused
          shared_experts gate+up FastFP8Linear.
        - Vocab-sharded lm_head in BF16->FP32 (12x smaller per Mac: 220 MB vs 2.65 GB) + all_gather.
        - All dense FP8 projections upgraded to compact FastFP8Linear custom Metal kernels.
        """
        size, rank = group.size(), group.rank()
        total_heads = self.args.num_attention_heads
        total_groups = self.args.o_groups
        heads_per_group = total_heads // total_groups
        head_dim = self.args.head_dim
        o_lora_rank = self.args.o_lora_rank
        if self.args.moe_intermediate_size % (size * 32) != 0:
            raise ValueError(
                f"Tensor parallelism over {size} ranks requires moe_intermediate_size="
                f"{self.args.moe_intermediate_size} to divide by {size * 32}."
            )
        h_start, h_end = _head_partition(total_heads, size, rank)
        g_lo = h_start // heads_per_group
        g_hi = (h_end - 1) // heads_per_group

        self.model.tensor_group = group
        for layer in self.layers:
            attn = layer.self_attn
            attn.q_a_proj = _maybe_fast_fp8(attn.q_a_proj)  # type: ignore[assignment]
            attn.kv_proj = _maybe_fast_fp8(attn.kv_proj)  # type: ignore[assignment]
            attn.q_b_proj = _slice_linear_rows(
                attn.q_b_proj, h_start * head_dim, h_end * head_dim
            )  # type: ignore[assignment]
            spans: list[tuple[int, int]] = []
            projs: list[nn.Module] = []
            for g in range(g_lo, g_hi + 1):
                gh0 = max(h_start, g * heads_per_group)
                gh1 = min(h_end, (g + 1) * heads_per_group)
                spans.append((gh0 - h_start, gh1 - h_start))
                projs.append(
                    _extract_oa_slice(
                        attn.o_a_proj,
                        g,
                        gh0 - g * heads_per_group,
                        gh1 - g * heads_per_group,
                        head_dim,
                    )
                )
            attn._local_o_a_spans = spans  # pyright: ignore[reportPrivateUsage]
            attn.local_o_a_projs = projs  # pyright: ignore[reportPrivateUsage]
            attn.o_a_proj = None  # type: ignore[assignment]
            attn.o_b_proj = _slice_linear_cols(
                attn.o_b_proj, g_lo * o_lora_rank, (g_hi + 1) * o_lora_rank
            )  # type: ignore[assignment]
            attn._attn_sharding_group = group  # pyright: ignore[reportPrivateUsage]
            attn.num_heads = h_end - h_start
            attn.o_groups = g_hi - g_lo + 1
            attn._group_ids = mx.arange(attn.o_groups)[None]  # pyright: ignore[reportPrivateUsage]
            attn.sinks = attn.sinks[h_start:h_end]
            if hasattr(attn, "compressor"):
                attn.compressor.kv_proj = _maybe_fast_fp8(attn.compressor.kv_proj)  # type: ignore[assignment]
                if hasattr(attn.compressor, "gate_proj"):
                    attn.compressor.gate_proj = _maybe_fast_fp8(attn.compressor.gate_proj)  # type: ignore[assignment]
            if hasattr(attn, "indexer"):
                attn.indexer.q_b_proj = _maybe_fast_fp8(attn.indexer.q_b_proj)  # type: ignore[assignment]
                attn.indexer.weights_proj = _maybe_fast_fp8(attn.indexer.weights_proj)  # type: ignore[assignment]
                if hasattr(attn.indexer, "k_proj"):
                    attn.indexer.k_proj = _maybe_fast_fp8(attn.indexer.k_proj)  # type: ignore[assignment]
            if layer.engram is not None:
                layer.engram.wkv = _maybe_fast_fp8(layer.engram.wkv)  # type: ignore[assignment]

            layer.mlp.sharding_group = group
            switch_mlp = layer.mlp.experts.switch_mlp
            for projection in (switch_mlp.gate_proj, switch_mlp.up_proj):
                shard_inplace(projection, "all-to-sharded", group=group)
            shard_inplace(switch_mlp.down_proj, "sharded-to-all", group=group)
            shared = layer.mlp.shared_experts
            shard_inplace(shared.gate_proj, "all-to-sharded", group=group)
            shard_inplace(shared.up_proj, "all-to-sharded", group=group)
            shard_inplace(shared.down_proj, "sharded-to-all", group=group)
            shared.fuse_fp8()

        # Vocab-shard lm_head across ranks (default BF16 -> exact FP32 logits via Metal kernel)
        vocab_size = self.args.vocab_size
        shard_vocab = (vocab_size + size - 1) // size
        v0 = rank * shard_vocab
        v1 = min(vocab_size, v0 + shard_vocab)
        w_shard = self.lm_head.weight[v0:v1]
        if v1 - v0 < shard_vocab:
            pad = mx.zeros(
                (shard_vocab - (v1 - v0), w_shard.shape[1]), dtype=w_shard.dtype
            )
            w_shard = mx.concatenate([w_shard, pad], axis=0)
        head_dtype = (
            mx.float32
            if os.environ.get("EXO_LM_HEAD_FP32", "0") == "1"
            else mx.bfloat16
        )
        self.lm_head_shard = w_shard.astype(head_dtype)
        self._lm_head_group = group
        self.lm_head_shard_vocab = shard_vocab
        valid_count = v1 - v0
        self._lm_head_valid_mask = (
            mx.arange(shard_vocab, dtype=mx.int32) < valid_count
            if valid_count < shard_vocab
            else None
        )
        self.lm_head = None  # type: ignore[assignment]

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """Rename the checkpoint's keys and keep its fp8 / fp4 weights packed (as mxfp8 /
        mxfp4, which they are bit for bit). Drops what the text model does not run (vision,
        MTP, the image routing bias), layers past num_hidden_layers, and, for host engram
        tables, the tables (they are read from the files)."""
        if any(key.startswith("model.") for key in weights):
            return weights
        n_layers = self.args.num_hidden_layers
        host_tables = self.args.engram_tables == "host"

        def keep(key: str) -> bool:
            if key.startswith(_DROP_PREFIXES) or key.endswith(".gate.bias_vl"):
                return False
            match = re.match(r"layers\.(\d+)\.", key)
            if match is not None and int(match.group(1)) >= n_layers:
                return False
            return not (host_tables and ".engram.embed." in key)

        text = {key: value for key, value in weights.items() if keep(key)}
        clean: dict[str, mx.array] = {}
        experts: dict[tuple[int, str], dict[int, dict[str, mx.array]]] = {}
        for key, value in text.items():
            expert = re.fullmatch(_EXPERT_KEY, key)
            if expert is not None:
                layer, index, projection, kind = expert.groups()
                rows = experts.setdefault((int(layer), projection), {})
                rows.setdefault(int(index), {})[kind] = value
                continue
            if ".engram.embed." in key:
                # E4M3 rows and E8M0 scales (uint8), as stored
                clean[f"model.{key}"] = value
                continue
            if (
                key.endswith(".scale")
                and f"{key.removesuffix('.scale')}.weight" in text
            ):
                continue
            scale = (
                text.get(f"{key.removesuffix('.weight')}.scale")
                if key.endswith(".weight")
                else None
            )
            name = _rename(key)
            if scale is not None:
                value, scale = _repack(value, scale)
            if name.endswith(".o_a_proj.weight"):
                # wo_a is block diagonal: split it back into its groups.
                value = value.reshape(self.args.o_groups, -1, value.shape[-1])
                if scale is not None:
                    scale = scale.reshape(self.args.o_groups, -1, scale.shape[-1])
            if name == "lm_head.weight":
                value = value.astype(mx.float32)
            clean[name] = value
            if scale is not None:
                clean[f"{name.removesuffix('weight')}scales"] = scale

        n_experts = self.args.n_routed_experts
        for (layer, projection), rows in experts.items():
            if len(rows) != n_experts:
                raise ValueError(
                    f"Layer {layer} has {len(rows)} {projection} expert weights, but the "
                    f"config declares {n_experts} experts."
                )
            parts = [rows[index] for index in sorted(rows)]
            name = f"model.layers.{layer}.mlp.experts.switch_mlp.{_EXPERT_PROJ[projection]}"
            value = mx.stack([part["weight"] for part in parts])
            if "scale" in parts[0]:
                scales = mx.stack([part["scale"] for part in parts])
                value, scales = _repack(value, scales)
                clean[f"{name}.scales"] = scales
            clean[f"{name}.weight"] = value
        return clean

    @property
    def cast_predicate(self) -> Callable[[str], bool]:
        # The reference keeps these in float32 (or as stored bytes).
        keep = (
            "attn_hc.",
            "ffn_hc.",
            "sinks",
            "e_score_correction_bias",
            "compressor.",
            "lm_head",
            "engram.embed",
        )

        def predicate(key: str) -> bool:
            return not any(part in key for part in keep)

        return predicate

    def close(self) -> None:
        """Release sharded Engram GPU buffers, host file descriptors, and DSpark drafter."""
        for layer in self.layers:
            if layer.engram is not None:
                layer.engram.close()
        drafter = getattr(self, "dspark_drafter", None)
        if drafter is not None:
            self.dspark_drafter = None
        self.lm_head_shard = None
        self._lm_head_group = None
        self._lm_head_valid_mask = None
        mx.clear_cache()
