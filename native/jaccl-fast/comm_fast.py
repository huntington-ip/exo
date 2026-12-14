"""
JACCL-Fast drop-in replacement for hexa/comm.py.

Fixes two major transfer/GPU-overhead bugs in stock hexa/comm.py and adds
lossless packed FP8+UE8M0 wire transfer for DeepSeek V4.1 Flash block-32 activations.

Key improvements:
  1. gather(): Replaces 4x-6x zero-padded all_sum (which sends W*bytes redundant
     payload plus W-way BF16 reduction) with native all_gather(x[None]) -> 1x wire
     payload, zero padding allocation, zero reduction.
  2. gather_width(): Eliminates the pre-collective moveaxis(-1, 0) GPU transpose
     kernel before all_gather. Instead, all_gather runs directly on contiguous
     x[None] ([1, ..., D_local] -> [W, ..., D_local]), followed by a single
     trailing transpose + reshape.
  3. gather_argmax_token(): 6-Mac vocab-sharded lm_head token selection over
     JACCL-Fast's 256 B IBV_SEND_INLINE doorbell (32 B at S=4, 8 B at S=1).
  4. pack_fp8_ue8m0() / unpack_fp8_ue8m0(): Exact 0-bit-loss wire codec for
     DeepSeek V4.1 Flash block-32 fake-quantized activations (cuts wire bytes
     from 2.0 B/elem BF16 -> 1.03125 B/elem FP8+E8M0, 1.94x wire reduction).
"""

from __future__ import annotations

import mlx.core as mx


class CommFast:
    """Drop-in fast collective wrapper compatible with hexa.comm.Comm."""

    def __init__(self, group: mx.distributed.Group | None = None):
        self.group = group if group is not None else mx.distributed.init()
        self.rank: int = self.group.rank()
        self.size: int = self.group.size()

    def all_sum(self, x: mx.array) -> mx.array:
        if self.size == 1:
            return x
        return mx.distributed.all_sum(x, group=self.group)

    def all_gather(self, x: mx.array) -> mx.array:
        if self.size == 1:
            return x
        return mx.distributed.all_gather(x, group=self.group)

    def gather(self, x: mx.array) -> mx.array:
        """
        Stack per-rank tensor x of shape [...] into [size, ...].

        Stock hexa/comm.py built a [size, ...] zeros buffer, placed x at [rank],
        and called all_sum() -> transferring W*bytes and running an extra
        all-rank reduction. Native all_gather(x[None]) transfers exactly 1x bytes
        with zero padding and zero reduction.
        """
        if self.size == 1:
            return x[None]
        return mx.distributed.all_gather(x[None], group=self.group)

    def gather_width(self, x: mx.array) -> mx.array:
        """
        Concatenate per-rank shards along the last dimension (-1).

        Eliminates the pre-collective GPU moveaxis(-1, 0) + contiguous copy that
        stock hexa/comm.py runs before all_gather. Instead, all_gather runs directly
        on the already-contiguous x[None] ([1, ..., D_local] -> [W, ..., D_local]),
        followed by a single moveaxis(0, -2) + reshape.
        """
        if self.size == 1:
            return x
        gathered = mx.distributed.all_gather(x[None], group=self.group)
        if x.ndim == 1:
            return gathered.reshape(-1)
        perm = list(range(1, gathered.ndim - 1)) + [0, gathered.ndim - 1]
        out_shape = (*x.shape[:-1], self.size * x.shape[-1])
        return mx.transpose(gathered, perm).reshape(out_shape)

    def gather_argmax_token(
        self, local_vals: mx.array, local_idx: mx.array, vocab_offset: int
    ) -> mx.array:
        """
        6-Mac vocab-sharded lm_head token selection over IBV_SEND_INLINE.

        Each rank computes local argmax over its 1/6 vocab slice (21,568 rows),
        packs [val_f32, global_idx_u32] into 8 bytes/token (32 B for S=4,
        8 B for S=1 -> fits inside JACCL-Fast's 256 B IBV_SEND_INLINE doorbell),
        and runs a single all_gather to pick the exact global argmax token.
        """
        global_idx = local_idx.astype(mx.uint32) + mx.array(vocab_offset, dtype=mx.uint32)
        if self.size == 1:
            return global_idx
        vals_u32 = local_vals.astype(mx.float32).view(mx.uint32)
        packed = mx.stack([vals_u32, global_idx], axis=-1)[None]
        gathered = mx.distributed.all_gather(packed, group=self.group)
        all_vals = gathered[..., 0].view(mx.float32)
        all_ids = gathered[..., 1]
        best_rank = mx.argmax(all_vals, axis=0)
        s_range = mx.arange(local_vals.shape[0])
        return all_ids[best_rank, s_range]

    @staticmethod
    def pack_fp8_ue8m0(x_bf16: mx.array) -> tuple[mx.array, mx.array]:
        """
        Lossless block-32 E4M3 + UE8M0 wire packing matching DeepSeek V4.1 Flash
        fake_quant_fp8_ue8m0(). Cuts wire payload by 1.94x (2.0 -> 1.03125 B/elem)
        with zero quantization loss relative to model fake-quantization.
        """
        orig_shape = x_bf16.shape
        assert orig_shape[-1] % 32 == 0, "Last dim must be divisible by 32"
        blocks = x_bf16.astype(mx.float32).reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)
        amax = mx.max(mx.abs(blocks), axis=-1, keepdims=True)
        raw_exp = mx.ceil(mx.log2(mx.maximum(amax, 1e-30) / 448.0)) + 127.0
        exp_u8 = mx.clip(raw_exp, 0.0, 254.0).astype(mx.uint8)
        scale = mx.exp2(exp_u8.astype(mx.float32) - 127.0)
        q = mx.clip(blocks / scale, -448.0, 448.0)
        packed_u8 = mx.to_fp8(q).reshape(orig_shape)
        return packed_u8, exp_u8.squeeze(-1)

    @staticmethod
    def unpack_fp8_ue8m0(packed_u8: mx.array, scales_u8: mx.array) -> mx.array:
        """Unpack block-32 E4M3 + UE8M0 wire payload back to bfloat16."""
        orig_shape = packed_u8.shape
        f = mx.from_fp8(packed_u8, dtype=mx.float32).reshape(
            *orig_shape[:-1], orig_shape[-1] // 32, 32
        )
        scale = mx.exp2(scales_u8.astype(mx.float32) - 127.0)[..., None]
        return (f * scale).reshape(orig_shape).astype(mx.bfloat16)
