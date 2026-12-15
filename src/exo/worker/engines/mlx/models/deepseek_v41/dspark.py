"""Self-contained 6-Mac-sharded DeepSeek-V4.1 DSpark speculative drafter for EXO.

Loads the native `mtp.*` stages embedded in DeepSeek-V4.1-Flash checkpoints
(`num_nextn_predict_layers=3`, `dspark_block_size=5`, `dspark_markov_rank=256`,
`dspark_n_routed_experts=128`, `dspark_num_experts_per_tok=3`) and shards EVERY
layer across the active tensor-parallel group using the exact same balanced head
partition, MoE intermediate split, fused SharedMLP, and vocab-sharded head/Markov
projections as the target model.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable, Generator
from dataclasses import replace
from pathlib import Path
from typing import cast

import mlx.core as mx
import mlx.nn as nn
from mlx.nn.layers.distributed import shard_inplace
from mlx_lm.models.switch_layers import SwitchLinear

from exo.worker.engines.mlx.kernels.fp8_fast import bf16_head_logits
from exo.worker.engines.mlx.models.deepseek_v41.model import (
    HyperConnection,
    LayerCache,
    MoE,
    Model,
    ModelArgs,
    RoPE,
    _apply_rope,
    _collapse,
    _collapse_norm,
    _expand,
    _extract_oa_slice,
    _head_partition,
    _maybe_fast_fp8,
    _repack,
    _slice_linear_cols,
    _slice_linear_rows,
    fake_quant_fp8,
)
from exo.worker.engines.mlx.models.deepseek_v41.native_engine import (
    AdaptiveDsparkController,
    prompt_lookup_draft,
)
from exo.worker.runner.bootstrap import logger

_MTP_EXPERT_KEY = re.compile(
    r"mtp\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)"
)
_EXPERT_PROJ = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
_MTP_RENAMES = (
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
    (".wo_a.", ".o_a_proj."),
    (".wo_b.", ".o_b_proj."),
    (".q_norm.", ".q_a_norm."),
    (".gate.bias", ".gate.e_score_correction_bias"),
    (".shared_experts.w1.", ".shared_experts.gate_proj."),
    (".shared_experts.w2.", ".shared_experts.down_proj."),
    (".shared_experts.w3.", ".shared_experts.up_proj."),
)


class DSparkCache:
    """Sliding-window KV cache for one DSpark stage (max_size = sliding_window)."""

    def __init__(self, max_size: int):
        self.max_size = max_size
        self.offset = 0
        self.kv: mx.array | None = None

    def update(self, new_kv: mx.array) -> mx.array:
        if self.kv is None:
            combined = new_kv
        else:
            combined = mx.concatenate([self.kv, new_kv], axis=2)
        if combined.shape[2] > self.max_size:
            combined = combined[:, :, -self.max_size :, :]
        self.kv = combined
        self.offset += int(new_kv.shape[2])
        return combined


class DSparkAttention(nn.Module):
    """DeepSeek-V4.1 DSpark cross+block attention, tensor-parallel across arbitrary ranks."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.num_heads = args.num_attention_heads
        self.head_dim = args.head_dim
        self.rope_dim = args.qk_rope_head_dim
        self.o_groups = args.o_groups
        self.window_size = args.sliding_window
        self.scale = 1.0 / math.sqrt(args.head_dim)

        self.q_a_proj = nn.Linear(args.hidden_size, args.q_lora_rank, bias=False)
        self.q_a_norm = nn.RMSNorm(args.q_lora_rank, eps=args.rms_norm_eps)
        self.q_b_proj = nn.Linear(
            args.q_lora_rank, args.num_attention_heads * args.head_dim, bias=False
        )
        self.kv_proj = nn.Linear(args.hidden_size, args.head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(args.head_dim, eps=args.rms_norm_eps)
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
        # Window-only layers use rope_theta without YaRN.
        self.rope = RoPE(args.qk_rope_head_dim, args.rope_theta, None)

    def __call__(
        self,
        x: mx.array,
        context: mx.array,
        cache: DSparkCache,
    ) -> mx.array:
        batch, length, _ = x.shape
        count = int(context.shape[1])
        offset = cache.offset

        ctx_kv = self.kv_norm(self.kv_proj(context))
        ctx_kv = _apply_rope(ctx_kv, self.rope, rope_dim=self.rope_dim, offset=offset)
        ctx_kv = ctx_kv[:, None, :, :]  # [B, 1, count, D]
        cached_kv = cache.update(ctx_kv)

        q_a = self.q_a_norm(self.q_a_proj(x))
        q = self.q_b_proj(q_a).reshape(batch, length, self.num_heads, self.head_dim)
        q = _apply_rope(q, self.rope, rope_dim=self.rope_dim, offset=offset + count)
        q = q.transpose(0, 2, 1, 3)  # [B, H_local, L, D]

        blk_kv = self.kv_norm(self.kv_proj(x))
        blk_kv = _apply_rope(
            blk_kv, self.rope, rope_dim=self.rope_dim, offset=offset + count
        )
        blk_kv = blk_kv[:, None, :, :]  # [B, 1, L, D]
        full_kv = mx.concatenate([cached_kv, blk_kv], axis=2)

        # Non-causal block self-attention over [cached target context, draft block].
        out = mx.fast.scaled_dot_product_attention(
            q,
            full_kv,
            full_kv,
            scale=self.scale,
            sinks=self.sinks.astype(q.dtype),
        )
        # [B, H_local, L, D] -> [B, L, H_local, D]
        out = out.transpose(0, 2, 1, 3)
        out = _apply_rope(
            out,
            self.rope,
            rope_dim=self.rope_dim,
            offset=offset + count,
            inverse=True,
        )
        if self._local_o_a_spans is not None and self.local_o_a_projs is not None:
            group_latents = [
                proj(out[:, :, h0:h1, :].reshape(batch, length, -1))
                for (h0, h1), proj in zip(
                    self._local_o_a_spans, self.local_o_a_projs, strict=True
                )
            ]
            combined = (
                group_latents[0]
                if len(group_latents) == 1
                else mx.concatenate(group_latents, axis=-1)
            )
            res = self.o_b_proj(combined).astype(x.dtype)
            if self._attn_sharding_group is not None:
                res = mx.distributed.all_sum(res, group=self._attn_sharding_group)
            return res

        out = out.reshape(batch * length, self.o_groups, 1, -1)
        out = cast(mx.array, self.o_a_proj(out, self._group_ids))
        return self.o_b_proj(out.reshape(batch, length, -1))


class DSparkStage(nn.Module):
    """One DeepSeek-V4.1 DSpark draft stage (mHC + DSparkAttention + 128-expert MoE)."""

    def __init__(
        self,
        args: ModelArgs,
        stage_id: int,
        num_stages: int,
        num_target_layers: int,
    ):
        super().__init__()
        draft_args = replace(
            args,
            num_hidden_layers=1,
            compress_ratios=(0,),
            kv_source_layer_ids=(),
            index_source_layer_ids=(),
            engram_layer_ids=(),
            engram_num_embeddings=(),
            n_routed_experts=args.dspark_n_routed_experts or args.n_routed_experts,
            num_experts_per_tok=(
                args.dspark_num_experts_per_tok or args.num_experts_per_tok
            ),
        )
        self.self_attn = DSparkAttention(draft_args)
        self.mlp = MoE(draft_args)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.attn_hc = HyperConnection(draft_args)
        self.ffn_hc = HyperConnection(draft_args)
        self.main_proj: nn.Linear | None = None
        self.main_norm: nn.RMSNorm | None = None
        self.norm: nn.RMSNorm | None = None
        if stage_id == 0:
            self.main_proj = nn.Linear(
                args.hidden_size * num_target_layers,
                args.hidden_size,
                bias=False,
            )
            self.main_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        if stage_id == num_stages - 1:
            self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        streams: mx.array,
        pre_mix: mx.array,
        context: mx.array,
        cache: DSparkCache,
    ) -> tuple[mx.array, mx.array]:
        ffn_pre, attn_post, attn_comb = self.attn_hc.mixes(streams)
        attn_in = _collapse_norm(streams, pre_mix, self.input_layernorm)
        streams = _expand(
            self.self_attn(attn_in, context, cache),
            streams,
            attn_post,
            attn_comb,
        )
        next_pre, ffn_post, ffn_comb = self.ffn_hc.mixes(streams)
        ffn_in = _collapse_norm(streams, ffn_pre, self.post_attention_layernorm)
        streams = _expand(self.mlp(ffn_in), streams, ffn_post, ffn_comb)
        return streams, next_pre


class DSparkMarkovHead(nn.Module):
    """Low-rank bigram correction head (`rank=256`), vocab-sharded across ranks."""

    def __init__(self, vocab_size: int, rank: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.rank = rank
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.markov_w2 = nn.Linear(rank, vocab_size, bias=False)
        self.w2_shard: mx.array | None = None
        self._group: mx.distributed.Group | None = None
        self._shard_vocab: int = 0
        self._rank: int = 0
        self._valid_mask: mx.array | None = None

    def shard_vocab(self, group: mx.distributed.Group, shard_vocab: int) -> None:
        size, rank = group.size(), group.rank()
        v0 = rank * shard_vocab
        v1 = min(self.vocab_size, v0 + shard_vocab)
        w = self.markov_w2.weight[v0:v1].astype(mx.bfloat16)
        if v1 - v0 < shard_vocab:
            pad = mx.zeros((shard_vocab - (v1 - v0), w.shape[1]), dtype=w.dtype)
            w = mx.concatenate([w, pad], axis=0)
            mask = mx.arange(shard_vocab) < (v1 - v0)
            self._valid_mask = mask[None, :]
        else:
            self._valid_mask = None
        self.w2_shard = w
        self._group = group
        self._shard_vocab = shard_vocab
        self._rank = rank
        self.markov_w2 = None  # type: ignore[assignment]

    def sample_block(
        self,
        local_base_logits: mx.array,
        *,
        anchor_token: mx.array,
        sampler: Callable[[mx.array], mx.array],
        greedy: bool,
    ) -> mx.array:
        """Sample `proposal_length` draft tokens autoregressively via Markov correction.

        When `greedy=True` and sharded across ranks, executes a 48-byte distributed
        argmax per step (6 floats + 6 ints) instead of gathering full 129K logits.
        """
        proposal_length = int(local_base_logits.shape[1])
        if proposal_length == 0:
            return mx.zeros((local_base_logits.shape[0], 0), dtype=mx.int32)

        prev = anchor_token.reshape(-1)
        sampled: list[mx.array] = []
        sharded = self.w2_shard is not None and self._group is not None
        group = self._group
        sv = self._shard_vocab

        for step in range(proposal_length):
            emb = self.markov_w1(prev)
            if sharded and self.w2_shard is not None and group is not None:
                delta = (emb.astype(mx.bfloat16) @ self.w2_shard.T).astype(mx.float32)
                local_logits = local_base_logits[:, step, :] + delta
                if self._valid_mask is not None:
                    local_logits = mx.where(self._valid_mask, local_logits, -mx.inf)
                size = group.size()
                if size == 1:
                    prev = mx.argmax(local_logits, axis=-1).astype(mx.int32)
                else:
                    l_arg = mx.argmax(local_logits, axis=-1).astype(mx.uint32)
                    l_val = mx.take_along_axis(
                        local_logits, l_arg[:, None], axis=-1
                    ).squeeze(-1).astype(mx.float32)
                    g_idx = l_arg + mx.array(self._rank * sv, dtype=mx.uint32)
                    packed = mx.stack([l_val.view(mx.uint32), g_idx], axis=-1)
                    gathered = mx.distributed.all_gather(packed, group=group).reshape(
                        size, -1, 2
                    )
                    all_vals = gathered[..., 0].view(mx.float32)
                    all_idxs = gathered[..., 1].astype(mx.int32)
                    winner = mx.argmax(all_vals, axis=0)
                    prev = mx.take_along_axis(
                        all_idxs, winner[None, :], axis=0
                    ).reshape(-1)
            else:
                delta = (
                    emb.astype(mx.bfloat16)
                    @ self.markov_w2.weight.astype(mx.bfloat16).T
                ).astype(mx.float32)
                step_logits = local_base_logits[:, step, :] + delta
                prev = mx.argmax(step_logits, axis=-1).astype(mx.int32)
            sampled.append(prev[:, None])
        return mx.concatenate(sampled, axis=1)


def _rename_mtp(body: str) -> str:
    key = f".{body}"
    for old, new in _MTP_RENAMES:
        key = key.replace(old, new)
    return key.lstrip(".")


def sanitize_mtp_weights(
    weights: dict[str, mx.array], args: ModelArgs
) -> dict[str, mx.array]:
    """Convert raw `mtp.*` safetensors weights into `DeepseekV41DSparkDrafter` layout."""
    clean: dict[str, mx.array] = {}
    experts: dict[tuple[int, str], dict[int, dict[str, mx.array]]] = {}
    n_experts = args.dspark_n_routed_experts or args.n_routed_experts

    for key, value in weights.items():
        if not key.startswith("mtp."):
            continue
        if key.endswith(".gate.bias_vl") or ".confidence_head." in key:
            continue
        m_exp = _MTP_EXPERT_KEY.fullmatch(key)
        if m_exp is not None:
            stage, idx, proj, kind = m_exp.groups()
            rows = experts.setdefault((int(stage), proj), {})
            rows.setdefault(int(idx), {})[kind] = value
            continue
        if key.endswith(".scale") and f"{key.removesuffix('.scale')}.weight" in weights:
            continue

        m_stage = re.match(r"mtp\.(\d+)\.(.*)", key)
        if m_stage is None:
            continue
        stage_id, body = m_stage.groups()
        if body.startswith("markov_head."):
            if body == "markov_head.embed.weight":
                clean["markov_head.markov_w1.weight"] = value.astype(mx.bfloat16)
            elif body == "markov_head.head.weight":
                clean["markov_head.markov_w2.weight"] = value.astype(mx.bfloat16)
            continue

        scale = (
            weights.get(f"{key.removesuffix('.weight')}.scale")
            if key.endswith(".weight")
            else None
        )
        renamed = f"stages.{stage_id}.{_rename_mtp(body)}"
        if scale is not None:
            value, scale = _repack(value, scale)
        if renamed.endswith(".o_a_proj.weight"):
            value = value.reshape(args.o_groups, -1, value.shape[-1])
            if scale is not None:
                scale = scale.reshape(args.o_groups, -1, scale.shape[-1])
        elif renamed.endswith(".mlp.gate.weight"):
            value = value.astype(mx.float32)
        clean[renamed] = value
        if scale is not None:
            clean[f"{renamed.removesuffix('weight')}scales"] = scale

    for (stage_id, proj), rows in experts.items():
        if len(rows) != n_experts:
            raise ValueError(
                f"MTP stage {stage_id} has {len(rows)} {proj} experts, expected {n_experts}"
            )
        parts = [rows[idx] for idx in sorted(rows)]
        base = f"stages.{stage_id}.mlp.experts.switch_mlp.{_EXPERT_PROJ[proj]}"
        w = mx.stack([p["weight"] for p in parts])
        if "scale" in parts[0]:
            s = mx.stack([p["scale"] for p in parts])
            w, s = _repack(w, s)
            clean[f"{base}.scales"] = s
        clean[f"{base}.weight"] = w

    return clean


class DeepseekV41DSparkDrafter(nn.Module):
    """3-stage DeepSeek-V4.1 DSpark speculative drafter with full tensor parallelism."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.num_stages = args.num_nextn_predict_layers
        self.block_size = max(2, int(args.dspark_block_size))
        self.noise_token_id = int(args.dspark_noise_token_id)
        self.target_layer_ids = tuple(args.dspark_target_layer_ids)
        self.hc_mult = args.hc_mult
        self.stages = [
            DSparkStage(args, i, self.num_stages, len(self.target_layer_ids))
            for i in range(self.num_stages)
        ]
        self.markov_head = DSparkMarkovHead(args.vocab_size, args.dspark_markov_rank)
        self._accept_history: list[tuple[int, int]] = []

    def make_cache(self) -> list[DSparkCache]:
        return [DSparkCache(self.args.sliding_window) for _ in self.stages]

    def reset(self) -> list[DSparkCache]:
        self._accept_history = []
        return self.make_cache()

    def record_round(self, accepted: int, drafted: int) -> None:
        if drafted > 0:
            self._accept_history.append((accepted, drafted))

    def choose_block_size(self, remaining_budget: int) -> int:
        """Adaptive verify block size tuned for RDMA-bound multi-Mac clusters.

        On 6-Mac TP, verifying S=5 takes virtually the same wall time as S=3 because
        80+ RDMA AllSum barriers dominate; keep the full block size unless acceptance
        genuinely collapses.
        """
        cap = min(self.block_size, remaining_budget)
        if cap <= 1:
            return cap
        recent = self._accept_history[-8:]
        if not recent:
            return cap
        last_a, last_d = recent[-1]
        if last_a == last_d and last_d >= 1:
            return cap
        avg_accept = sum(a for a, _ in recent) / len(recent)
        if avg_accept < 0.25 and len(recent) >= 4:
            return min(cap, 3)
        if avg_accept < 0.60 and len(recent) >= 4:
            return min(cap, 4)
        return cap

    def shard(
        self,
        group: mx.distributed.Group,
        shard_vocab: int,
    ) -> None:
        """Shard all DSpark stages + Markov head identically to the target model."""
        size, rank = group.size(), group.rank()
        total_heads = self.args.num_attention_heads
        total_groups = self.args.o_groups
        heads_per_group = total_heads // total_groups
        head_dim = self.args.head_dim
        o_lora_rank = self.args.o_lora_rank
        h_start, h_end = _head_partition(total_heads, size, rank)
        g_lo = h_start // heads_per_group
        g_hi = (h_end - 1) // heads_per_group

        for stage in self.stages:
            if stage.main_proj is not None:
                stage.main_proj = _maybe_fast_fp8(stage.main_proj)  # type: ignore[assignment]
            attn = stage.self_attn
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

            stage.mlp.sharding_group = group
            sw = stage.mlp.experts.switch_mlp
            for proj in (sw.gate_proj, sw.up_proj):
                shard_inplace(proj, "all-to-sharded", group=group)
            shard_inplace(sw.down_proj, "sharded-to-all", group=group)
            sh = stage.mlp.shared_experts
            shard_inplace(sh.gate_proj, "all-to-sharded", group=group)
            shard_inplace(sh.up_proj, "all-to-sharded", group=group)
            shard_inplace(sh.down_proj, "sharded-to-all", group=group)
            sh.fuse_fp8()

        self.markov_head.shard_vocab(group, shard_vocab)

    def optimize_single_node(self) -> None:
        for stage in self.stages:
            stage.mlp.shared_experts.fuse_fp8()

    def forward_hidden(
        self,
        draft_inputs: mx.array,
        target_hidden: mx.array,
        cache: list[DSparkCache],
        embed_tokens: nn.Embedding,
    ) -> mx.array:
        first = self.stages[0]
        assert first.main_proj is not None and first.main_norm is not None
        context = first.main_norm(first.main_proj(target_hidden))
        h = embed_tokens(draft_inputs)
        batch, length, _ = h.shape
        streams = mx.broadcast_to(
            h[:, :, None, :], (batch, length, self.hc_mult, h.shape[-1])
        )
        pre_mix = mx.full((batch, length, self.hc_mult), 1.0 / self.hc_mult)
        for stage, stage_cache in zip(self.stages, cache, strict=True):
            streams, pre_mix = stage(streams, pre_mix, context, stage_cache)
        last = self.stages[-1]
        assert last.norm is not None
        return _collapse_norm(streams, pre_mix, last.norm)

    def draft_block(
        self,
        target_model: Model,
        anchor_token: int,
        target_hidden: mx.array,
        cache: list[DSparkCache],
        block_size: int,
        sampler: Callable[[mx.array], mx.array],
        *,
        greedy: bool,
    ) -> mx.array:
        proposal_length = int(block_size) - 1
        if proposal_length <= 0:
            return mx.zeros((1, 0), dtype=mx.int32)
        anchor = mx.array([anchor_token], dtype=mx.int32)
        if proposal_length > 1:
            masks = mx.full(
                (1, proposal_length - 1), self.noise_token_id, dtype=mx.int32
            )
            draft_inputs = mx.concatenate([anchor[:, None], masks], axis=1)
        else:
            draft_inputs = anchor[:, None]
        draft_hidden = self.forward_hidden(
            draft_inputs, target_hidden, cache, target_model.model.embed_tokens
        )
        local_base_logits = target_model._compute_local_logits(draft_hidden)  # pyright: ignore[reportPrivateUsage]
        return self.markov_head.sample_block(
            local_base_logits,
            anchor_token=anchor,
            sampler=sampler,
            greedy=greedy,
        )


def load_dspark_drafter(model: Model, model_path: Path) -> DeepseekV41DSparkDrafter | None:
    """Selectively load, quantize, and shard `mtp.*` DSpark weights if present."""
    if os.environ.get("EXO_DSPARK", "1") == "0":
        logger.info("DSpark speculative drafter disabled via EXO_DSPARK=0")
        return None
    args = model.args
    if args.num_nextn_predict_layers <= 0 or not args.dspark_target_layer_ids:
        return None
    # Skip if pipeline-sharded (stage lacks target layers 37..39 or embed_tokens).
    if model.model._stage is not None:  # pyright: ignore[reportPrivateUsage]
        return None

    index_path = model_path / "model.safetensors.index.json"
    mtp_files: set[Path] = set()
    if index_path.is_file():
        weight_map: dict[str, str] = json.loads(index_path.read_text()).get(
            "weight_map", {}
        )
        for key, rel in weight_map.items():
            if key.startswith("mtp."):
                mtp_files.add(model_path / rel)
    else:
        single = model_path / "model.safetensors"
        if single.is_file():
            mtp_files.add(single)

    if not mtp_files:
        return None

    t0 = time.perf_counter()
    raw_mtp: dict[str, mx.array] = {}
    for sf in sorted(mtp_files):
        loaded = cast(dict[str, mx.array], mx.load(str(sf)))
        for k, v in loaded.items():
            if k.startswith("mtp."):
                raw_mtp[k] = v
    if not raw_mtp:
        return None

    clean = sanitize_mtp_weights(raw_mtp, args)
    drafter = DeepseekV41DSparkDrafter(args)

    def _quant_predicate(path: str, module: nn.Module) -> bool | dict[str, object]:
        if not hasattr(module, "to_quantized"):
            return False
        if f"{path}.scales" not in clean:
            return False
        if ".switch_mlp." in path:
            return {"bits": 4, "group_size": 32, "mode": "mxfp4"}
        return {"bits": 8, "group_size": 32, "mode": "mxfp8"}

    nn.quantize(drafter, class_predicate=_quant_predicate)
    drafter.load_weights(list(clean.items()), strict=True)

    group = model.model.tensor_group
    if group is not None:
        drafter.shard(group, model.lm_head_shard_vocab)
    else:
        drafter.optimize_single_node()

    mx.eval(drafter.parameters())
    model.dspark_drafter = drafter
    elapsed = time.perf_counter() - t0
    logger.info(
        f"Loaded DSpark speculative drafter ({drafter.num_stages} stages, "
        f"block_size={drafter.block_size}, target_layers={drafter.target_layer_ids}, "
        f"ranks={group.size() if group is not None else 1}) in {elapsed:.2f}s"
    )
    return drafter


def _apply_processors(
    logits: mx.array,
    history: list[int],
    logits_processors: list[Callable[[mx.array, mx.array], mx.array]],
) -> mx.array:
    if not logits_processors:
        return logits
    hist_arr = mx.array(history, dtype=mx.int32)
    out = logits
    for proc in logits_processors:
        out = proc(hist_arr, out)
    return out


LogprobTuple = tuple[float, list[int], list[float]]


def _sample_from_topk(
    cand_lps: mx.array,
    cand_ids: mx.array,
    *,
    greedy: bool,
    temperature: float,
    top_p: float,
    min_p: float,
    top_k: int,
    top_logprobs_k: int,
    rng_seed: int,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Vectorized deterministic sampling + exact top-k logprob extraction on GPU."""
    length, k = int(cand_lps.shape[0]), int(cand_lps.shape[1])
    k_out = min(max(1, top_logprobs_k), k)
    top_ids = cand_ids[:, :k_out]
    top_vals = cand_lps[:, :k_out]

    if greedy or temperature <= 0.0:
        return cand_ids[:, 0], cand_lps[:, 0], top_ids, top_vals

    neg_inf = mx.array(-float("inf"), dtype=mx.float32)
    masked = cand_lps
    positions = mx.arange(k, dtype=mx.int32)[None, :]

    if 0 < top_k < k:
        masked = mx.where(positions < top_k, masked, neg_inf)

    probs = mx.exp(cand_lps)
    if min_p > 0.0:
        thresh = probs[:, :1] * mx.array(min_p, dtype=mx.float32)
        masked = mx.where((positions == 0) | (probs >= thresh), masked, neg_inf)

    if 0.0 < top_p < 1.0:
        cum = mx.cumsum(probs, axis=-1)
        prev_cum = mx.concatenate([mx.zeros((length, 1), dtype=mx.float32), cum[:, :-1]], axis=-1)
        masked = mx.where((positions == 0) | (prev_cum < mx.array(top_p, dtype=mx.float32)), masked, neg_inf)

    scaled = masked / mx.array(temperature, dtype=mx.float32)
    key = mx.random.key(rng_seed & 0xFFFFFFFF)
    pick = mx.random.categorical(scaled, key=key).astype(mx.int32)
    sampled_ids = mx.take_along_axis(cand_ids, pick[:, None], axis=-1)[:, 0]
    sampled_lps = mx.take_along_axis(cand_lps, pick[:, None], axis=-1)[:, 0]
    return sampled_ids, sampled_lps, top_ids, top_vals


def _sample_one(
    logits_1d: mx.array,
    *,
    history: list[int],
    logits_processors: list[Callable[[mx.array, mx.array], mx.array]],
    sampler: Callable[[mx.array], mx.array],
    greedy: bool,
    want_logprobs: bool = False,
    top_logprobs_k: int = 5,
) -> tuple[int, LogprobTuple | None]:
    row = logits_1d[None, :]
    row = _apply_processors(row, history, logits_processors)
    logprobs = row - mx.logsumexp(row, axis=-1, keepdims=True)
    if greedy:
        tok_arr = mx.argmax(row, axis=-1)
    else:
        tok_arr = sampler(logprobs)
    if not want_logprobs:
        mx.eval(tok_arr)
        return int(tok_arr.reshape(-1)[0].item()), None
    lp_1d = logprobs[0]
    k_eff = min(max(1, top_logprobs_k), int(lp_1d.shape[0]) - 1)
    part_ids = mx.argpartition(-lp_1d, k_eff)[:k_eff]
    part_vals = lp_1d[part_ids]
    order = mx.argsort(-part_vals)
    t_ids = part_ids[order]
    t_vals = part_vals[order]
    sel_lp = lp_1d[tok_arr.reshape(-1)[0]]
    mx.eval(tok_arr, sel_lp, t_ids, t_vals)
    tok_id = int(tok_arr.reshape(-1)[0].item())
    return tok_id, (
        float(sel_lp.item()),
        [int(x) for x in t_ids.tolist()],
        [float(x) for x in t_vals.tolist()],
    )


def dspark_decode_stream(
    *,
    model: Model,
    drafter: DeepseekV41DSparkDrafter,
    prompt_tokens: mx.array,
    caches: list[LayerCache],
    max_tokens: int,
    sampler: Callable[[mx.array], mx.array],
    logits_processors: list[Callable[[mx.array, mx.array], mx.array]],
    greedy: bool,
    eos_token_ids: set[int],
    want_logprobs: bool = False,
    top_logprobs_k: int = 5,
    temperature: float = 0.0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    top_k: int = 0,
    seed: int | None = None,
    on_prefill_progress: Callable[[int, int], None] | None = None,
    distributed_prompt_progress_callback: Callable[[], None] | None = None,
    on_prefill_complete: Callable[[float, int, list[object]], None] | None = None,
    snapshot_fn: Callable[[list[LayerCache]], object] | None = None,
    prefill_step_size: int = 512,
    stream: mx.Stream | None = None,
) -> Generator[tuple[int, float, int, float, int, LogprobTuple | None]]:
    """Run DSpark prefill + speculative decode loop."""
    target_layers = drafter.target_layer_ids
    total_prompt = int(len(prompt_tokens))
    tail_len = min(total_prompt, drafter.args.sliding_window)
    head_len = total_prompt - tail_len
    snapshots: list[object] = []
    use_fast_logits = not logits_processors
    k_cand = max(64, int(top_logprobs_k), int(top_k) if 0 < int(top_k) <= 256 else 0)

    def _sync_stream() -> None:
        if stream is not None:
            mx.synchronize(stream)
        else:
            mx.synchronize()

    t_prefill = time.perf_counter()
    if on_prefill_progress is not None:
        on_prefill_progress(0, total_prompt)

    rounds = 0
    total_accepted = 0
    total_drafted = 0
    emitted = 0
    t_gen = 0.0

    ctx_mgr = mx.stream(stream) if stream is not None else None
    if ctx_mgr is not None:
        ctx_mgr.__enter__()
    try:
        # 1. Prefill prompt prefix before the sliding window in 512-token chunks.
        processed = 0
        while processed < head_len:
            chunk = min(prefill_step_size, head_len - processed)
            # Skip lm_head + full-vocab all_gather on discarded prefix chunks,
            # while still evaluating prefix_out so all 40 layers' collectives stay lockstep across ranks.
            prefix_out = model.model(
                prompt_tokens[processed : processed + chunk][None], cache=caches
            )
            mx.eval(prefix_out, [c.state for c in caches])
            _sync_stream()
            processed += chunk
            if snapshot_fn is not None:
                snapshots.append(snapshot_fn(caches))
            if distributed_prompt_progress_callback is not None:
                distributed_prompt_progress_callback()
            if on_prefill_progress is not None:
                on_prefill_progress(processed, total_prompt)

        # 2. Prefill final window tokens in 512-token chunks with target hidden capture.
        def _prefill_tail_span(
            start: int, end: int, *, need_logits: bool
        ) -> tuple[mx.array | None, mx.array]:
            nonlocal processed
            h_parts: list[mx.array] = []
            last_out: mx.array | None = None
            pos = start
            while pos < end:
                nxt = min(end, pos + prefill_step_size)
                is_final = nxt == end
                span_ids = prompt_tokens[pos:nxt][None]
                if need_logits and is_final:
                    if use_fast_logits:
                        out_logits, cap = model.forward_hidden_and_local_logits(
                            span_ids, cache=caches, capture_layer_ids=target_layers
                        )
                        last_out = out_logits[:, -1:, :]
                    else:
                        out_logits, cap = model.forward_with_hidden(
                            span_ids, cache=caches, capture_layer_ids=target_layers
                        )
                        last_out = out_logits[0, -1, :]
                else:
                    _, cap = model.model._forward_core(  # pyright: ignore[reportPrivateUsage]
                        span_ids, cache=caches, capture_layer_ids=target_layers
                    )
                h_chunk = mx.concatenate(cap, axis=-1)
                if last_out is not None:
                    mx.eval(last_out, h_chunk, [c.state for c in caches])
                else:
                    mx.eval(h_chunk, [c.state for c in caches])
                _sync_stream()
                h_parts.append(h_chunk)
                processed = nxt
                pos = nxt
                if not is_final:
                    if distributed_prompt_progress_callback is not None:
                        distributed_prompt_progress_callback()
                    if on_prefill_progress is not None:
                        on_prefill_progress(processed, total_prompt)
            hidden_cat = h_parts[0] if len(h_parts) == 1 else mx.concatenate(h_parts, axis=1)
            return last_out, hidden_cat

        if snapshot_fn is not None and (total_prompt - head_len) > 2:
            _, hidden_pre = _prefill_tail_span(
                head_len, total_prompt - 2, need_logits=False
            )
            snapshots.append(snapshot_fn(caches))
            last_raw, hidden_end = _prefill_tail_span(
                total_prompt - 2, total_prompt, need_logits=True
            )
            hidden = mx.concatenate([hidden_pre, hidden_end], axis=1)
        else:
            last_raw, hidden = _prefill_tail_span(
                head_len, total_prompt, need_logits=True
            )
        assert last_raw is not None

        prefill_elapsed = max(time.perf_counter() - t_prefill, 1e-6)
        prefill_tps = total_prompt / prefill_elapsed
        if distributed_prompt_progress_callback is not None:
            distributed_prompt_progress_callback()
        if on_prefill_progress is not None:
            on_prefill_progress(total_prompt, total_prompt)
        if on_prefill_complete is not None:
            on_prefill_complete(prefill_tps, total_prompt, snapshots)

        history: list[int] = [int(t) for t in prompt_tokens.tolist()]
        base_seed = (
            int(seed)
            if seed is not None
            else (sum((i + 1) * tok for i, tok in enumerate(history[-16:])) ^ 0x9E3779B9)
        ) & 0xFFFFFFFF

        first_lp: LogprobTuple | None = None
        if use_fast_logits:
            if greedy and not want_logprobs:
                first_arr = model.distributed_argmax(last_raw)
                mx.eval(first_arr)
                first_token = int(first_arr.reshape(-1)[0].item())
            else:
                cand_lps, cand_ids = model.distributed_topk_and_lse(last_raw, k=k_cand)
                s_id, s_lp, t_ids, t_vals = _sample_from_topk(
                    cand_lps[0],
                    cand_ids[0],
                    greedy=greedy,
                    temperature=temperature,
                    top_p=top_p,
                    min_p=min_p,
                    top_k=top_k,
                    top_logprobs_k=top_logprobs_k,
                    rng_seed=base_seed,
                )
                if want_logprobs:
                    mx.eval(s_id, s_lp, t_ids, t_vals)
                    first_token = int(s_id[0].item())
                    first_lp = (
                        float(s_lp[0].item()),
                        [int(x) for x in t_ids[0].tolist()],
                        [float(x) for x in t_vals[0].tolist()],
                    )
                else:
                    mx.eval(s_id)
                    first_token = int(s_id[0].item())
        else:
            first_token, first_lp = _sample_one(
                last_raw,
                history=history,
                logits_processors=logits_processors,
                sampler=sampler,
                greedy=greedy,
                want_logprobs=want_logprobs,
                top_logprobs_k=top_logprobs_k,
            )

        history.append(first_token)
        t_gen = time.perf_counter()
        emitted = 1
        yield (first_token, prefill_tps, total_prompt, 0.0, emitted, first_lp)
        if first_token in eos_token_ids or emitted >= max_tokens:
            return

        # 3. Speculative DSpark round loop: single-sync draft + parallel verify + O(1) rollback.
        draft_cache = drafter.reset()
        max_draft_win = int(drafter.args.sliding_window)
        pending_hidden: mx.array = hidden
        if int(pending_hidden.shape[1]) > max_draft_win:
            pending_hidden = pending_hidden[:, -max_draft_win:, :]
        if caches:
            base_off = max(0, caches[0].offset - int(pending_hidden.shape[1]))
            for dc in draft_cache:
                dc.offset = base_off

        def _append_pending_hidden(new_h: mx.array) -> None:
            nonlocal pending_hidden
            if pending_hidden is None or int(pending_hidden.shape[1]) == 0:
                pending_hidden = new_h
            else:
                pending_hidden = mx.concatenate([pending_hidden, new_h], axis=1)
            cur_len = int(pending_hidden.shape[1])
            if cur_len > max_draft_win:
                drop = cur_len - max_draft_win
                pending_hidden = pending_hidden[:, drop:, :]
                for dc in draft_cache:
                    dc.offset += drop

        bonus = first_token
        enable_pld = os.environ.get("EXO_DSPARK_PLD", "1") != "0"
        adaptive_ctrl = AdaptiveDsparkController(
            enabled=os.environ.get("EXO_DSPARK_ADAPTIVE", "1") != "0",
            warmup_serial=0,
        )

        while emitted < max_tokens:
            remaining = max_tokens - emitted
            round_t0 = time.perf_counter()
            pld_draft: list[int] = []
            if enable_pld and remaining > 2:
                pld_draft, _ = prompt_lookup_draft(
                    history, max_draft=min(drafter.block_size - 1, remaining - 1)
                )
            if pld_draft:
                bs = 1 + len(pld_draft)
            elif not adaptive_ctrl.should_draft():
                bs = 1
            else:
                bs = drafter.choose_block_size(remaining + 1)
            round_seed = (base_seed + (rounds + 1) * 1000003) & 0xFFFFFFFF

            if bs <= 1:
                step_in = mx.array([[bonus]], dtype=mx.int32)
                lp_out: LogprobTuple | None = None
                if use_fast_logits:
                    local_1, step_cap = model.forward_hidden_and_local_logits(
                        step_in, cache=caches, capture_layer_ids=target_layers
                    )
                    step_h = mx.concatenate(step_cap, axis=-1)
                    if greedy and not want_logprobs:
                        tok_arr = model.distributed_argmax(local_1)
                        mx.eval(tok_arr, step_h)
                        tok = int(tok_arr.reshape(-1)[0].item())
                    else:
                        cand_lps, cand_ids = model.distributed_topk_and_lse(
                            local_1, k=k_cand
                        )
                        s_id, s_lp, t_ids, t_vals = _sample_from_topk(
                            cand_lps[0],
                            cand_ids[0],
                            greedy=greedy,
                            temperature=temperature,
                            top_p=top_p,
                            min_p=min_p,
                            top_k=top_k,
                            top_logprobs_k=top_logprobs_k,
                            rng_seed=round_seed,
                        )
                        if want_logprobs:
                            mx.eval(s_id, s_lp, t_ids, t_vals, step_h)
                            tok = int(s_id[0].item())
                            lp_out = (
                                float(s_lp[0].item()),
                                [int(x) for x in t_ids[0].tolist()],
                                [float(x) for x in t_vals[0].tolist()],
                            )
                        else:
                            mx.eval(s_id, step_h)
                            tok = int(s_id[0].item())
                else:
                    step_logits, step_cap = model.forward_with_hidden(
                        step_in, cache=caches, capture_layer_ids=target_layers
                    )
                    step_h = mx.concatenate(step_cap, axis=-1)
                    mx.eval(step_logits, step_h)
                    tok, lp_out = _sample_one(
                        step_logits[0, 0, :],
                        history=history,
                        logits_processors=logits_processors,
                        sampler=sampler,
                        greedy=greedy,
                        want_logprobs=want_logprobs,
                        top_logprobs_k=top_logprobs_k,
                    )
                _append_pending_hidden(step_h)
                history.append(tok)
                emitted += 1
                adaptive_ctrl.record_serial_step((time.perf_counter() - round_t0) * 1000.0)
                gen_tps = emitted / max(time.perf_counter() - t_gen, 1e-6)
                yield (tok, prefill_tps, total_prompt, gen_tps, emitted, lp_out)
                if tok in eos_token_ids or emitted >= max_tokens:
                    return
                bonus = tok
                continue

            if pld_draft:
                draft_tokens = mx.array([pld_draft], dtype=mx.int32)
            else:
                draft_tokens = drafter.draft_block(
                    model,
                    bonus,
                    pending_hidden,
                    draft_cache,
                    bs,
                    sampler,
                    greedy=True,
                )
            verify_input = mx.concatenate(
                [mx.array([[bonus]], dtype=mx.int32), draft_tokens], axis=1
            )
            snaps = [c.shallow_snapshot() for c in caches]

            new_tokens: list[int] = []
            new_lps: list[LogprobTuple | None] = []
            accepted = 0
            draft_count = bs - 1

            if use_fast_logits and greedy and not want_logprobs:
                verify_local, captured = model.forward_hidden_and_local_logits(
                    verify_input, cache=caches, capture_layer_ids=target_layers
                )
                target_ids = model.distributed_argmax(verify_local)[0]
                next_hidden = mx.concatenate(captured, axis=-1)
                mx.eval(draft_tokens, target_ids, next_hidden)
                draft_list = [int(t) for t in draft_tokens.reshape(-1).tolist()]
                target_list = [int(t) for t in target_ids.tolist()]
                for pos in range(draft_count):
                    t_tok = target_list[pos]
                    if t_tok == draft_list[pos]:
                        new_tokens.append(t_tok)
                        new_lps.append(None)
                        accepted += 1
                        if len(new_tokens) >= remaining or t_tok in eos_token_ids:
                            break
                    else:
                        new_tokens.append(t_tok)
                        new_lps.append(None)
                        break
                else:
                    if len(new_tokens) < remaining:
                        new_tokens.append(target_list[draft_count])
                        new_lps.append(None)
            elif use_fast_logits:
                verify_local, captured = model.forward_hidden_and_local_logits(
                    verify_input, cache=caches, capture_layer_ids=target_layers
                )
                cand_lps, cand_ids = model.distributed_topk_and_lse(
                    verify_local, k=k_cand
                )
                target_ids, sel_lps, top_ids, top_vals = _sample_from_topk(
                    cand_lps[0],
                    cand_ids[0],
                    greedy=greedy,
                    temperature=temperature,
                    top_p=top_p,
                    min_p=min_p,
                    top_k=top_k,
                    top_logprobs_k=top_logprobs_k,
                    rng_seed=round_seed,
                )
                next_hidden = mx.concatenate(captured, axis=-1)
                if want_logprobs:
                    mx.eval(
                        draft_tokens,
                        target_ids,
                        sel_lps,
                        top_ids,
                        top_vals,
                        next_hidden,
                    )
                    sel_lps_list = [float(x) for x in sel_lps.tolist()]
                    top_ids_list = [[int(y) for y in row] for row in top_ids.tolist()]
                    top_vals_list = [[float(y) for y in row] for row in top_vals.tolist()]
                else:
                    mx.eval(draft_tokens, target_ids, next_hidden)
                    sel_lps_list = []
                    top_ids_list = []
                    top_vals_list = []

                draft_list = [int(t) for t in draft_tokens.reshape(-1).tolist()]
                target_list = [int(t) for t in target_ids.tolist()]

                def _lp_at(idx: int) -> LogprobTuple | None:
                    if not want_logprobs:
                        return None
                    return (sel_lps_list[idx], top_ids_list[idx], top_vals_list[idx])

                for pos in range(draft_count):
                    t_tok = target_list[pos]
                    if t_tok == draft_list[pos]:
                        new_tokens.append(t_tok)
                        new_lps.append(_lp_at(pos))
                        accepted += 1
                        if len(new_tokens) >= remaining or t_tok in eos_token_ids:
                            break
                    else:
                        new_tokens.append(t_tok)
                        new_lps.append(_lp_at(pos))
                        break
                else:
                    if len(new_tokens) < remaining:
                        new_tokens.append(target_list[draft_count])
                        new_lps.append(_lp_at(draft_count))
            else:
                verify_logits, captured = model.forward_with_hidden(
                    verify_input, cache=caches, capture_layer_ids=target_layers
                )
                next_hidden = mx.concatenate(captured, axis=-1)
                mx.eval(draft_tokens, verify_logits, next_hidden)
                draft_list = [int(t) for t in draft_tokens.reshape(-1).tolist()]
                walk_hist = list(history)
                for pos in range(draft_count):
                    t_tok, t_lp = _sample_one(
                        verify_logits[0, pos, :],
                        history=walk_hist,
                        logits_processors=logits_processors,
                        sampler=sampler,
                        greedy=greedy,
                        want_logprobs=want_logprobs,
                        top_logprobs_k=top_logprobs_k,
                    )
                    walk_hist.append(t_tok)
                    if t_tok == draft_list[pos]:
                        new_tokens.append(t_tok)
                        new_lps.append(t_lp)
                        accepted += 1
                        if len(new_tokens) >= remaining or t_tok in eos_token_ids:
                            break
                    else:
                        new_tokens.append(t_tok)
                        new_lps.append(t_lp)
                        break
                else:
                    if len(new_tokens) < remaining:
                        t_tok, t_lp = _sample_one(
                            verify_logits[0, draft_count, :],
                            history=walk_hist,
                            logits_processors=logits_processors,
                            sampler=sampler,
                            greedy=greedy,
                            want_logprobs=want_logprobs,
                            top_logprobs_k=top_logprobs_k,
                        )
                        new_tokens.append(t_tok)
                        new_lps.append(t_lp)

            drafter.record_round(accepted, draft_count)
            if not pld_draft:
                adaptive_ctrl.record_draft_round(
                    draft_count, accepted, (time.perf_counter() - round_t0) * 1000.0
                )
            total_accepted += accepted
            total_drafted += draft_count
            rounds += 1

            n_commit = accepted + 1
            for c, snap in zip(caches, snaps, strict=True):
                c.rollback_speculative(snap, n_commit=n_commit, total_len=bs)

            committed_h = next_hidden[:, :n_commit, :]
            if pld_draft:
                # PLD bypassed drafter.draft_block; preserve unconsumed hidden states so
                # draft_cache.offset + pending_hidden.shape[1] stays exact on the next DSpark round.
                _append_pending_hidden(committed_h)
            else:
                pending_hidden = committed_h
            bonus = new_tokens[-1]

            # Prevent Metal allocator buffer recycling bloat during long reasoning generations.
            if rounds % 64 == 0 and mx.get_cache_memory() > 4 * 1024 * 1024 * 1024:
                mx.clear_cache()

            for tok, lp_info in zip(new_tokens, new_lps, strict=True):
                history.append(tok)
                emitted += 1
                gen_tps = emitted / max(time.perf_counter() - t_gen, 1e-6)
                yield (tok, prefill_tps, total_prompt, gen_tps, emitted, lp_info)
                if tok in eos_token_ids or emitted >= max_tokens:
                    return
    finally:
        if rounds > 0 and t_gen > 0.0:
            elapsed = max(time.perf_counter() - t_gen, 1e-6)
            gen_tps_final = emitted / elapsed
            avg_acc = total_accepted / rounds
            avg_draft = total_drafted / rounds
            ms_per_round = (elapsed * 1000.0) / rounds
            logger.info(
                f"DSpark complete: {emitted} tok @ {gen_tps_final:.1f} tok/s "
                f"(rounds={rounds}, avg_accept={avg_acc:.2f}/{avg_draft:.1f}, "
                f"tok/round={emitted / rounds:.2f}, ms/round={ms_per_round:.2f})"
            )
        draft_cache = []
        mx.clear_cache()
        if ctx_mgr is not None:
            ctx_mgr.__exit__(None, None, None)
