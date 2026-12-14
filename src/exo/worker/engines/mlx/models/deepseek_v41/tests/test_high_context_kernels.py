import math
import mlx.core as mx
from exo.worker.engines.mlx.models.deepseek_v41.model import (
    Indexer,
    ModelArgs,
    RoPE,
    _fast_sparse_mla,
    _gather_rows,
    _sparse_attention,
)


def _ref_sparse_attention(q, kvs, indices, sinks, scale):
    batch, length, heads, dim = q.shape
    rows = [_gather_rows(kv, idx) for kv, idx in zip(kvs, indices, strict=True)]
    keys = (
        mx.concatenate(rows, axis=2)
        .reshape(batch * length, 1, -1, dim)
        .astype(mx.float32)
    )
    mask = mx.concatenate(indices, axis=-1) >= 0
    out = mx.fast.scaled_dot_product_attention(
        q.reshape(batch * length, heads, 1, dim).astype(mx.float32),
        keys,
        keys,
        scale=scale,
        mask=mask.reshape(batch * length, 1, 1, -1),
        sinks=sinks.astype(mx.float32),
    )
    return out.reshape(batch, length, heads, dim).astype(q.dtype)


def test_splitk_sparse_mla_2kv_and_1kv_and_all_masked():
    mx.random.seed(42)
    scale = 1.0 / math.sqrt(512)
    sinks = mx.random.normal((11,)).astype(mx.float32) * 0.5
    win = mx.random.normal((1, 133, 512)).astype(mx.bfloat16) * 0.1
    comp = mx.random.normal((1, 1024, 512)).astype(mx.bfloat16) * 0.1

    for S in (1, 5, 16):
        q = mx.random.normal((1, S, 11, 512)).astype(mx.bfloat16) * 0.1
        w_idx = mx.broadcast_to(mx.arange(64, dtype=mx.int32)[None, None, :], (1, S, 64))
        c_idx = mx.random.randint(-2, 1024, (1, S, 256), dtype=mx.int32)
        got2 = _fast_sparse_mla(q, [win, comp], [w_idx, c_idx], sinks, scale)
        assert got2 is not None
        ref2 = _ref_sparse_attention(q, [win, comp], [w_idx, c_idx], sinks, scale)
        mx.eval(got2, ref2)
        err2 = float(mx.max(mx.abs(got2.astype(mx.float32) - ref2.astype(mx.float32))).item())
        assert err2 < 5e-4, f"2-KV S={S} err={err2}"

        got1 = _fast_sparse_mla(q, [win], [w_idx], sinks, scale)
        assert got1 is not None
        ref1 = _ref_sparse_attention(q, [win], [w_idx], sinks, scale)
        mx.eval(got1, ref1)
        err1 = float(mx.max(mx.abs(got1.astype(mx.float32) - ref1.astype(mx.float32))).item())
        assert err1 < 5e-4, f"1-KV S={S} err={err1}"

    q_m = mx.random.normal((1, 2, 11, 512)).astype(mx.bfloat16) * 0.1
    wi_m = mx.full((1, 2, 4), -1, dtype=mx.int32)
    out_m = _sparse_attention(q_m, [win], [wi_m], sinks=sinks, scale=scale)
    mx.eval(out_m)
    assert not bool(mx.any(mx.isnan(out_m)).item())
    assert float(mx.max(mx.abs(out_m)).item()) == 0.0


def test_indexer_compact_16k_candidates_and_2d_gemm():
    mx.random.seed(7)
    args = ModelArgs(
        hidden_size=128,
        q_lora_rank=64,
        head_dim=64,
        qk_rope_head_dim=32,
        index_n_heads=8,
        index_head_dim=32,
        index_topk=16,
        compress_ratios=[1, 1],
        kv_source_layer_ids=[0],
        index_source_layer_ids=[0, 1],
        candidate_source_layer_id=0,
        candidate_topk_blocks=4,
        candidate_block_size=16,
    )
    idx0 = Indexer(args, layer_id=0)
    idx1 = Indexer(args, layer_id=1)
    rope = RoPE(32, 10000.0, None)

    x = mx.random.normal((1, 5, 128)).astype(mx.bfloat16)
    qr = mx.random.normal((1, 5, 64)).astype(mx.bfloat16)
    index_k = mx.random.normal((1, 128, 32)).astype(mx.bfloat16)

    sel0, cands = idx0.select(x, qr, index_k=index_k, candidates=None, rope=rope, start_pos=123)
    mx.eval(sel0, cands)
    assert cands is not None and cands.dtype == mx.int32
    assert cands.shape == (1, 5, 64)
    assert sel0.shape == (1, 5, 16)

    sel1, _ = idx1.select(x, qr, index_k=index_k, candidates=cands, rope=rope, start_pos=123)
    mx.eval(sel1)
    assert sel1.shape == (1, 5, 16)
    for s in range(5):
        allowed = set(int(v) for v in cands[0, s].tolist() if int(v) >= 0)
        for v in sel1[0, s].tolist():
            assert v == -1 or int(v) in allowed
