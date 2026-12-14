"""DeepSeek V4.1's family spec, as the master's placement and the runner's bootstrap read it."""

from exo.worker.engines.mlx.models.spec_registry import (
    fast_synch_allowed,
    placement_rules_for_model_type,
)


def test_v41_disables_fast_synch_and_other_models_keep_it() -> None:
    assert not fast_synch_allowed("deepseek_v41")
    assert fast_synch_allowed("deepseek_v4")
    assert fast_synch_allowed(None)


def test_v41_tensor_parallelism_supports_6_node_and_72_block_splits() -> None:
    rules = placement_rules_for_model_type("deepseek_v41")
    assert rules.tensor_parallel_divides == (72,)
    assert not rules.tensor_parallel_splits_kv_heads
    assert not rules.tensor_parallel_splits_hidden_size
    for n in (1, 2, 3, 4, 6, 8):
        assert all(d % n == 0 for d in rules.tensor_parallel_divides)


def _tiny_v41_args() -> "ModelArgs":
    from exo.worker.engines.mlx.models.deepseek_v41.model import ModelArgs

    return ModelArgs(
        model_type="deepseek_v41",
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        head_dim=32,
        q_lora_rank=32,
        qk_rope_head_dim=16,
        o_groups=2,
        o_lora_rank=32,
        moe_intermediate_size=64,
        n_routed_experts=4,
        num_experts_per_tok=2,
        sliding_window=8,
        compress_ratios=(0, 2, 1),
        kv_source_layer_ids=(1, 2),
        index_source_layer_ids=(1, 2),
        index_n_heads=2,
        index_head_dim=32,
        index_topk=4,
        hc_mult=2,
        hc_sinkhorn_iters=4,
        num_nextn_predict_layers=2,
        dspark_block_size=5,
        dspark_noise_token_id=63,
        dspark_target_layer_ids=(1, 2),
        dspark_markov_rank=16,
        dspark_n_routed_experts=4,
        dspark_num_experts_per_tok=2,
    )


def test_speculative_rollback_matches_sequential_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(123)
    args = _tiny_v41_args()
    model = Model(args)
    mx.eval(model.parameters())

    prompt = mx.array([[1, 2, 3, 4, 5, 6, 7]], dtype=mx.int32)
    block = mx.array([[8, 9, 10, 11, 12]], dtype=mx.int32)
    follow = mx.array([[15, 16]], dtype=mx.int32)

    for n_commit in (1, 2, 3, 4, 5):
        # Reference: prompt + exact n_commit tokens + follow
        ref_caches = model.make_cache()
        model(prompt, cache=ref_caches)
        for i in range(n_commit):
            model(block[:, i : i + 1], cache=ref_caches)
        ref_logits = model(follow, cache=ref_caches)
        mx.eval(ref_logits)

        # Speculative: prompt + 5-token verify + rollback to n_commit + follow
        spec_caches = model.make_cache()
        model(prompt, cache=spec_caches)
        snaps = [c.shallow_snapshot() for c in spec_caches]
        model(block, cache=spec_caches)
        for c, s in zip(spec_caches, snaps, strict=True):
            c.rollback_speculative(s, n_commit=n_commit, total_len=5)
        spec_logits = model(follow, cache=spec_caches)
        mx.eval(spec_logits)

        diff = float(mx.max(mx.abs(ref_logits - spec_logits)).item())
        assert diff < 1e-4, f"n_commit={n_commit}: max_diff={diff}"


def test_dspark_greedy_matches_standard_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(7)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=mx.int32)
    max_tokens = 14

    # Reference greedy 1-token-at-a-time decode
    ref_caches = model.make_cache()
    logits = model(prompt[None], cache=ref_caches)
    tok = int(mx.argmax(logits[0, -1]).item())
    ref_tokens = [tok]
    for _ in range(max_tokens - 1):
        logits = model(mx.array([[tok]], dtype=mx.int32), cache=ref_caches)
        tok = int(mx.argmax(logits[0, -1]).item())
        ref_tokens.append(tok)

    # DSpark speculative greedy decode
    spec_caches = model.make_cache()
    spec_tokens = [
        t
        for t, *_ in dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=spec_caches,
            max_tokens=max_tokens,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=True,
            eos_token_ids=set(),
        )
    ]
    assert spec_tokens == ref_tokens, f"DSpark {spec_tokens} != ref {ref_tokens}"


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()


def test_dspark_logprobs_and_temperature_decode() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.dspark import (
        DeepseekV41DSparkDrafter,
        dspark_decode_stream,
    )
    from exo.worker.engines.mlx.models.deepseek_v41.model import Model

    mx.random.seed(11)
    args = _tiny_v41_args()
    model = Model(args)
    drafter = DeepseekV41DSparkDrafter(args)
    mx.eval(model.parameters(), drafter.parameters())

    prompt = mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32)
    out = list(
        dspark_decode_stream(
            model=model,
            drafter=drafter,
            prompt_tokens=prompt,
            caches=model.make_cache(),
            max_tokens=10,
            sampler=lambda lp: mx.argmax(lp, axis=-1),
            logits_processors=[],
            greedy=False,
            want_logprobs=True,
            top_logprobs_k=5,
            temperature=0.7,
            min_p=0.05,
            seed=42,
            eos_token_ids=set(),
        )
    )
    assert len(out) == 10
    for tok, _ptps, _ptoks, _gtps, _cnt, lp_info in out:
        assert 0 <= tok < args.vocab_size
        assert lp_info is not None
        sel_lp, top_ids, top_vals = lp_info
        assert len(top_ids) == 5 and len(top_vals) == 5
        assert sel_lp <= 0.0
        assert all(top_vals[i] >= top_vals[i + 1] - 1e-6 for i in range(4))


def test_engram_sharded_device_matches_full_device() -> None:
    import mlx.core as mx

    from exo.worker.engines.mlx.models.deepseek_v41.model import EngramEmbedding

    mx.random.seed(5)
    rows, dim = 256, 64
    full = EngramEmbedding(rows=rows, dim=dim, on_device=True)
    full.weight = mx.random.randint(0, 126, shape=(rows, dim), dtype=mx.uint8)
    full.scale = mx.random.randint(120, 134, shape=(rows, dim // 32), dtype=mx.uint8)
    mx.eval(full.weight, full.scale)

    sharded = EngramEmbedding(rows=rows, dim=dim, on_device=False)
    sharded._shard_weights = [full.weight.view(mx.uint32)]
    sharded._shard_scales = [full.scale]
    sharded._shard_row_start = 0
    sharded._shard_row_end = rows
    sharded._shard_group = mx.distributed.init()
    sharded._shard_u32 = True

    ids = mx.array([[[0, 7, 128, 255], [1, 63, 199, 42]]], dtype=mx.int64)
    ref = full.lookup_device(ids, mx.bfloat16)
    got = sharded.lookup_sharded_device(ids, mx.bfloat16)
    mx.eval(ref, got)
    assert mx.array_equal(ref.view(mx.uint16), got.view(mx.uint16)).item()

