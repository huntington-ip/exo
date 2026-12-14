from exo.worker.engines.mlx.models.spec import FamilySpec, PlacementRules

SPEC = FamilySpec(
    name="deepseek_v41",
    model_types=frozenset({"deepseek_v41"}),
    tensor_parallel_architectures=frozenset({"DeepseekV41ForCausalLM"}),
    placement=PlacementRules(
        # DeepSeek V4.1 shards attention heads (arbitrary world size with head-aligned
        # output-group slices), expert intermediates (2304 = 72 * 32), and vocab-sharded
        # lm_head without splitting hidden_size (5120) or the single compressed KV head.
        tensor_parallel_splits_hidden_size=False,
        tensor_parallel_splits_kv_heads=False,
        # Expert intermediate size has 72 32-element quantization blocks, so 1, 2, 3, 4,
        # 6, 8, 9, 12, ... nodes all divide cleanly with exact FP4/FP8 block alignment.
        tensor_parallel_divides=(72,),
    ),
    # MLX_METAL_FAST_SYNCH=1 uses a spin-wait Metal FastFence that can non-deterministically
    # deadlock in mlx::core::Fence::wait during RDMA collectives on multi-Mac clusters.
    fast_synch=False,
)
