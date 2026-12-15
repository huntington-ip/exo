# dsv41-megakernel

Pure C++20 + Metal 3.2/4.0 fused megakernel, zero-copy Apple Thunderbolt 5 RDMA engine (with bundled `jaccl-fast`), continuous batching scheduler (`B = 1..8`), parallel `mmap` safetensors weight loader, and zero-Python OpenAI-compatible HTTP/SSE server for **DeepSeek-V4.1-Flash (1214 & 1017)** on 6x Apple M3 Ultra clusters.

## Architecture Highlights

- **24 Fused Metal 3.2/4.0 Compute Kernels (`shaders/dsv41_megakernel.metal`)**:
  - 4-stream HyperConnection (mHC) + 20-iteration Sinkhorn-Knopp (`dsv41_mhc_collapse_and_norm`, `dsv41_mhc_expand_dual_slice_bf16`, `dsv41_final_collapse_rms_norm`)
  - Exact DeepSeek-V4.1 RoPE (`theta=10000` plain on layers 0-1, `theta=160000` YaRN factor=16 on layers 2-39) + Split-K Sparse MLA with exact inverse RoPE (`dsv41_rope_q_and_kv_append`, `dsv41_sparse_mla_2kv_splitk`, `dsv41_sparse_mla_splitk_reduce_invrope`)
  - Exact TP=6 group-sharded `o_a_proj` (`o_groups=8`, `o_lora_rank=1024`, `8192` total) and `o_b_proj` dual-slice MXFP8 projection (`dsv41_attn_oa_group_sparse_mxfp8`, `dsv41_mxfp8_gemm_tiled`)
  - O(N) 3-pass MSB radix top-512 Lightning Indexer + multi-thread MoE router with batch expert deduplication (`dsv41_moe_router_score_mt`, `dsv41_moe_router_topk_dedup`)
  - 128-bit `uint4` MXFP4 routed expert GEMM + `uchar4` MXFP8 shared expert GEMM + fused dual-slice down projection (`dsv41_moe_routed_mxfp4_gate_up_2d`, `dsv41_moe_shared_mxfp8_gate_up_2d`, `dsv41_moe_down_fused_slice_to_bf16`)
  - Vocab-sharded 2-stage LM head reducing RDMA AllGather to 16 bytes/row (`dsv41_lm_head_vocab_tiled_stage1`, `dsv41_lm_head_vocab_reduce_stage2`)
  - 128-byte-padded `coherent(device) GridBarrierLayout` persistent super-kernel probe (`dsv41_persistent_superkernel_probe`)
- **Zero-Copy TB5 RDMA + Dual-Slice Overlap (`src/dsv41_rdma_engine.cpp`, `src/dsv41_metal_runtime.mm`)**:
  - Bundles `jaccl-fast` (native Apple `/usr/lib/librdma.dylib` `IBV_QPT_UC`, `IBV_MTU_4096`, `fe80::` link-local GID, `<= 3.0 MiB` Apple RQ clamp) directly into `libdsv41_megakernel.dylib`.
  - Overlaps Slice 0 TB5 RDMA `AllSum` (BF16) with Slice 1 Metal GPU projection using `MTLSharedEvent` and a dedicated P-core spin-polling worker (`QOS_CLASS_USER_INTERACTIVE`).
  - Rank 0 broadcasts a compact `StepControlPacket` over TB5 RDMA to Ranks 1..5 running `dsv41_worker_loop()` for lockstep zero-Python 6-Mac execution.
- **Parallel `mmap` Weight Loader (`src/dsv41_metal_weights.mm`, `src/dsv41_safetensors.cpp`)**:
  - 16-thread `mmap` streaming directly from raw HuggingFace `.safetensors` shards (48 shards for 1214 including both 94.6 GB Engram tables) into `MTLStorageModeShared` GPU buffers with exact TP=6 slicing and strict `1017`/`1214` mix rejection.
- **Pure C++20 Zero-Python Serving Stack (`dsv41_server`)**:
  - Native OpenAI-compatible HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/stats`, `/v1/benchmark`, `/state`, `/health`).
  - Authentic byte-level BPE tokenizer (`tokenizer.json` `vocab`, `added_tokens`, `merges`, DeepSeek-V4.1 chat template).
  - Continuous batching scheduler (`B = 1..8`, `S_total <= 40` rows/round) with Prompt Lookup Decoding (PLD), Adaptive DSpark backoff, and O(1) KV rollback.

## Build & Run

### 1. macOS Apple Silicon (6x M3 Ultra Cluster)
```bash
# Build native Metal 3.2/4.0 metallib, libdsv41_megakernel.dylib (with bundled jaccl-fast), dsv41_server, and dsv41_bench_ceiling:
./build.sh ./build

# Measure hardware ceiling (RDMA 10KB/50KB/200KB, MTLSharedEvent vs UMA atomic handoff, dual-slice overlap, B=1/B=4 TPS):
./build/dsv41_bench_ceiling --metallib ./build/dsv41_megakernel.metallib --iters 64

# One-command 6-Mac cluster launch (download ~600 GB 1214 weights if missing, build native stack on all 6 nodes, launch Rank 0 server + Ranks 1..5 workers):
DSV41_NATIVE_SERVER=1 ./scripts/exo_v41_cluster.sh up
```

### 2. Direct Pure C++20 Server Launch (Single or 6-Mac Cluster)
```bash
# Rank 0 (HTTP/SSE coordinator on port 52415):
./build/dsv41_server \
  --model-dir ~/.exo/models/deepseek-ai--DeepSeek-V4.1-Flash-1214 \
  --metallib ./build/dsv41_megakernel.metallib \
  --port 52415 --rank 0 --world-size 6 --max-batch-slots 4 \
  --coordinator <rank0-ip:port> --ibv-devices <path-to-ibv_devices.json>

# Ranks 1..5 (headless lockstep RDMA workers, auto-entered when --rank > 0):
./build/dsv41_server \
  --model-dir ~/.exo/models/deepseek-ai--DeepSeek-V4.1-Flash-1214 \
  --metallib ./build/dsv41_megakernel.metallib \
  --rank <1..5> --world-size 6 \
  --coordinator <rank0-ip:port> --ibv-devices <path-to-ibv_devices.json>
```

### 3. Linux Portable Verification Suite (18 ASan + UBSan Tests)
```bash
./build.sh ./build
./build/test_megakernel_suite
```
