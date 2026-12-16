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

### 3. Linux Portable Verification Suite (20 ASan + UBSan Tests)
```bash
./build.sh ./build
./build/test_megakernel_suite
```

## Selecting rows for the vocabulary projection

Scheduled forward passes use command 7. Rank zero sends a 64-bit row mask inside the existing 704-byte control packet. Every rank gathers the same source rows during final normalization and uses the compact count for the LM head and collectives. An unfinished prompt needs no logits. A finished prompt needs its last row, and speculative verification needs all its rows. KV updates and hidden capture still cover the complete batch. Direct forward calls retain command 1 and the full vocabulary interface.

**Upgrade all ranks together.** The scheduler command and buffer 5 of the final normalization shader require matching runtime and shader versions. Use a clean build directory to avoid loading a stale metallib. The host Engram path uses at most 12 concurrent reads per process. The GPU-sharded Engram path keeps its original lookup behavior.

### Check against the previous Metal implementation

Run from this directory on Apple Silicon. The test uses signed synthetic inputs, a 5,120-wide hidden state and a shard of 21,547 vocabulary entries. It compares all selected FP32 logits and greedy summaries byte for byte, including mixed rows and unchanged 1-, 5- and 40-row workloads. Timing covers final normalization and the local vocabulary projection. It excludes networking, the transformer layers and host sampling.

```bash
out=$(mktemp -d)
git show 4a2abb167a2f5d9921841d10f155d32cdc36addc:native/dsv41-megakernel/shaders/dsv41_megakernel.metal > "$out/base.metal"
xcrun clang++ -std=c++20 -O3 -fobjc-arc -Iinclude -framework Foundation -framework Metal \
  tests/test_logit_rows.mm -o "$out/check"
"$out/check" "$out/base.metal" shaders/dsv41_megakernel.metal
```

### Concurrent decoding

With adaptive drafting enabled, the scheduler skips prompt lookup at four or more active decode slots. A failed proposal makes every other stream wait for target verification. With three or fewer slots the lookup can run again. The existing single-stream DSpark behavior is unchanged. The native suffix matcher skips overlapping matches to keep every proposed token within the earlier history.

For up to 32 row/expert assignments, one SIMD group assigns deduplicated expert slots. Each lane counts prior occurrences of its expert. An exclusive prefix sum of first occurrences gives the compact slot index. This preserves first-appearance order and the existing BF16 down projection. Larger batches retain the original routing implementation. The Metal regression test checks both routing metadata and BF16 outputs for top-3 and top-6 selections.

### Single-stream DSpark tuning

The Metal engine reads two optional settings when it starts. Both preserve existing behavior when unset. Set them consistently on all ranks.

* `DSV41_DSPARK_WIDTH` sets the maximum number of proposed tokens from 1 to 4. The default is 4. Verification also includes the anchor token. Use the engine's existing DSpark and prompt lookup switches to disable drafting entirely.
* `DSV41_DSPARK_MIN_SCORE` sets a nonpositive cumulative threshold for a single DSpark stream. Zero disables the cutoff. A starting value for prose experiments is `-0.8`. Each Markov step scores its winning logit relative to the log-sum-exp of tile maxima. Rank zero verifies only the prefix whose running sum stays at or above the threshold. It may send just the anchor. All ranks still complete every Markov collective. This threshold does not apply to prompt lookup.

For prose trials disable prompt lookup to isolate DSpark. The target model still verifies every proposed token. Varying verification length can change the output, including at temperature zero. Compare generated text as well as decode speed when selecting a setting.

### Reproducible single-stream verification

For a single sequence with two through eight scored rows, the router stores each row's choices in its own top-k order. The down projection uses the serial four-lane reduction for each output column, then the engine performs one full-width reduction. Mixed slots and partial prefill keep the deduplicated path. Deploy the shader with its matching runtime. The verification grid now uses a separate Y coordinate for each row.

The scheduler caps the number of proposals before position 128 so a future row cannot activate compressed attention for a token in the initial sliding window. Both the split-K target attention and the DSpark attention shaders synchronize reads of the shared score before reusing its storage.

Sampling uses the request seed and draws only for emitted tokens, including a correction or bonus token. Reusing a slot resets its generator. The existing zero-seed fallback is 42. Repeating a prompt with an explicit seed can produce different text from earlier versions that shared a generator across requests. A fixed seed alone cannot guarantee identical output across all compute paths.

Compare cold requests with matching prompts, sampling settings, and seeds. Reset each inactive slot on all ranks before each test. This isolates verification from changes in prefill chunk lengths caused by prefix caching. The Metal regression test compares two through eight verification rows with the original serial shader, including tied router scores and experts shared by multiple rows.

The ratio-two compressor keeps 32 pending pairs per slot. A 40-row prefill can write 20 even positions before consuming the previous chunk's final even position. Older eight-entry rings could alias writes 16 tokens apart. The host allocates the ring and the shader computes the stride, so both versions must match. The Metal test checks preservation of the previous row and each new even row across a full chunk and ring wrap.
