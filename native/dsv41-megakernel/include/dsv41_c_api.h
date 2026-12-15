#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// DeepSeek-V4.1-Flash Native Metal Megakernel + Zero-Copy RDMA Engine C ABI
// Consumed by EXO Python runner (ctypes) and dsv41_bench_ceiling.
// ============================================================================

#define DSV41_ABI_VERSION 40101u

typedef enum dsv41_sync_mode {
  DSV41_SYNC_SHARED_EVENT_SPIN = 0,  // Default: hardware-coherent MTLSharedEvent P-core spin-poll
  DSV41_SYNC_OVERLAP_DUAL_SLICE = 1, // Dual-slice pipelined RDMA overlapped with o_b/down_proj
  DSV41_SYNC_UMA_ATOMIC_PROBE = 2,   // Benchmark-only direct coherent(device) UMA atomic test
} dsv41_sync_mode_t;

typedef struct dsv41_engine_options {
  uint32_t abi_version;
  uint32_t rank;
  uint32_t world_size;
  uint32_t max_seq_len;
  uint32_t max_batch_slots;          // 1..8 concurrent users (default 4 for 1,200 TPS target)
  uint32_t sync_mode;                // dsv41_sync_mode_t
  uint32_t enable_dspark;            // 1 = 3-stage DSpark drafter
  uint32_t enable_pld;               // 1 = Prompt Lookup Decoding hybrid
  uint32_t enable_adaptive_dspark;   // 1 = auto-backoff on low-acceptance prose
  uint32_t enable_moe_dedup;         // 1 = read each unique expert ONCE across batch rows
  uint32_t use_metal4;               // 1 = prefer MTL4CommandQueue when available
  uint32_t persistent_tgs;           // 0 = auto-detect (60 or 80 on M3 Ultra)
  const char* model_dir;             // Path to DeepSeek-V4.1-Flash-1214 (or 1017) checkpoint
  const char* metallib_path;         // Optional precompiled dsv41_megakernel.metallib path
  const char* coordinator_addr;      // JACCL coordinator IP:port (for world_size > 1)
  const char* ibv_devices_json;      // JACCL IB devices matrix JSON (for world_size > 1)
  uint32_t lockstep_all_ranks;       // 0=standalone (ranks 1..N run worker_loop), 1=EXO lockstep (all ranks call step_batch)
} dsv41_engine_options_t;

typedef struct dsv41_slot_request {
  uint64_t request_id;
  const int32_t* prompt_tokens;
  uint32_t prompt_len;
  uint32_t max_new_tokens;
  float temperature;
  float top_p;
  float min_p;
  int32_t top_k;
  uint64_t seed;
  const int32_t* eos_tokens;
  uint32_t eos_count;
} dsv41_slot_request_t;

typedef struct dsv41_emitted_token {
  uint64_t request_id;
  uint32_t slot_id;
  int32_t token_id;
  float logprob;
  uint8_t is_finished;               // 0=running, 1=eos, 2=length, 3=cancelled
  uint8_t draft_source;              // 0=plain, 1=dspark, 2=pld
  uint16_t _pad;
} dsv41_emitted_token_t;

typedef struct dsv41_engine_stats {
  uint64_t total_steps;
  uint64_t total_tokens_emitted;
  uint64_t total_draft_tokens;
  uint64_t total_accepted_tokens;
  uint64_t pld_accepted_tokens;
  uint64_t dspark_accepted_tokens;
  uint64_t total_collectives;
  double mean_step_ms;
  double mean_gpu_ms;
  double mean_rdma_ms;
  double mean_collective_us;
  double aggregate_tps;
  double per_user_tps;
  uint32_t active_slots;
  uint32_t backend_kind;             // 0=ref_cpu, 1=metal3, 2=metal4
  uint32_t gpu_cores;
  uint32_t overlap_enabled;
} dsv41_engine_stats_t;

typedef struct dsv41_ceiling_bench_result {
  double rdma_10kb_us;               // S=1 hidden all_sum
  double rdma_50kb_us;               // S=5 DSpark verify all_sum
  double rdma_200kb_us;              // B=4 x S=5 batched verify all_sum
  double event_handoff_us;           // MTLSharedEvent P-core spin-poll round-trip
  double uma_atomic_us;              // Experimental coherent(device) UMA probe (-1 if unsupported)
  double overlap_gain_pct;           // Effective collective hiding from Dual-Slice overlap
  double b1_plain_tps;               // Single-user plain S=1 tok/s
  double b1_dspark_tps;              // Single-user DSpark tok/s
  double b4_per_user_tps;            // 4-user continuous batching per-user tok/s
  double b4_aggregate_tps;           // 4-user aggregate tok/s (target >= 1,200)
} dsv41_ceiling_bench_result_t;

typedef struct dsv41_engine dsv41_engine_t;

uint32_t dsv41_abi_version(void);
const char* dsv41_backend_name(void);

dsv41_engine_t* dsv41_engine_create(const dsv41_engine_options_t* opts, char* err_buf, size_t err_cap);
void dsv41_engine_destroy(dsv41_engine_t* engine);

// Submit a sequence to an available continuous-batching slot. Returns slot_id (>=0) or negative errno.
int32_t dsv41_slot_submit(dsv41_engine_t* engine, const dsv41_slot_request_t* req);
int32_t dsv41_slot_cancel(dsv41_engine_t* engine, uint64_t request_id);

// Execute one batched prefill/decode/speculative-verify step across all active slots (B=1..8).
// Returns number of emitted tokens written to out_tokens (up to out_cap), or negative on error.
int32_t dsv41_step_batch(
    dsv41_engine_t* engine,
    dsv41_emitted_token_t* out_tokens,
    uint32_t out_cap);

int32_t dsv41_engine_get_stats(const dsv41_engine_t* engine, dsv41_engine_stats_t* out_stats);

// Run built-in hardware-ceiling microbenchmark (RDMA + sync + B=1 & B=4 roofline)
int32_t dsv41_run_ceiling_bench(
    dsv41_engine_t* engine,
    uint32_t iters,
    dsv41_ceiling_bench_result_t* out_res);

// Optional exact Engram compressed token map + PCG64 hash multipliers/primes/offsets
// matching model.py::NgramHasher bit-for-bit. Also auto-loaded from
// `<model_dir>/.dsv41_engram_hash_table.bin` if present.
typedef struct dsv41_engram_hash_config {
  const int32_t* token_map;          // [vocab_size] compressed token IDs
  uint32_t vocab_size;               // 129280
  int32_t pad_compressed_id;         // token_map[pad_token_id]
  int64_t multipliers[2][4];         // per-engram-layer odd multipliers
  int64_t primes[2][24];             // per-engram-layer (3 ngrams x 8 heads) primes
  int64_t offsets[2][24];            // cumulative row offsets within embed table
} dsv41_engram_hash_config_t;

int32_t dsv41_engine_set_engram_hasher(
    dsv41_engine_t* engine,
    const dsv41_engram_hash_config_t* cfg);

// Direct lockstep single-step forward API for numerical parity verification against model.py
// and direct EXO runner integration. Runs exact Metal+RDMA forward on (tokens, slot_ids,
// seq_positions)[0..num_rows-1], writes argmax token + logprob (+ optional full logits [S, V]).
int32_t dsv41_engine_forward_step(
    dsv41_engine_t* engine,
    const int32_t* tokens,
    const uint32_t* slot_ids,
    const uint32_t* seq_positions,
    uint32_t num_rows,
    int32_t* out_argmax_tokens,
    float* out_logprobs,
    float* out_logits);

// Reset all KV / CSA2 / Compressor / Engram / DSpark state for a slot across all ranks.
int32_t dsv41_slot_reset(dsv41_engine_t* engine, uint32_t slot_id);

// Lockstep TP=6 worker loop for non-zero ranks (Ranks 1..N) in pure C++20 mode.
// Receives Rank 0's StepControlPacket over TB5 RDMA broadcast, runs exact Metal forward + collectives,
// and exits cleanly when Rank 0 broadcasts shutdown.
int32_t dsv41_worker_loop(dsv41_engine_t* engine);
void dsv41_engine_request_shutdown(dsv41_engine_t* engine);

// Lightweight control-plane collectives over the engine's single TB5 RDMA transport
// (eliminates duplicate jaccl::Group / QP exhaustion when running inside EXO).
int32_t dsv41_engine_all_gather_bytes(
    dsv41_engine_t* engine,
    const void* send_buf,
    void* recv_buf,
    uint32_t bytes_per_rank);
int32_t dsv41_engine_all_sum_i32(
    dsv41_engine_t* engine,
    int32_t local_val,
    int32_t* out_sum);
int32_t dsv41_engine_barrier(dsv41_engine_t* engine);

#ifdef __cplusplus
}  // extern "C"
#endif
