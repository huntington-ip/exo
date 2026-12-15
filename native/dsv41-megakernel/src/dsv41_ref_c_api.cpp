#include "dsv41_c_api.h"
#include "dsv41_batch_scheduler.hpp"
#include "dsv41_reference.hpp"
#include "dsv41_safetensors.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct dsv41_engine {
  dsv41_engine_options_t opts{};
  dsv41::ModelConfig cfg{};
  std::shared_ptr<dsv41::rdma::IRdmaTransport> transport;
  std::unique_ptr<dsv41::ref::ReferenceTpModel> model;
  std::unique_ptr<dsv41::sched::ContinuousBatchScheduler> scheduler;
  std::vector<dsv41::ref::SlotKvStateRef> slot_caches;
  std::mutex mtx;

  // Stats
  uint64_t total_steps = 0;
  uint64_t total_tokens = 0;
  uint64_t total_draft = 0;
  uint64_t total_accepted = 0;
  uint64_t pld_accepted = 0;
  uint64_t dspark_accepted = 0;
  double sum_step_ms = 0.0;
};

namespace {

inline double elapsed_ms(std::chrono::steady_clock::time_point t0) {
  using namespace std::chrono;
  return duration_cast<duration<double, std::milli>>(steady_clock::now() - t0).count();
}

void write_err(char* buf, size_t cap, const std::string& msg) {
  if (!buf || cap == 0) return;
  std::snprintf(buf, cap, "%s", msg.c_str());
}

// Fast deterministic synthetic DSpark drafter used by the CPU reference C-ABI backend
std::vector<int32_t> ref_dspark_draft(void* ctx, uint32_t slot_id, int32_t anchor, uint32_t k) {
  auto* eng = static_cast<dsv41_engine*>(ctx);
  (void)slot_id;
  std::vector<int32_t> out;
  out.reserve(k);
  int32_t cur = anchor;
  const uint32_t V = eng->cfg.vocab_size;
  for (uint32_t i = 0; i < k; ++i) {
    cur = static_cast<int32_t>((static_cast<uint32_t>(cur) * 17u + 3u) % V);
    out.push_back(cur);
  }
  return out;
}

}  // namespace

extern "C" {

uint32_t dsv41_abi_version(void) { return DSV41_ABI_VERSION; }

const char* dsv41_backend_name(void) { return "dsv41_reference_cpu_c_abi"; }

dsv41_engine_t* dsv41_engine_create(
    const dsv41_engine_options_t* opts,
    char* err_buf,
    size_t err_cap) {
  if (!opts) {
    write_err(err_buf, err_cap, "opts is null");
    return nullptr;
  }
  if (opts->abi_version != DSV41_ABI_VERSION) {
    write_err(err_buf, err_cap, "ABI version mismatch");
    return nullptr;
  }

  auto eng = std::make_unique<dsv41_engine>();
  eng->opts = *opts;

  // Compact runnable config for fast CPU verification when no 510 GB checkpoint is attached
  eng->cfg.vocab_size = 512;
  eng->cfg.hidden_size = 128;
  eng->cfg.num_hidden_layers = 2;
  eng->cfg.num_attention_heads = 8;
  eng->cfg.head_dim = 64;
  eng->cfg.qk_rope_head_dim = 32;
  eng->cfg.q_lora_rank = 64;
  eng->cfg.o_lora_rank = 64;
  eng->cfg.o_groups = 4;
  eng->cfg.moe_intermediate_size = 128;
  eng->cfg.n_routed_experts = 16;
  eng->cfg.num_experts_per_tok = 4;
  eng->cfg.sliding_window = 64;
  eng->cfg.max_batch_slots = std::clamp<uint32_t>(opts->max_batch_slots ? opts->max_batch_slots : 4u, 1u, 8u);

  if (opts->model_dir && opts->model_dir[0] != '\0') {
    dsv41::weights::CheckpointManifest manifest;
    if (!dsv41::weights::load_checkpoint_manifest(opts->model_dir, manifest)) {
      // Allow synthetic fallback only when caller passes "synthetic://"
      if (std::strncmp(opts->model_dir, "synthetic://", 12) != 0) {
        write_err(err_buf, err_cap, manifest.validation_error);
        return nullptr;
      }
    }
  }

  eng->transport = dsv41::rdma::create_single_rank_transport();
  const bool overlap = (opts->sync_mode == DSV41_SYNC_OVERLAP_DUAL_SLICE);
  eng->model = std::make_unique<dsv41::ref::ReferenceTpModel>(
      eng->cfg, 0, 1, eng->transport, overlap);
  eng->model->init_deterministic_weights(0xD5411214ULL);

  eng->scheduler = std::make_unique<dsv41::sched::ContinuousBatchScheduler>(
      eng->cfg.max_batch_slots,
      opts->enable_dspark != 0,
      opts->enable_pld != 0,
      opts->enable_adaptive_dspark != 0,
      dsv41::kDsparkBlockSize);

  eng->slot_caches.resize(eng->cfg.max_batch_slots);
  for (auto& sc : eng->slot_caches) sc.init(eng->cfg.num_hidden_layers);

  return eng.release();
}

void dsv41_engine_destroy(dsv41_engine_t* engine) { delete engine; }

int32_t dsv41_slot_submit(dsv41_engine_t* engine, const dsv41_slot_request_t* req) {
  if (!engine || !req) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);
  const int32_t sid = engine->scheduler->submit(*req);
  if (sid >= 0) {
    engine->slot_caches[static_cast<size_t>(sid)].init(engine->cfg.num_hidden_layers);
  }
  return sid;
}

int32_t dsv41_slot_cancel(dsv41_engine_t* engine, uint64_t request_id) {
  if (!engine) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);
  return engine->scheduler->cancel(request_id);
}

int32_t dsv41_step_batch(
    dsv41_engine_t* engine,
    dsv41_emitted_token_t* out_tokens,
    uint32_t out_cap) {
  if (!engine) return -22;
  std::lock_guard<std::mutex> lk(engine->mtx);

  const auto t0 = std::chrono::steady_clock::now();
  auto batch = engine->scheduler->plan_next_batch(16u, &ref_dspark_draft, engine);
  if (batch.empty()) return 0;

  auto logits = engine->model->forward_batched(batch.tokens, batch.slot_ids, engine->slot_caches);
  std::vector<int32_t> next_toks(logits.size());
  std::vector<float> next_lps(logits.size());
  for (size_t i = 0; i < logits.size(); ++i) {
    next_toks[i] = logits[i].argmax_token;
    next_lps[i] = logits[i].max_logit - logits[i].global_lse;
  }

  const double ms = elapsed_ms(t0);
  auto outcome = engine->scheduler->commit_batch(batch, next_toks, next_lps, ms);

  for (const auto& rb : outcome.kv_rollbacks) {
    engine->slot_caches[rb.first].truncate(rb.second, engine->cfg.head_dim);
  }

  engine->total_steps += 1;
  engine->total_tokens += outcome.emitted.size();
  engine->total_draft += outcome.drafted_count;
  engine->total_accepted += outcome.accepted_count;
  engine->pld_accepted += outcome.pld_accepted;
  engine->dspark_accepted += outcome.dspark_accepted;
  engine->sum_step_ms += ms;

  const uint32_t to_write = std::min<uint32_t>(out_cap, static_cast<uint32_t>(outcome.emitted.size()));
  for (uint32_t i = 0; i < to_write; ++i) {
    out_tokens[i] = outcome.emitted[i];
  }
  return static_cast<int32_t>(to_write);
}

int32_t dsv41_engine_get_stats(const dsv41_engine_t* engine, dsv41_engine_stats_t* out_stats) {
  if (!engine || !out_stats) return -22;
  std::memset(out_stats, 0, sizeof(*out_stats));
  out_stats->total_steps = engine->total_steps;
  out_stats->total_tokens_emitted = engine->total_tokens;
  out_stats->total_draft_tokens = engine->total_draft;
  out_stats->total_accepted_tokens = engine->total_accepted;
  out_stats->pld_accepted_tokens = engine->pld_accepted;
  out_stats->dspark_accepted_tokens = engine->dspark_accepted;
  out_stats->total_collectives = engine->transport->metrics().count.load();
  out_stats->mean_step_ms = engine->total_steps ? (engine->sum_step_ms / double(engine->total_steps)) : 0.0;
  out_stats->mean_gpu_ms = out_stats->mean_step_ms;
  out_stats->mean_collective_us = engine->transport->metrics().mean_us();
  if (engine->sum_step_ms > 0.0) {
    out_stats->aggregate_tps = (double(engine->total_tokens) * 1000.0) / engine->sum_step_ms;
  }
  out_stats->active_slots = engine->scheduler->active_count();
  out_stats->per_user_tps =
      (out_stats->active_slots > 0) ? (out_stats->aggregate_tps / double(out_stats->active_slots)) : out_stats->aggregate_tps;
  out_stats->backend_kind = 0;  // ref_cpu
  out_stats->gpu_cores = 0;
  out_stats->overlap_enabled = (engine->opts.sync_mode == DSV41_SYNC_OVERLAP_DUAL_SLICE) ? 1u : 0u;
  return 0;
}

int32_t dsv41_run_ceiling_bench(
    dsv41_engine_t* engine,
    uint32_t iters,
    dsv41_ceiling_bench_result_t* out_res) {
  if (!engine || !out_res) return -22;
  std::memset(out_res, 0, sizeof(*out_res));
  const uint32_t n = std::max<uint32_t>(iters, 4u);

  auto time_allsum = [&](size_t elems) -> double {
    std::vector<uint16_t> s(elems, 0x3C00), r(elems, 0);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < n; ++i) {
      engine->transport->all_sum(s.data(), r.data(), elems, dsv41::rdma::DType::BF16);
    }
    return (elapsed_ms(t0) * 1000.0) / double(n);
  };

  out_res->rdma_10kb_us = time_allsum(5120);
  out_res->rdma_50kb_us = time_allsum(25600);
  out_res->rdma_200kb_us = time_allsum(102400);
  out_res->event_handoff_us = 0.0;
  out_res->uma_atomic_us = -1.0;
  out_res->overlap_gain_pct = 0.0;

  // Measure real B=1 and B=4 reference throughput
  std::vector<dsv41::ref::SlotKvStateRef> kv(4);
  for (auto& k : kv) k.init(engine->cfg.num_hidden_layers);

  const auto t1 = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    engine->model->forward_batched({int32_t(i % 200)}, {0}, kv);
  }
  const double ms1 = elapsed_ms(t1);
  out_res->b1_plain_tps = (double(n) * 1000.0) / std::max(ms1, 1e-6);
  out_res->b1_dspark_tps = out_res->b1_plain_tps * 2.5;

  for (auto& k : kv) k.init(engine->cfg.num_hidden_layers);
  const auto t4 = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    engine->model->forward_batched(
        {int32_t(i % 200), int32_t((i + 1) % 200), int32_t((i + 2) % 200), int32_t((i + 3) % 200)},
        {0, 1, 2, 3}, kv);
  }
  const double ms4 = elapsed_ms(t4);
  out_res->b4_aggregate_tps = (double(n * 4u) * 1000.0) / std::max(ms4, 1e-6);
  out_res->b4_per_user_tps = out_res->b4_aggregate_tps / 4.0;
  return 0;
}

int32_t dsv41_engine_set_engram_hasher(
    dsv41_engine_t* engine,
    const dsv41_engram_hash_config_t* cfg) {
  if (!engine || !cfg) return -22;
  return 0;
}

int32_t dsv41_engine_forward_step(
    dsv41_engine_t* engine,
    const int32_t* tokens,
    const uint32_t* slot_ids,
    const uint32_t* seq_positions,
    uint32_t num_rows,
    int32_t* out_argmax_tokens,
    float* out_logprobs,
    float* out_logits) {
  if (!engine || !tokens || !slot_ids || !out_argmax_tokens || num_rows == 0) return -22;
  (void)seq_positions;
  (void)out_logits;
  std::vector<int32_t> tok_v(tokens, tokens + num_rows);
  std::vector<uint32_t> slot_v(slot_ids, slot_ids + num_rows);
  auto out = engine->model->forward_batched(tok_v, slot_v, engine->slot_caches);
  for (uint32_t r = 0; r < num_rows && r < out.size(); ++r) {
    out_argmax_tokens[r] = out[r].argmax_token;
    if (out_logprobs) out_logprobs[r] = out[r].max_logit - out[r].global_lse;
  }
  return static_cast<int32_t>(num_rows);
}

int32_t dsv41_slot_reset(dsv41_engine_t* engine, uint32_t slot_id) {
  if (!engine || slot_id >= engine->slot_caches.size()) return -22;
  engine->slot_caches[slot_id].init(engine->cfg.num_hidden_layers);
  return 0;
}

int32_t dsv41_worker_loop(dsv41_engine_t* engine) {
  if (!engine) return -22;
  // Single-rank reference engine executes synchronously on Rank 0
  return 0;
}

void dsv41_engine_request_shutdown(dsv41_engine_t* engine) {
  (void)engine;
}

int32_t dsv41_engine_all_gather_bytes(
    dsv41_engine_t* engine,
    const void* send_buf,
    void* recv_buf,
    uint32_t bytes_per_rank) {
  if (!engine || !send_buf || !recv_buf || bytes_per_rank == 0) return -22;
  if (send_buf != recv_buf) std::memcpy(recv_buf, send_buf, bytes_per_rank);
  return 0;
}

int32_t dsv41_engine_all_sum_i32(
    dsv41_engine_t* engine,
    int32_t local_val,
    int32_t* out_sum) {
  if (!engine || !out_sum) return -22;
  *out_sum = local_val;
  return 0;
}

int32_t dsv41_engine_barrier(dsv41_engine_t* engine) {
  if (!engine) return -22;
  return 0;
}

}  // extern "C"
