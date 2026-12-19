#pragma once

#include <cstdint>
#include <deque>
#include <random>
#include <unordered_set>
#include <vector>

#include "dsv41_c_api.h"
#include "dsv41_config.hpp"

namespace dsv41 {
namespace sched {

// ============================================================================
// Prompt Lookup Decoding (PLD) Hybrid Suffix Matcher
// Zero-cost O(N) rolling n-gram suffix draft over prompt + generated tokens.
// Massive win on code edits, JSON, tool calls, and long-context extraction!
// ============================================================================

struct PldResult {
  std::vector<int32_t> draft_tokens;
  uint32_t matched_ngram = 0;
};

PldResult prompt_lookup_draft(
    const std::vector<int32_t>& history,
    uint32_t max_draft = 7,
    uint32_t min_ngram = 3,
    uint32_t max_ngram = 6);

// ============================================================================
// Adaptive DSpark Controller (mirrors ds4-v41-m3ultra PUBLIC_CONTROLLER)
// Measure serial and drafted costs per slot and back off after low acceptance.
// ============================================================================

// Markov scores normalize the winning token against per-tile maxima. This
// measures concentration, not the probability of target acceptance.
struct DraftPrefix {
  double minimum;
  double score = 0;
  bool stopped = false;

  bool keep(float log_score) noexcept {
    if (minimum == 0) return true;  // Default: verify the full draft.
    score += log_score;
    if (!std::isfinite(score) || score < minimum) stopped = true;
    return !stopped;
  }
};

class AdaptiveDsparkController {
 public:
  explicit AdaptiveDsparkController(bool enabled = true) : enabled_(enabled) {}

  bool should_draft() const noexcept;
  void record_serial_step(double step_ms) noexcept;
  void record_draft_round(uint32_t drafted, uint32_t accepted, double round_ms) noexcept;

  uint32_t cooldown_remaining() const noexcept { return cooldown_remaining_; }
  double recent_acceptance_rate() const noexcept;

 private:
  bool enabled_ = true;
  uint32_t warmup_serial_left_ = 0;  // Draft immediately from token 1 (fixed Mission 1 regression)
  uint32_t cooldown_remaining_ = 0;
  uint32_t backoff_len_ = 16;
  double serial_ema_ms_ = 0.0;       // Uninitialized until measured; never assume 5.5ms!
  double cumulative_loss_ms_ = 0.0;
  uint32_t window_rounds_ = 0;
  uint64_t total_drafted_ = 0;
  uint64_t total_accepted_ = 0;
};

// ============================================================================
// Continuous Batching Slot State & Scheduler (B = 1..8 concurrent users)
// Packs all active slots into ONE S_total <= 40 forward pass per round!
// ============================================================================

struct BatchSlot {
  bool active = false;
  bool prefilled = false;
  uint32_t slot_id = 0;
  uint64_t request_id = 0;

  std::vector<int32_t> history;
  uint32_t prompt_len = 0;
  uint32_t prefill_cursor = 0;
  uint32_t max_new_tokens = 1024;
  uint32_t emitted_tokens = 0;

  float temperature = 0.0f;
  float top_p = 1.0f;
  float min_p = 0.05f;
  int32_t top_k = 0;
  std::mt19937 rng{42};
  void reset_rng(uint64_t seed) {
    // Retain the original first draw for the default seed.
    if (seed >> 32) {
      std::seed_seq words{uint32_t(seed), uint32_t(seed >> 32)};
      rng.seed(words);
    } else {
      rng.seed(seed ? uint32_t(seed) : 42u);
    }
  }
  std::unordered_set<int32_t> eos_tokens;

  int32_t pending_anchor_token = 0;
  AdaptiveDsparkController dspark_ctrl;
};

// Only draw samples that commit_batch can consume. The correction token
// replaces the first rejected proposal. A full match earns one bonus draw.
template <class Sample>
void sample_verified_prefix(const std::vector<int32_t>& draft,
                            const std::unordered_set<int32_t>& eos,
                            Sample sample) {
  for (uint32_t j = 0; ; ++j) {
    const int32_t token = sample(j);
    if (j == draft.size() || token != draft[j] || eos.count(token)) return;
  }
}

struct ScheduledBatch {
  // Flattened rows across all active slots for ONE fused megakernel pass
  std::vector<int32_t> tokens;
  std::vector<uint32_t> slot_ids;
  std::vector<uint32_t> row_offsets;     // Start index in `tokens` for each participating slot
  std::vector<uint32_t> row_counts;      // Number of rows for each participating slot
  std::vector<uint32_t> active_slot_ids; // Participating slot IDs in order
  std::vector<uint8_t> draft_sources;    // 0=plain, 1=dspark, 2=pld per slot
  std::vector<std::vector<int32_t>> drafted_tokens; // Draft tokens verified per slot

  bool empty() const noexcept { return tokens.empty(); }
};

class ContinuousBatchScheduler {
 public:
  ContinuousBatchScheduler(
      uint32_t max_slots,
      bool enable_dspark,
      bool enable_pld,
      bool enable_adaptive_dspark,
      uint32_t dspark_block_size = kDsparkBlockSize);

  int32_t submit(const dsv41_slot_request_t& req);
  int32_t submit_to_slot(const dsv41_slot_request_t& req, uint32_t slot_id, uint32_t prefix_skip);
  bool is_slot_active(uint32_t slot_id) const noexcept { return slot_id < slots_.size() && slots_[slot_id].active; }
  int32_t cancel(uint64_t request_id);
  uint32_t active_count() const noexcept;

  // Plan next unified batch across all active slots (interleaving chunked prefill + B=1..8 decode)
  // `dspark_draft_fn(slot_id, anchor_token, max_draft)` supplies neural draft tokens when PLD doesn't match.
  using DraftCallback = std::vector<int32_t> (*)(void* ctx, uint32_t slot_id, int32_t anchor, uint32_t max_draft);

  ScheduledBatch plan_next_batch(
      uint32_t prefill_chunk_size,
      DraftCallback draft_cb,
      void* draft_ctx);

  // Commit verification results from the unified forward pass, perform exact lossless
  // rollback on rejected draft tokens, and emit accepted + bonus tokens!
  struct CommitOutcome {
    std::vector<dsv41_emitted_token_t> emitted;
    std::vector<std::pair<uint32_t, uint32_t>> kv_rollbacks;  // (slot_id, rollback_to_seq_len)
    uint64_t drafted_count = 0;
    uint64_t accepted_count = 0;
    uint64_t pld_accepted = 0;
    uint64_t dspark_accepted = 0;
  };

  CommitOutcome commit_batch(
      const ScheduledBatch& batch,
      const std::vector<int32_t>& verified_next_tokens,
      const std::vector<float>& verified_logprobs,
      double round_ms);

  std::mt19937& sampler_rng(uint32_t idx) { return slots_.at(idx).rng; }
  const BatchSlot& slot(uint32_t idx) const { return slots_.at(idx); }
  BatchSlot& slot_mut(uint32_t idx) { return slots_.at(idx); }

 private:
  uint32_t max_slots_ = kMaxBatchSlots;
  bool enable_dspark_ = true;
  bool enable_pld_ = true;
  bool enable_adaptive_dspark_ = true;
  uint32_t dspark_block_size_ = kDsparkBlockSize;
  std::vector<BatchSlot> slots_;
};

}  // namespace sched
}  // namespace dsv41
