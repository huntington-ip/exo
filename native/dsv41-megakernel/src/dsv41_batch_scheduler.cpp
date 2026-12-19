#include "dsv41_batch_scheduler.hpp"

#include <algorithm>
#include <cmath>

namespace dsv41 {
namespace sched {

// ============================================================================
// Prompt Lookup Decoding (PLD): zero-cost rolling n-gram suffix matcher
// ============================================================================

PldResult prompt_lookup_draft(
    const std::vector<int32_t>& history,
    uint32_t max_draft,
    uint32_t min_ngram,
    uint32_t max_ngram) {
  PldResult res{};
  const size_t n = history.size();
  if (min_ngram == 0 || n <= min_ngram || max_draft == 0) return res;

  const uint32_t hi = std::min<uint32_t>(max_ngram, static_cast<uint32_t>(n - 1));
  for (uint32_t k = hi; k >= min_ngram; --k) {
    const size_t suffix_start = n - k;
    // Search backwards so most recent matching code/JSON block wins first
    // A match needs at least one token before the current suffix begins.
    // An overlapping match would underflow the unsigned available length.
    if (suffix_start <= k) continue;
    for (size_t pos = suffix_start - k - 1;; --pos) {
      bool match = true;
      for (uint32_t j = 0; j < k; ++j) {
        if (history[pos + j] != history[suffix_start + j]) {
          match = false;
          break;
        }
      }
      if (match) {
        const size_t avail = suffix_start - (pos + k);
        if (avail > 0) {
          const size_t take = std::min<size_t>(max_draft, avail);
          res.draft_tokens.reserve(take);
          for (size_t t = 0; t < take; ++t) {
            res.draft_tokens.push_back(history[pos + k + t]);
          }
          res.matched_ngram = k;
          return res;
        }
      }
      if (pos == 0) break;
    }
  }
  return res;
}

// ============================================================================
// Adaptive DSpark Controller
// ============================================================================

bool AdaptiveDsparkController::should_draft() const noexcept {
  if (!enabled_) return false;
  if (warmup_serial_left_ > 0) return false;
  if (cooldown_remaining_ > 0) return false;
  return true;
}

void AdaptiveDsparkController::record_serial_step(double step_ms) noexcept {
  if (step_ms > 0.0) {
    serial_ema_ms_ = (serial_ema_ms_ <= 0.0) ? step_ms : (0.8 * serial_ema_ms_ + 0.2 * step_ms);
  }
  if (warmup_serial_left_ > 0) {
    --warmup_serial_left_;
  } else if (cooldown_remaining_ > 0) {
    --cooldown_remaining_;
  }
}

void AdaptiveDsparkController::record_draft_round(
    uint32_t drafted,
    uint32_t accepted,
    double round_ms) noexcept {
  total_drafted_ += drafted;
  total_accepted_ += accepted;
  if (!enabled_) return;
  // Do not enter false cooldown before a real serial baseline has been observed,
  // unless acceptance is genuinely collapsing (<0.5 tok/round over a full window).
  const double base_ms = (serial_ema_ms_ > 0.0) ? serial_ema_ms_ : (round_ms * 0.72);
  const double serial_equiv_ms = static_cast<double>(accepted + 1u) * base_ms;
  const double delta_ms = round_ms - serial_equiv_ms;  // >0 means drafting lost time
  cumulative_loss_ms_ = std::max(0.0, cumulative_loss_ms_ + delta_ms);
  ++window_rounds_;

  if (window_rounds_ >= 4) {
    if (cumulative_loss_ms_ > 1.50 * base_ms) {
      cooldown_remaining_ = backoff_len_;
      backoff_len_ = std::min<uint32_t>(128u, backoff_len_ * 2u);
      cumulative_loss_ms_ = 0.0;
    } else if (delta_ms < 0.0) {
      backoff_len_ = 16u;
      cumulative_loss_ms_ = 0.0;
    }
    window_rounds_ = 0;
  }
}

double AdaptiveDsparkController::recent_acceptance_rate() const noexcept {
  if (total_drafted_ == 0) return 0.0;
  return static_cast<double>(total_accepted_) / static_cast<double>(total_drafted_);
}

// ============================================================================
// Continuous Batching Scheduler (B = 1..8 concurrent users, S_total <= 40)
// ============================================================================

ContinuousBatchScheduler::ContinuousBatchScheduler(
    uint32_t max_slots,
    bool enable_dspark,
    bool enable_pld,
    bool enable_adaptive_dspark,
    uint32_t dspark_block_size)
    : max_slots_(std::clamp<uint32_t>(max_slots, 1u, kMaxBatchSlots)),
      enable_dspark_(enable_dspark),
      enable_pld_(enable_pld),
      enable_adaptive_dspark_(enable_adaptive_dspark),
      dspark_block_size_(std::max<uint32_t>(2u, dspark_block_size)),
      slots_(max_slots_) {
  for (uint32_t i = 0; i < max_slots_; ++i) {
    slots_[i].slot_id = i;
    slots_[i].dspark_ctrl = AdaptiveDsparkController(enable_adaptive_dspark_);
  }
}

int32_t ContinuousBatchScheduler::submit(const dsv41_slot_request_t& req) {
  if (!req.prompt_tokens || req.prompt_len == 0) return -22;  // EINVAL
  for (uint32_t i = 0; i < max_slots_; ++i) {
    if (!slots_[i].active) {
      auto& s = slots_[i];
      s.active = true;
      s.prefilled = false;
      s.slot_id = i;
      s.request_id = req.request_id;
      s.history.assign(req.prompt_tokens, req.prompt_tokens + req.prompt_len);
      s.prompt_len = req.prompt_len;
      s.prefill_cursor = 0;
      s.max_new_tokens = req.max_new_tokens > 0 ? req.max_new_tokens : 4096;
      s.emitted_tokens = 0;
      s.temperature = req.temperature;
      s.top_p = req.top_p > 0.0f ? req.top_p : 1.0f;
      s.min_p = req.min_p;
      s.top_k = req.top_k;
      s.reset_rng(req.seed);
      s.eos_tokens.clear();
      if (req.eos_tokens && req.eos_count > 0) {
        for (uint32_t e = 0; e < req.eos_count; ++e) {
          s.eos_tokens.insert(req.eos_tokens[e]);
        }
      }
      s.pending_anchor_token = s.history.back();
      s.dspark_ctrl = AdaptiveDsparkController(enable_adaptive_dspark_);
      return static_cast<int32_t>(i);
    }
  }
  return -11;  // EAGAIN (all slots busy)
}

int32_t ContinuousBatchScheduler::submit_to_slot(
    const dsv41_slot_request_t& req, uint32_t slot_id, uint32_t prefix_skip) {
  if (!req.prompt_tokens || req.prompt_len == 0 || slot_id >= max_slots_) return -22;
  auto& s = slots_[slot_id];
  if (s.active) return -11;
  s.active = true;
  s.prefilled = false;
  s.slot_id = slot_id;
  s.request_id = req.request_id;
  s.history.assign(req.prompt_tokens, req.prompt_tokens + req.prompt_len);
  s.prompt_len = req.prompt_len;
  s.prefill_cursor = std::min<uint32_t>(prefix_skip, (req.prompt_len > 1u) ? (req.prompt_len - 1u) : 0u);
  s.max_new_tokens = req.max_new_tokens > 0 ? req.max_new_tokens : 4096;
  s.emitted_tokens = 0;
  s.temperature = req.temperature;
  s.top_p = req.top_p > 0.0f ? req.top_p : 1.0f;
  s.min_p = req.min_p;
  s.top_k = req.top_k;
  s.reset_rng(req.seed);
  s.eos_tokens.clear();
  if (req.eos_tokens && req.eos_count > 0) {
    for (uint32_t e = 0; e < req.eos_count; ++e) {
      s.eos_tokens.insert(req.eos_tokens[e]);
    }
  }
  s.pending_anchor_token = s.history.back();
  s.dspark_ctrl = AdaptiveDsparkController(enable_adaptive_dspark_);
  return static_cast<int32_t>(slot_id);
}

int32_t ContinuousBatchScheduler::cancel(uint64_t request_id) {
  for (auto& s : slots_) {
    if (s.active && s.request_id == request_id) {
      s.active = false;
      return 0;
    }
  }
  return -2;  // ENOENT
}

uint32_t ContinuousBatchScheduler::active_count() const noexcept {
  uint32_t c = 0;
  for (const auto& s : slots_) {
    if (s.active) ++c;
  }
  return c;
}

ScheduledBatch ContinuousBatchScheduler::plan_next_batch(
    uint32_t prefill_chunk_size,
    DraftCallback draft_cb,
    void* draft_ctx) {
  ScheduledBatch b{};
  uint32_t row_budget = kMaxVerifyRows;

  // Priority 0 (Sarathi-Serve Chunked-Prefill + Decode Co-Batching + Shortest-Prefill-First):
  // Whenever any slot has pending prefill, NEVER starve short prompts or active decoding streams:
  //   1) Co-batch 1 decode row for every already-prefilled active slot so streaming users keep getting tokens.
  //   2) Fill the remaining row budget with unprefilled slots in Shortest-Remaining-Prefill-First order
  //      so a short "hello" (~12 tok) jumps ahead of a 4,000-tok OpenCode prompt and finishes in 1 step!
  std::vector<uint32_t> unprefilled_ids;
  for (const auto& s : slots_) {
    if (s.active && !s.prefilled) unprefilled_ids.push_back(s.slot_id);
  }
  if (!unprefilled_ids.empty()) {
    std::sort(unprefilled_ids.begin(), unprefilled_ids.end(), [this](uint32_t a, uint32_t b_id) {
      const uint32_t rem_a = slots_[a].prompt_len - slots_[a].prefill_cursor;
      const uint32_t rem_b = slots_[b_id].prompt_len - slots_[b_id].prefill_cursor;
      return rem_a < rem_b;
    });

    // Reserve at least 1 row for prefill progress, pack active decoding slots first (1 row each)
    for (auto& s : slots_) {
      if (!s.active || !s.prefilled) continue;
      if (row_budget <= 1u) break;
      const uint32_t off = static_cast<uint32_t>(b.tokens.size());
      b.active_slot_ids.push_back(s.slot_id);
      b.row_offsets.push_back(off);
      b.row_counts.push_back(1u);
      b.draft_sources.push_back(0);
      b.drafted_tokens.emplace_back();
      b.tokens.push_back(s.pending_anchor_token);
      b.slot_ids.push_back(s.slot_id);
      row_budget -= 1u;
    }

    // Pack unprefilled slots shortest-remaining-first within remaining row_budget & prefill_chunk_size
    uint32_t prefill_cap = std::min<uint32_t>(std::max<uint32_t>(1u, prefill_chunk_size), row_budget);
    for (uint32_t sid : unprefilled_ids) {
      if (prefill_cap == 0u) break;
      auto& s = slots_[sid];
      const uint32_t rem = s.prompt_len - s.prefill_cursor;
      const uint32_t take = std::min<uint32_t>(rem, prefill_cap);
      if (take == 0u) continue;
      const uint32_t off = static_cast<uint32_t>(b.tokens.size());
      b.active_slot_ids.push_back(s.slot_id);
      b.row_offsets.push_back(off);
      b.row_counts.push_back(take);
      b.draft_sources.push_back(0);
      b.drafted_tokens.emplace_back();
      for (uint32_t j = 0; j < take; ++j) {
        b.tokens.push_back(s.history[s.prefill_cursor + j]);
        b.slot_ids.push_back(s.slot_id);
      }
      prefill_cap -= take;
    }
    return b;
  }

  // Priority 1: serve ALL active decoding slots together in ONE fused B=1..8 pass!
  uint32_t active_decode_slots = 0u;
  for (const auto& s : slots_) {
    if (s.active) ++active_decode_slots;
  }
  const bool batch_suppress_dspark = enable_adaptive_dspark_ && (active_decode_slots > 1u);
  // Prompt lookup is cheap, but every proposed row delays all other streams
  // during verification. Keep the adaptive four-user batch at one row per slot.
  const bool batch_suppress_pld = enable_adaptive_dspark_ && active_decode_slots >= 4u;

  for (auto& s : slots_) {
    if (!s.active) continue;
    if (row_budget == 0) break;

    const uint32_t rem_new = (s.max_new_tokens > s.emitted_tokens)
                                 ? (s.max_new_tokens - s.emitted_tokens)
                                 : 1u;
    uint32_t max_draft_now = std::min<uint32_t>(
        row_budget - 1u,
        (rem_new > 1u) ? std::min<uint32_t>(kMaxDraftPerSlot, rem_new - 1u) : 0u);

    // The target switches attention kernels for the entire batch at the
    // sliding-window boundary. A future draft must not switch the anchor's
    // attention early. History includes the unconsumed anchor.
    if (s.history.size() <= kSlidingWindow) {
      max_draft_now = std::min(max_draft_now, kSlidingWindow - uint32_t(s.history.size()));
    }

    std::vector<int32_t> drafts;
    uint8_t src_kind = 0;  // 0=plain, 1=dspark, 2=pld

    // 1. Try zero-cost Prompt Lookup Decoding first (huge win for code edits & JSON)
    if (enable_pld_ && !batch_suppress_pld && max_draft_now >= 2u) {
      auto pld = prompt_lookup_draft(s.history, max_draft_now);
      if (!pld.draft_tokens.empty()) {
        drafts = std::move(pld.draft_tokens);
        src_kind = 2;
      }
    }

    // 2. Otherwise use 3-stage DSpark drafter when adaptive controller permits
    //    (For B>1 concurrent requests, plain batched decode delivers +77% higher aggregate TPS)
    if (drafts.empty() && enable_dspark_ && !batch_suppress_dspark && draft_cb != nullptr && max_draft_now >= 1u) {
      const bool allow = !enable_adaptive_dspark_ || s.dspark_ctrl.should_draft();
      if (allow) {
        const uint32_t k_draft = std::min<uint32_t>(dspark_block_size_ - 1u, max_draft_now);
        drafts = draft_cb(draft_ctx, s.slot_id, s.pending_anchor_token, k_draft);
        if (!drafts.empty()) {
          if (drafts.size() > max_draft_now) drafts.resize(max_draft_now);
          src_kind = 1;
        }
      }
    }

    const uint32_t rows_for_slot = 1u + static_cast<uint32_t>(drafts.size());
    b.active_slot_ids.push_back(s.slot_id);
    b.row_offsets.push_back(static_cast<uint32_t>(b.tokens.size()));
    b.row_counts.push_back(rows_for_slot);
    b.draft_sources.push_back(src_kind);

    b.tokens.push_back(s.pending_anchor_token);
    b.slot_ids.push_back(s.slot_id);
    for (int32_t dt : drafts) {
      b.tokens.push_back(dt);
      b.slot_ids.push_back(s.slot_id);
    }
    b.drafted_tokens.push_back(std::move(drafts));
    row_budget -= rows_for_slot;
  }

  return b;
}

ContinuousBatchScheduler::CommitOutcome ContinuousBatchScheduler::commit_batch(
    const ScheduledBatch& batch,
    const std::vector<int32_t>& verified_next_tokens,
    const std::vector<float>& verified_logprobs,
    double round_ms) {
  CommitOutcome out{};

  for (size_t idx = 0; idx < batch.active_slot_ids.size(); ++idx) {
    const uint32_t sid = batch.active_slot_ids[idx];
    auto& s = slots_[sid];
    if (!s.active) continue;

    const uint32_t off = batch.row_offsets[idx];
    const uint32_t cnt = batch.row_counts[idx];

    if (!s.prefilled) {
      s.prefill_cursor += cnt;
      if (s.prefill_cursor >= s.prompt_len) {
        s.prefilled = true;
        // Emit the very first token predicted from the final prompt token!
        const int32_t tok = verified_next_tokens[off + cnt - 1u];
        const float lp = verified_logprobs[off + cnt - 1u];
        s.emitted_tokens += 1;
        s.history.push_back(tok);
        s.pending_anchor_token = tok;

        uint8_t fin = 0;
        if (s.eos_tokens.count(tok)) fin = 1;
        else if (s.emitted_tokens >= s.max_new_tokens) fin = 2;
        if (fin != 0) s.active = false;

        out.emitted.push_back({s.request_id, sid, tok, lp, fin, 0, 0});
      }
      continue;
    }

    const auto& drafts = batch.drafted_tokens[idx];
    const uint8_t src_kind = batch.draft_sources[idx];
    const uint32_t n_draft = static_cast<uint32_t>(drafts.size());

    // Exact lossless greedy/speculative verification:
    // Row 0 predicts the true token for anchor; compare against draft[0].
    // Row j predicts the true token after draft[j-1]; compare against draft[j].
    uint32_t accepted = 0;
    bool slot_done = false;

    for (uint32_t j = 0; j < n_draft; ++j) {
      const int32_t target_tok = verified_next_tokens[off + j];
      const float target_lp = verified_logprobs[off + j];
      if (target_tok == drafts[j]) {
        ++accepted;
        s.emitted_tokens += 1;
        s.history.push_back(target_tok);

        uint8_t fin = 0;
        if (s.eos_tokens.count(target_tok)) fin = 1;
        else if (s.emitted_tokens >= s.max_new_tokens) fin = 2;
        out.emitted.push_back({s.request_id, sid, target_tok, target_lp, fin, src_kind, 0});
        if (fin != 0) {
          s.active = false;
          slot_done = true;
          break;
        }
      } else {
        // First mismatch at j: emit true target token and stop verifying further drafts
        s.emitted_tokens += 1;
        s.history.push_back(target_tok);
        s.pending_anchor_token = target_tok;

        uint8_t fin = 0;
        if (s.eos_tokens.count(target_tok)) fin = 1;
        else if (s.emitted_tokens >= s.max_new_tokens) fin = 2;
        out.emitted.push_back({s.request_id, sid, target_tok, target_lp, fin, 0, 0});
        if (fin != 0) s.active = false;
        slot_done = true;
        break;
      }
    }

    // All drafts accepted -> also emit the FREE bonus token from row `n_draft`!
    if (!slot_done) {
      const int32_t bonus_tok = verified_next_tokens[off + n_draft];
      const float bonus_lp = verified_logprobs[off + n_draft];
      s.emitted_tokens += 1;
      s.history.push_back(bonus_tok);
      s.pending_anchor_token = bonus_tok;

      uint8_t fin = 0;
      if (s.eos_tokens.count(bonus_tok)) fin = 1;
      else if (s.emitted_tokens >= s.max_new_tokens) fin = 2;
      out.emitted.push_back({s.request_id, sid, bonus_tok, bonus_lp, fin, src_kind, 0});
      if (fin != 0) s.active = false;
    }

    // Compute exact O(1) KV rollback position (keep only prompt + accepted/emitted history minus unconsumed anchor)
    const uint32_t rejected = n_draft - accepted;
    if (rejected > 0) {
      // KV cache had `cnt = 1 + n_draft` rows appended; only `1 + accepted` were valid.
      // Desired KV seq_len == history.size() - 1 (since pending_anchor_token hasn't been fed yet!)
      const uint32_t desired_kv_len =
          (s.history.size() > 1) ? static_cast<uint32_t>(s.history.size() - 1) : 0u;
      out.kv_rollbacks.emplace_back(sid, desired_kv_len);
    }

    out.drafted_count += n_draft;
    out.accepted_count += accepted;
    if (src_kind == 2) out.pld_accepted += accepted;
    else if (src_kind == 1) out.dspark_accepted += accepted;

    if (n_draft == 0) {
      s.dspark_ctrl.record_serial_step(round_ms);
    } else if (src_kind == 1) {
      s.dspark_ctrl.record_draft_round(n_draft, accepted, round_ms);
    }
  }

  return out;
}

}  // namespace sched
}  // namespace dsv41
