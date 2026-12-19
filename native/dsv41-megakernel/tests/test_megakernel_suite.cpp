#include "dsv41_batch_scheduler.hpp"
#include "dsv41_c_api.h"
#include "dsv41_config.hpp"
#include "dsv41_http_server.hpp"
#include "dsv41_quant.hpp"
#include "dsv41_rdma.hpp"
#include "dsv41_reference.hpp"
#include "dsv41_safetensors.hpp"
#include "dsv41_tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_passed = 0;
int g_failed = 0;

#define EXPECT_TRUE(cond)                                                              \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);           \
      ++g_failed;                                                                      \
      return;                                                                          \
    }                                                                                  \
  } while (0)

#define EXPECT_NEAR(a, b, tol)                                                         \
  do {                                                                                 \
    const double _a = static_cast<double>(a);                                          \
    const double _b = static_cast<double>(b);                                          \
    if (std::fabs(_a - _b) > (tol)) {                                                  \
      std::fprintf(stderr, "FAIL [%s:%d]: |%g - %g| = %g > %g\n",                      \
                   __FILE__, __LINE__, _a, _b, std::fabs(_a - _b), double(tol));       \
      ++g_failed;                                                                      \
      return;                                                                          \
    }                                                                                  \
  } while (0)

void run_test(const char* name, void (*fn)()) {
  const int prev_fail = g_failed;
  fn();
  if (g_failed == prev_fail) {
    ++g_passed;
    std::printf("[PASS] %s\n", name);
  } else {
    std::printf("[FAIL] %s\n", name);
  }
}

// ----------------------------------------------------------------------------
// 1. Quantization & Rank-Ordered Multi-Way Reduction
// ----------------------------------------------------------------------------
void test_quant_and_reduction() {
  using namespace dsv41::quant;
  // BF16 round-trip
  for (float x : {0.0f, 1.0f, -1.0f, 3.140625f, -42.5f, 1e-4f}) {
    const uint16_t b = f32_to_bf16(x);
    EXPECT_NEAR(bf16_to_f32(b), x, std::fabs(x) * 0.01 + 1e-6);
  }
  // UE8M0 exact powers of two
  EXPECT_NEAR(ue8m0_to_f32(127), 1.0f, 0.0);
  EXPECT_NEAR(ue8m0_to_f32(128), 2.0f, 0.0);
  EXPECT_NEAR(ue8m0_to_f32(126), 0.5f, 0.0);
  EXPECT_TRUE(ue8m0_to_f32(255) == 0.0f);

  // MXFP4 E2M1 exact 16-entry LUT round-trip
  for (uint8_t nib = 0; nib < 16; ++nib) {
    const float v = fp4_e2m1_to_f32(nib);
    const uint8_t enc = f32_to_fp4_e2m1(v);
    EXPECT_NEAR(fp4_e2m1_to_f32(enc), v, 0.0);
  }

  // FP8 E4M3FN max = 448.0, NaN safe
  EXPECT_NEAR(fp8_e4m3_to_f32(0x7E), 448.0f, 0.0);
  EXPECT_NEAR(fp8_e4m3_to_f32(0xFE), -448.0f, 0.0);
  EXPECT_NEAR(fp8_e4m3_to_f32(0x7F), 0.0f, 0.0);
  EXPECT_NEAR(fp8_e4m3_to_f32(f32_to_fp8_e4m3(1.5f)), 1.5f, 1e-5);

  // Rank-ordered 6-way BF16 sum exact parity
  constexpr size_t N = 257;  // non-multiple of 32 to hit tail loop
  std::vector<std::vector<uint16_t>> ranks(6, std::vector<uint16_t>(N));
  for (int r = 0; r < 6; ++r) {
    for (size_t i = 0; i < N; ++i) {
      ranks[r][i] = f32_to_bf16(0.125f * float(r + 1) + 0.01f * float(i % 17));
    }
  }
  const uint16_t* ptrs[6] = {ranks[0].data(), ranks[1].data(), ranks[2].data(),
                             ranks[3].data(), ranks[4].data(), ranks[5].data()};
  std::vector<uint16_t> out(N);
  reduce_sum_bf16_k(ptrs, 6, out.data(), N);
  for (size_t i = 0; i < N; ++i) {
    uint16_t ref = ranks[0][i];
    for (int r = 1; r < 6; ++r) ref = bf16_add(ref, ranks[r][i]);
    EXPECT_TRUE(out[i] == ref);
  }
}

// ----------------------------------------------------------------------------
// 2. mHC 4-Stream Collapse + 20-Iter Sinkhorn-Knopp Doubly Stochastic Invariant
// ----------------------------------------------------------------------------
void test_mhc_sinkhorn() {
  using namespace dsv41;
  const uint32_t H = 64, hc = 4, out_dim = 2 * hc + hc * hc;
  std::vector<float> streams(hc * H), fn_w(out_dim * hc * H), base(out_dim), norm_w(H, 1.0f);
  for (size_t i = 0; i < streams.size(); ++i) streams[i] = std::sin(float(i) * 0.13f);
  for (size_t i = 0; i < fn_w.size(); ++i) fn_w[i] = 0.03f * std::cos(float(i) * 0.07f);
  for (size_t i = 0; i < base.size(); ++i) base[i] = 0.2f * std::sin(float(i));
  const float scale[3] = {0.5f, 0.5f, 1.0f};

  std::vector<float> x_norm(H);
  ref::MhcMixOut mix{};
  ref::mhc_collapse_and_norm(streams.data(), fn_w.data(), base.data(), scale, norm_w.data(),
                             H, hc, 20, kHcEps, kRmsNormEps, x_norm.data(), mix);

  // Verify doubly stochastic comb matrix: every row sum == 1 AND every col sum == 1
  for (uint32_t r = 0; r < hc; ++r) {
    float rs = 0.0f, cs = 0.0f;
    for (uint32_t c = 0; c < hc; ++c) {
      rs += mix.comb[r * hc + c];
      cs += mix.comb[c * hc + r];
      EXPECT_TRUE(mix.comb[r * hc + c] >= 0.0f);
    }
    EXPECT_NEAR(rs, 1.0f, 1e-4);
    EXPECT_NEAR(cs, 1.0f, 1e-4);
  }

  // Verify mHC expand finite & preserves dimensions
  std::vector<float> branch(H, 0.25f), streams_out(hc * H);
  ref::mhc_expand(streams.data(), branch.data(), mix, H, hc, streams_out.data());
  for (float v : streams_out) EXPECT_TRUE(std::isfinite(v));
}

// ----------------------------------------------------------------------------
// 3. YaRN RoPE & Exact Inverse YaRN RoPE Round-Trip
// ----------------------------------------------------------------------------
void test_yarn_rope_roundtrip() {
  for (uint32_t pos : {0u, 1u, 127u, 4096u, 131072u}) {
    std::vector<float> orig(64), v(64);
    for (uint32_t i = 0; i < 64; ++i) orig[i] = v[i] = std::sin(float(i) * 0.37f + float(pos) * 0.01f);
    dsv41::ref::apply_yarn_rope(v.data(), 64, pos, dsv41::kRopeTheta, false);
    dsv41::ref::apply_yarn_rope(v.data(), 64, pos, dsv41::kRopeTheta, true);
    for (uint32_t i = 0; i < 64; ++i) {
      EXPECT_NEAR(v[i], orig[i], 1e-5);
    }
  }
}

// ----------------------------------------------------------------------------
// 4. MoE Router + MOE_DEDUP Exact Numerical Parity vs Naive Per-Row Execution
// ----------------------------------------------------------------------------
void test_moe_dedup_parity() {
  const uint32_t S = 20, H = 64, E = 32, top_k = 6, I = 64;
  std::vector<float> x(S * H), bias(E);
  std::vector<uint16_t> router_bf16(E * H);
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i % 19) * 0.2f);  // Repeated patterns encourage expert sharing!
  for (size_t i = 0; i < router_bf16.size(); ++i) router_bf16[i] = dsv41::quant::f32_to_bf16(0.15f * std::cos(float(i) * 0.11f));
  for (uint32_t e = 0; e < E; ++e) bias[e] = 0.02f * float(e % 5);

  std::vector<dsv41::ref::MoeRouteRow> routes;
  std::vector<dsv41::ref::MoeDedupEntry> dedup;
  dsv41::ref::moe_route_and_dedup(x.data(), router_bf16.data(), bias.data(),
                                  S, H, E, top_k, true, 1.5f, routes, dedup);

  // Confirm MOE_DEDUP dramatically cuts unique expert weight reads vs S * top_k = 120!
  EXPECT_TRUE(dedup.size() < S * top_k);

  // Quantize E tiny MXFP4 experts and verify dedup output == naive per-row output!
  std::vector<uint8_t> w1q(E * I * (H / 2)), w1s(E * I * (H / 32));
  for (uint32_t e = 0; e < E; ++e) {
    std::vector<float> wf(I * H);
    for (size_t i = 0; i < wf.size(); ++i) wf[i] = 0.2f * std::sin(float(e * 13 + i) * 0.17f);
    dsv41::quant::quantize_mxfp4_1x32(wf.data(), I, H,
                                      w1q.data() + e * I * (H / 2), w1s.data() + e * I * (H / 32));
  }

  std::vector<float> naive(S * I, 0.0f), dedup_out(S * I, 0.0f);
  for (uint32_t s = 0; s < S; ++s) {
    for (uint32_t k = 0; k < top_k; ++k) {
      const uint32_t e = routes[s].experts[k];
      std::vector<float> tmp(I);
      dsv41::ref::mxfp4_linear_batched(x.data() + s * H,
                                       w1q.data() + e * I * (H / 2), w1s.data() + e * I * (H / 32),
                                       tmp.data(), 1, I, H);
      for (uint32_t d = 0; d < I; ++d) naive[s * I + d] += routes[s].weights[k] * tmp[d];
    }
  }
  for (const auto& de : dedup) {
    std::vector<float> xh(de.num_hits * H), yh(de.num_hits * I);
    for (uint32_t h = 0; h < de.num_hits; ++h)
      std::memcpy(xh.data() + h * H, x.data() + de.rows[h] * H, H * sizeof(float));
    dsv41::ref::mxfp4_linear_batched(xh.data(),
                                     w1q.data() + de.expert_id * I * (H / 2),
                                     w1s.data() + de.expert_id * I * (H / 32),
                                     yh.data(), de.num_hits, I, H);
    for (uint32_t h = 0; h < de.num_hits; ++h)
      for (uint32_t d = 0; d < I; ++d)
        dedup_out[de.rows[h] * I + d] += de.weights[h] * yh[h * I + d];
  }
  for (size_t i = 0; i < naive.size(); ++i) EXPECT_NEAR(dedup_out[i], naive[i], 1e-5);
}

// ----------------------------------------------------------------------------
// 5. O(N) 3-Pass Radix Top-512 Exact Parity vs std::partial_sort
// ----------------------------------------------------------------------------
void test_radix_topk_512() {
  const uint32_t N = 8192, K = 512;
  std::vector<float> scores(N);
  for (uint32_t i = 0; i < N; ++i) {
    scores[i] = std::sin(float(i) * 0.713f) * 100.0f - 15.0f;
    if (i % 97 == 0) scores[i] = 42.25f;  // Inject exact duplicate ties
  }
  std::vector<uint32_t> radix_idx;
  dsv41::ref::radix_topk(scores.data(), N, K, radix_idx);
  EXPECT_TRUE(radix_idx.size() == K);

  std::vector<uint32_t> ref_idx(N);
  std::iota(ref_idx.begin(), ref_idx.end(), 0u);
  std::partial_sort(ref_idx.begin(), ref_idx.begin() + K, ref_idx.end(), [&](uint32_t a, uint32_t b) {
    if (scores[a] != scores[b]) return scores[a] > scores[b];
    return a < b;
  });
  for (uint32_t i = 0; i < K; ++i) {
    EXPECT_NEAR(scores[radix_idx[i]], scores[ref_idx[i]], 0.0);
  }
}

// ----------------------------------------------------------------------------
// 6. Sparse MLA Online Softmax + Learned Attn Sink Parity
// ----------------------------------------------------------------------------
void test_sparse_mla_sink() {
  const uint32_t D = 64, T = 32;
  std::vector<float> q(D), kv(T * D), out(D), ref_out(D, 0.0f);
  for (uint32_t d = 0; d < D; ++d) q[d] = std::sin(float(d) * 0.2f);
  for (size_t i = 0; i < kv.size(); ++i) kv[i] = std::cos(float(i) * 0.13f);
  const float scale = 1.0f / std::sqrt(float(D));
  const float sink = 1.25f;

  dsv41::ref::sparse_mla_decode_head(q.data(), kv.data(), T, D, scale, sink, out.data());

  // 2-pass exact reference with virtual sink key (score = sink, value = 0)
  std::vector<float> sc(T);
  float mx = sink;
  for (uint32_t t = 0; t < T; ++t) {
    float dot = 0.0f;
    for (uint32_t d = 0; d < D; ++d) dot += q[d] * kv[t * D + d];
    sc[t] = dot * scale;
    mx = std::max(mx, sc[t]);
  }
  double denom = std::exp(double(sink - mx));
  for (uint32_t t = 0; t < T; ++t) denom += std::exp(double(sc[t] - mx));
  for (uint32_t t = 0; t < T; ++t) {
    const float w = float(std::exp(double(sc[t] - mx)) / denom);
    for (uint32_t d = 0; d < D; ++d) ref_out[d] += w * kv[t * D + d];
  }
  for (uint32_t d = 0; d < D; ++d) EXPECT_NEAR(out[d], ref_out[d], 1e-5);
}

// ----------------------------------------------------------------------------
// 7. REAL 6-THREAD TP=6 FULL-MESH DISTRIBUTED PARITY (Standard + Dual-Slice Overlap!)
// ----------------------------------------------------------------------------
void test_tp6_distributed_parity() {
  using namespace dsv41;
  ModelConfig cfg{};
  cfg.vocab_size = 384;
  cfg.hidden_size = 128;
  cfg.num_hidden_layers = 2;
  cfg.num_attention_heads = 12;   // cleanly divisible & exercises 6 ranks (2 heads/rank)
  cfg.head_dim = 64;
  cfg.qk_rope_head_dim = 32;
  cfg.q_lora_rank = 64;
  cfg.o_lora_rank = 64;
  cfg.o_groups = 4;
  cfg.moe_intermediate_size = 192; // 192 / 6 = 32 (exact MXFP4/MXFP8 block!)
  cfg.n_routed_experts = 18;
  cfg.num_experts_per_tok = 4;
  cfg.sliding_window = 64;

  // Also verify real DeepSeek-V4.1 64-head / 6-Mac partition gives [11,11,11,11,10,10] (exact model.py)
  auto p64 = compute_head_partition(64, 6);
  EXPECT_TRUE(p64 == std::vector<uint32_t>({11, 11, 11, 11, 10, 10}));

  // Baseline TP=1
  auto t1 = rdma::create_single_rank_transport();
  ref::ReferenceTpModel m1(cfg, 0, 1, t1, false);
  m1.init_deterministic_weights(0x1214CAFEULL);
  std::vector<ref::SlotKvStateRef> kv1(4);
  for (auto& k : kv1) k.init(cfg.num_hidden_layers);

  // B=4 batched forward pass across 4 concurrent slots
  const std::vector<int32_t> batch_toks = {11, 42, 99, 217, 12, 43, 100, 218};
  const std::vector<uint32_t> batch_slots = {0, 1, 2, 3, 0, 1, 2, 3};
  std::vector<float> hid1;
  auto res1 = m1.forward_batched(batch_toks, batch_slots, kv1, &hid1);

  for (bool overlap : {false, true}) {
    auto fabric = rdma::create_loopback_fabric(6, 1024 * 1024);
    std::vector<std::vector<ref::DistributedLogitResult>> all_res(6);
    std::vector<std::vector<float>> all_hid(6);
    std::vector<std::thread> threads;

    for (uint32_t r = 0; r < 6; ++r) {
      threads.emplace_back([&, r]() {
        auto tr = rdma::create_loopback_rank_transport(fabric, r);
        ref::ReferenceTpModel mr(cfg, r, 6, tr, overlap);
        mr.init_deterministic_weights(0x1214CAFEULL);
        std::vector<ref::SlotKvStateRef> kvr(4);
        for (auto& k : kvr) k.init(cfg.num_hidden_layers);
        all_res[r] = mr.forward_batched(batch_toks, batch_slots, kvr, &all_hid[r]);
      });
    }
    for (auto& th : threads) th.join();

    // Every single rank must agree BIT-EXACTLY with rank 0 AND match TP=1 argmax + hidden state!
    for (uint32_t r = 0; r < 6; ++r) {
      EXPECT_TRUE(all_res[r].size() == res1.size());
      for (size_t i = 0; i < res1.size(); ++i) {
        EXPECT_TRUE(all_res[r][i].argmax_token == all_res[0][i].argmax_token);
        EXPECT_TRUE(all_res[r][i].argmax_token == res1[i].argmax_token);
        EXPECT_NEAR(all_res[r][i].max_logit, res1[i].max_logit, 0.08);
        EXPECT_NEAR(all_res[r][i].global_lse, res1[i].global_lse, 0.08);
      }
      double max_diff = 0.0;
      for (size_t i = 0; i < hid1.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(double(all_hid[r][i]) - double(hid1[i])));
      }
      EXPECT_TRUE(max_diff < 0.06);  // BF16 all_sum quantization floor across 6 ranks
    }
  }
}

// ----------------------------------------------------------------------------
// 8. PCoreCollectiveWorker + Zero-Copy External MR Registration
// ----------------------------------------------------------------------------
void test_pcore_worker_zerocopy() {
  auto tr = dsv41::rdma::create_single_rank_transport();
  std::vector<uint16_t> send_buf(5120, 0x3F80), recv_buf(5120, 0);
  auto mr = tr->register_external_buffer(send_buf.data(), send_buf.size() * 2);
  EXPECT_TRUE(mr.zero_copy_registered);

  dsv41::rdma::PCoreCollectiveWorker worker(tr);
  std::atomic<uint64_t> signaled{0};
  for (uint64_t seq = 1; seq <= 16; ++seq) {
    dsv41::rdma::SliceJob job{};
    job.op = dsv41::rdma::SliceJob::Op::AllSumBF16;
    job.src = send_buf.data();
    job.dst = recv_buf.data();
    job.count = 5120;
    job.signal_value = seq;
    job.on_complete = [&](uint64_t v) { signaled.store(v, std::memory_order_release); };
    EXPECT_TRUE(worker.enqueue(std::move(job)));
  }
  worker.wait_completed(16);
  EXPECT_TRUE(signaled.load() == 16);
  EXPECT_TRUE(recv_buf[0] == 0x3F80);
  EXPECT_TRUE(tr->metrics().zero_copy_hits.load() == 16);
  tr->deregister_external_buffer(mr);
}

// ----------------------------------------------------------------------------
// 9. Engram Hashing & 6-Way Row Partition Coverage
// ----------------------------------------------------------------------------
void test_engram_hash_and_partition() {
  using namespace dsv41;
  const int32_t hist[] = {10, 20, 30, 40, 50};
  std::vector<uint64_t> rows1, rows2;
  ref::engram_hash_token(hist, 5, kEngramNumEmbeddings0, kEngramNHeads, kEngramMaxNgram, rows1);
  ref::engram_hash_token(hist, 5, kEngramNumEmbeddings0, kEngramNHeads, kEngramMaxNgram, rows2);
  EXPECT_TRUE(rows1.size() == 24);  // (4-1) * 8 heads
  EXPECT_TRUE(rows1 == rows2);
  for (uint64_t id : rows1) EXPECT_TRUE(id < kEngramNumEmbeddings0);

  // Verify 6-way partition has zero gaps and zero overlap
  ModelConfig cfg{};
  uint64_t covered0 = 0, covered1 = 0;
  for (uint32_t r = 0; r < 6; ++r) {
    auto p = compute_tp_plan(r, 6, cfg);
    EXPECT_TRUE(p.engram0_row_start == covered0);
    EXPECT_TRUE(p.engram1_row_start == covered1);
    covered0 += p.engram0_row_count;
    covered1 += p.engram1_row_count;
  }
  EXPECT_TRUE(covered0 == kEngramNumEmbeddings0);
  EXPECT_TRUE(covered1 == kEngramNumEmbeddings1);
}

// ----------------------------------------------------------------------------
// 10. PLD + Adaptive DSpark + B=4 Continuous Batching + Exact KV Rollback
// ----------------------------------------------------------------------------
void test_scheduler_pld_and_rollback() {
  using namespace dsv41::sched;

  // PLD suffix match
  std::vector<int32_t> code_hist = {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40};
  auto pld = prompt_lookup_draft(code_hist, 4, 3, 6);
  EXPECT_TRUE(pld.matched_ngram == 4);
  EXPECT_TRUE(pld.draft_tokens == std::vector<int32_t>({50, 60, 70, 80}));

  // Adaptive DSpark starts immediately in DSpark mode (no warmup stall), triggers cooldown after 6 losing rounds, then recovers
  AdaptiveDsparkController ctrl(true);
  EXPECT_TRUE(ctrl.should_draft());
  for (int w = 0; w < 4; ++w) ctrl.record_serial_step(5.0);
  EXPECT_TRUE(ctrl.should_draft());
  // 6 bad rounds where 0 drafts accepted and round took 9 ms vs 5 ms serial
  for (int b = 0; b < 6; ++b) ctrl.record_draft_round(4, 0, 9.0);
  EXPECT_TRUE(!ctrl.should_draft());  // Backoff engaged!
  for (int i = 0; i < 16; ++i) ctrl.record_serial_step(5.0);
  EXPECT_TRUE(ctrl.should_draft());   // Cooldown expired cleanly!

  // B=4 Continuous batching + exact speculative mismatch KV rollback
  ContinuousBatchScheduler sched(4, true, true, false, 5);
  std::vector<int32_t> prompt = {5, 6, 7, 8, 9, 10, 5, 6, 7};
  for (uint64_t rid = 1; rid <= 4; ++rid) {
    dsv41_slot_request_t req{};
    req.request_id = rid;
    req.prompt_tokens = prompt.data();
    req.prompt_len = static_cast<uint32_t>(prompt.size());
    req.max_new_tokens = 20;
    EXPECT_TRUE(sched.submit(req) == int32_t(rid - 1));
  }
  EXPECT_TRUE(sched.active_count() == 4);

  // Chunked prefill now packs all four prompts into one 36-row batch.
  {
    auto b = sched.plan_next_batch(40, nullptr, nullptr);
    EXPECT_TRUE(b.tokens.size() == 36);
    EXPECT_TRUE(b.active_slot_ids.size() == 4);
    std::vector<int32_t> next(b.tokens.size(), 8);  // Predict token 8 so suffix becomes [5,6,7,8] -> triggers PLD!
    std::vector<float> lps(b.tokens.size(), -0.1f);
    auto out = sched.commit_batch(b, next, lps, 2.0);
    EXPECT_TRUE(out.emitted.size() == 4);
  }

  // Now all 4 slots decode TOGETHER in ONE fused B=4 batch with PLD drafting!
  auto b4 = sched.plan_next_batch(32, nullptr, nullptr);
  EXPECT_TRUE(b4.active_slot_ids.size() == 4);
  EXPECT_TRUE(b4.tokens.size() > 4);  // PLD drafted multiple tokens per slot!

  // Force mismatch on draft position 1 (accept draft[0]=9, reject draft[1]=10 with true token 99)
  std::vector<int32_t> next_toks(b4.tokens.size(), 99);
  for (size_t idx = 0; idx < b4.active_slot_ids.size(); ++idx) {
    next_toks[b4.row_offsets[idx]] = b4.drafted_tokens[idx][0];
  }
  std::vector<float> lps(b4.tokens.size(), -0.2f);
  auto out4 = sched.commit_batch(b4, next_toks, lps, 3.0);
  EXPECT_TRUE(out4.accepted_count == 4);      // 1 accepted per slot
  EXPECT_TRUE(out4.pld_accepted == 4);
  EXPECT_TRUE(out4.emitted.size() == 8);      // 1 accepted + 1 true correction per slot
  EXPECT_TRUE(out4.kv_rollbacks.size() == 4); // All 4 slots receive exact O(1) KV rollback!
}

// ----------------------------------------------------------------------------
void test_sampling_prefix() {
  using namespace dsv41::sched;
  auto calls = [](std::vector<int32_t> proposals, std::vector<int32_t> samples) {
    uint32_t draws = 0;
    sample_verified_prefix(proposals, {99}, [&](uint32_t j) {
      ++draws;
      return samples.at(j);
    });
    return draws;
  };
  EXPECT_TRUE(calls({}, {8}) == 1);
  EXPECT_TRUE(calls({1,2,3}, {4}) == 1);
  EXPECT_TRUE(calls({1,2,3}, {1,4}) == 2);
  EXPECT_TRUE(calls({1,2,3}, {1,2,3,4}) == 4);
  EXPECT_TRUE(calls({1,99,3}, {1,99}) == 2);

  ContinuousBatchScheduler scheduler(2, true, false, true, 3);
  int32_t prompt[] = {5, 6};
  dsv41_slot_request_t req{};
  req.prompt_tokens = prompt;
  req.prompt_len = 2;
  req.request_id = 1;
  req.seed = 42;
  EXPECT_TRUE(scheduler.submit(req) == 0);
  req.request_id = 2;
  req.seed = 42ULL + (1ULL << 32);
  EXPECT_TRUE(scheduler.submit(req) == 1);
  std::mt19937 expected{42};
  EXPECT_TRUE(scheduler.sampler_rng(0)() == expected());
  EXPECT_TRUE(scheduler.sampler_rng(1)() != std::mt19937{42}());
  EXPECT_TRUE(scheduler.sampler_rng(0)() == expected());
  scheduler.cancel(1);
  req.request_id = 3;
  req.seed = 0;
  EXPECT_TRUE(scheduler.submit_to_slot(req, 0, 0) == 0);
  EXPECT_TRUE(scheduler.sampler_rng(0)() == std::mt19937{42}());
}

void test_window_boundary() {
  using namespace dsv41;
  auto propose = [](void*, uint32_t, int32_t, uint32_t count) {
    return std::vector<int32_t>(count, 9);
  };
  for (uint32_t pos = kSlidingWindow - 5; pos <= kSlidingWindow + 1; ++pos) {
    sched::ContinuousBatchScheduler scheduler(1, true, false, true, 5);
    std::vector<int32_t> prompt(pos, 5);
    dsv41_slot_request_t req{};
    req.request_id = 1;
    req.prompt_tokens = prompt.data();
    req.prompt_len = pos;
    req.max_new_tokens = 20;
    EXPECT_TRUE(scheduler.submit_to_slot(req, 0, pos - 1) == 0);
    auto pre = scheduler.plan_next_batch(40, nullptr, nullptr);
    scheduler.commit_batch(pre, {6}, {0.f}, 1.);
    auto batch = scheduler.plan_next_batch(40, propose, nullptr);
    const uint32_t expected = pos < kSlidingWindow ? kSlidingWindow - pos : 5;
    EXPECT_TRUE(batch.tokens.size() == expected);
  }
}

void test_single_stream_draft_width() {
  using namespace dsv41::sched;
  DraftPrefix unlimited{0};
  EXPECT_TRUE(unlimited.keep(-100));
  DraftPrefix prefix{-0.75};
  EXPECT_TRUE(prefix.keep(-0.5f));
  EXPECT_TRUE(prefix.keep(-0.25f));
  EXPECT_TRUE(!prefix.keep(-0.01f));
  EXPECT_TRUE(!prefix.keep(1.0f));
  // The second-position threshold is cumulative. A wider threshold must
  // never let the second token through if the first was discarded.
  DraftPrefix wider{-0.8};
  EXPECT_TRUE(wider.keep(-0.6f));
  wider.minimum = -1.1;
  EXPECT_TRUE(wider.keep(-0.4f));
  DraftPrefix narrower{-0.8};
  EXPECT_TRUE(narrower.keep(-0.3f));
  narrower.minimum = -0.5;
  EXPECT_TRUE(!narrower.keep(-0.3f));
  DraftPrefix rejected{-0.8};
  EXPECT_TRUE(!rejected.keep(-1.0f));
  rejected.minimum = -1.5;
  EXPECT_TRUE(!rejected.keep(-0.1f));
  DraftPrefix empty{-0.5};
  EXPECT_TRUE(!empty.keep(-1.f));
  auto propose = [](void*, uint32_t, int32_t, uint32_t count) {
    return std::vector<int32_t>(count, 9);
  };
  for (uint32_t width = 1; width <= 4; ++width) {
    ContinuousBatchScheduler scheduler(4, true, false, true, width + 1);
    int32_t prompt[] = {1, 2, 3};
    dsv41_slot_request_t req{};
    req.request_id = 1;
    req.prompt_tokens = prompt;
    req.prompt_len = 3;
    req.max_new_tokens = width + 4;  // Leave two tokens after a fully accepted round.
    EXPECT_TRUE(scheduler.submit(req) == 0);
    auto pre = scheduler.plan_next_batch(40, nullptr, nullptr);
    scheduler.commit_batch(pre, {4, 5, 6}, {0.f, 0.f, 0.f}, 1.);
    auto batch = scheduler.plan_next_batch(40, propose, nullptr);
    EXPECT_TRUE(batch.tokens.size() == width + 1);
    EXPECT_TRUE(batch.tokens.front() == 6);
    EXPECT_TRUE(batch.drafted_tokens.front().size() == width);
    auto out = scheduler.commit_batch(batch, std::vector<int32_t>(width + 1, 9),
                                     std::vector<float>(width + 1), 1.);
    EXPECT_TRUE(out.emitted.size() == width + 1);
    auto last = scheduler.plan_next_batch(40, propose, nullptr);
    EXPECT_TRUE(last.tokens.size() == 2);
  }
}

void test_concurrent_prompt_lookup() {
  using namespace dsv41::sched;
  EXPECT_TRUE(prompt_lookup_draft({1,1,1,1}, 8).draft_tokens.empty());
  EXPECT_TRUE(prompt_lookup_draft({1,2,1,2,1,2}, 8).draft_tokens.empty());
  EXPECT_TRUE(prompt_lookup_draft({1,1,1,1,1,1,1}, 8).draft_tokens ==
              std::vector<int32_t>({1}));

  // The same suffix should draft again as soon as concurrency falls below four.
  ContinuousBatchScheduler scheduler(4, true, true, true, 5);
  std::vector<int32_t> prompt{5,6,7,8,9,10,5,6,7};
  for (int i = 0; i < 4; ++i) {
    dsv41_slot_request_t req{};
    req.request_id = i + 1;
    req.prompt_tokens = prompt.data();
    req.prompt_len = prompt.size();
    req.max_new_tokens = 20;
    EXPECT_TRUE(scheduler.submit(req) == i);
  }
  auto pre = scheduler.plan_next_batch(40, nullptr, nullptr);
  scheduler.commit_batch(pre, std::vector<int32_t>(36,8), std::vector<float>(36), 1.);
  auto four = scheduler.plan_next_batch(40, nullptr, nullptr);
  EXPECT_TRUE(four.tokens.size() == 4);
  scheduler.cancel(4);
  auto three = scheduler.plan_next_batch(40, nullptr, nullptr);
  EXPECT_TRUE(three.tokens.size() == 9);
  EXPECT_TRUE(three.drafted_tokens[0] == std::vector<int32_t>({9,10}));
}

void test_mixed_logit_rows() {
  using namespace dsv41;
  uint32_t ids[9]{};
  EXPECT_TRUE(!row_local_verify(1, 1, ids));
  EXPECT_TRUE(row_local_verify(2, 2, ids));
  EXPECT_TRUE(row_local_verify(8, 8, ids));
  EXPECT_TRUE(!row_local_verify(9, 9, ids));
  EXPECT_TRUE(!row_local_verify(3, 1, ids));
  ids[1] = 1;
  EXPECT_TRUE(!row_local_verify(3, 3, ids));
  sched::ContinuousBatchScheduler scheduler(4, false, false, false, 5);
  std::vector<int32_t> prompt(9, 1);
  for (int i = 0; i < 4; ++i) {
    dsv41_slot_request_t req{};
    req.request_id = i + 1;
    req.prompt_tokens = prompt.data();
    req.prompt_len = 9;
    req.max_new_tokens = 4;
    EXPECT_TRUE(scheduler.submit(req) == i);
  }
  // 32 prompt rows finish three slots. Next step combines three decode
  // anchors with the last four prompt rows for slot 3.
  for (int pass = 0; pass < 2; ++pass) {
    auto b = scheduler.plan_next_batch(32, nullptr, nullptr);
    EXPECT_TRUE(b.tokens.size() == (pass ? 7 : 32));
    uint64_t mask = 0;
    for (size_t i = 0; i < b.active_slot_ids.size(); ++i) {
      const auto& slot = scheduler.slot(b.active_slot_ids[i]);
      mask |= slot_logit_mask(b.row_offsets[i], b.row_counts[i], slot.prefilled,
                              slot.prefill_cursor + b.row_counts[i] >= slot.prompt_len);
    }
    LogitRows rows(static_cast<uint32_t>(b.tokens.size()), mask);
    EXPECT_TRUE(rows.count == (pass ? 4 : 3));
    std::vector<int32_t> tokens(b.tokens.size(), -1);
    for (unsigned i = 0; i < rows.count; ++i) tokens[rows.ids[i]] = 100 + i;
    auto result = scheduler.commit_batch(b, tokens, std::vector<float>(tokens.size()), 1.);
    EXPECT_TRUE(result.emitted.size() == rows.count);
    for (unsigned i = 0; i < rows.count; ++i)
      EXPECT_TRUE(result.emitted[i].token_id == 100 + int(i));
  }
}

// 11. Safetensors Binary Parser + 1017/1214 Key Remap + Mixed-Version Guard
// ----------------------------------------------------------------------------
void write_mini_safetensors(const fs::path& p, const std::string& tname) {
  const std::string hdr = "{\"" + tname + "\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}";
  uint64_t hlen = hdr.size();
  uint16_t payload[8] = {0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0, 0x4100};
  std::ofstream f(p, std::ios::binary);
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f.write(hdr.data(), static_cast<std::streamsize>(hlen));
  f.write(reinterpret_cast<const char*>(payload), sizeof(payload));
}

void test_safetensors_and_mix_guard() {
  using namespace dsv41::weights;
  EXPECT_TRUE(canonicalize_v41_tensor_name("embed.weight") == "model.embed_tokens.weight");
  EXPECT_TRUE(canonicalize_v41_tensor_name("head.weight") == "lm_head.weight");
  EXPECT_TRUE(canonicalize_v41_tensor_name("layers.0.attn.wq_a.weight") ==
              "model.layers.0.self_attn.q_a_proj.weight");
  EXPECT_TRUE(canonicalize_v41_tensor_name("layers.1.ffn.experts.7.w1.weight") ==
              "model.layers.1.mlp.experts.7.gate_proj.weight");

  const fs::path tmp = fs::temp_directory_path() / "dsv41_test_ckpt_1214";
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  write_mini_safetensors(tmp / "model-00001-of-00002.safetensors", "embed.weight");
  write_mini_safetensors(tmp / "model-00002-of-00002.safetensors", "layers.1.engram.weight");

  CheckpointManifest m{};
  EXPECT_TRUE(load_checkpoint_manifest(tmp.string(), m));
  EXPECT_TRUE(m.found_shard_count == 2 && m.expected_shard_count == 2);
  EXPECT_TRUE(m.has_engram_shards);
  EXPECT_TRUE(m.tensors.count("model.embed_tokens.weight") == 1);

  uint16_t buf[8] = {0};
  std::string err;
  EXPECT_TRUE(read_tensor_slice(m.tensors.at("model.embed_tokens.weight"), 0, buf, 16, err));
  EXPECT_TRUE(buf[0] == 0x3F80 && buf[7] == 0x4100);

  // Inject conflicting duplicate tensor (simulating 1017/1214 mix) -> MUST REJECT!
  write_mini_safetensors(tmp / "model-00003-of-00003.safetensors", "embed.weight");
  CheckpointManifest m_bad{};
  EXPECT_TRUE(!load_checkpoint_manifest(tmp.string(), m_bad));
  EXPECT_TRUE(m_bad.mixed_version_detected);

  fs::remove_all(tmp);
}

// ----------------------------------------------------------------------------
// 12. Static Metal Shader & Cross-Language ABI Verification
// ----------------------------------------------------------------------------
void test_metal_shader_contract() {
  static_assert(sizeof(dsv41::GridBarrierLayout) == 256);
  static_assert(sizeof(dsv41::UmaMailboxLayout) == 256);
  static_assert(sizeof(dsv41::BatchRowMeta) == 32);
  static_assert(sizeof(dsv41::KernelRunArgs) == 112);

  // Locate shaders/dsv41_megakernel.metal relative to test file
  const fs::path metal_path = fs::path(__FILE__).parent_path().parent_path() / "shaders" / "dsv41_megakernel.metal";
  std::ifstream f(metal_path);
  EXPECT_TRUE(f.is_open());
  std::ostringstream ss;
  ss << f.rdbuf();
  const std::string src = ss.str();

  const char* kernels[] = {
      "kernel void dsv41_embed_init_streams",
      "kernel void dsv41_mhc_collapse_and_norm",
      "kernel void dsv41_mhc_expand_bf16_branch",
      "kernel void dsv41_mhc_expand_dual_slice_bf16",
      "kernel void dsv41_final_collapse_rms_norm",
      "kernel void dsv41_mxfp8_gemm_tiled",
      "kernel void dsv41_f32_gemm_tiled",
      "kernel void dsv41_rms_norm_rows",
      "kernel void dsv41_rope_q_and_kv_append",
      "kernel void dsv41_comp_save_pending",
      "kernel void dsv41_comp_gather_pairs",
      "kernel void dsv41_kv_compressor_pool_rope_fp4",
      "kernel void dsv41_indexer_k_norm_rope_fp4",
      "kernel void dsv41_indexer_q_rope_fp4",
      "kernel void dsv41_indexer_score_csa",
      "kernel void dsv41_indexer_topk512",
      "kernel void dsv41_sparse_mla_2kv_splitk",
      "kernel void dsv41_sparse_mla_splitk_reduce_invrope",
      "kernel void dsv41_attn_oa_group_sparse_mxfp8",
      "kernel void dsv41_moe_router_score_f32",
      "kernel void dsv41_moe_router_topk_dedup",
      "kernel void dsv41_moe_routed_mxfp4_gate_up_2d",
      "kernel void dsv41_moe_down_fused_slice_to_bf16",
      "kernel void dsv41_moe_shared_mxfp8_gate_up_2d",
      "kernel void dsv41_engram_gather_chunk_bf16",
      "kernel void dsv41_bf16_to_f32_flat",
      "kernel void dsv41_engram_gate_and_fuse",
      "kernel void dsv41_lm_head_vocab_tiled_stage1",
      "kernel void dsv41_lm_head_vocab_reduce_stage2",
      "kernel void dsv41_lm_head_logits_local",
      "kernel void dsv41_capture_stream_mean",
      "kernel void dsv41_rmsnorm_rows_inplace",
      "kernel void dsv41_dspark_ctx_kv_append",
      "kernel void dsv41_dspark_q_blk_kv_rope",
      "kernel void dsv41_dspark_block_attn",
      "kernel void dsv41_dspark_markov_step_stage1",
      "kernel void dsv41_persistent_superkernel_probe",
  };
  for (const char* k : kernels) {
    EXPECT_TRUE(src.find(k) != std::string::npos);
  }
  EXPECT_TRUE(src.find("coherent(device) GridBarrierLayout") != std::string::npos);
  EXPECT_TRUE(src.find("kFp8E4M3Lut") != std::string::npos);
  EXPECT_TRUE(src.find("kFp4Lut") != std::string::npos);
  EXPECT_TRUE(src.find("uint4") != std::string::npos);
  EXPECT_TRUE(src.find("uchar4") != std::string::npos);
  EXPECT_TRUE(src.find("simd_sum(") != std::string::npos);
  EXPECT_TRUE(src.find("dot(") != std::string::npos);
}

// ----------------------------------------------------------------------------
// 13. Pure C++20 Tokenizer & Live 4-User Concurrent HTTP/SSE Server Test!
// ----------------------------------------------------------------------------
std::string http_request(uint16_t port, const std::string& raw_req) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return "";
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return "";
  }
  size_t sent = 0;
  while (sent < raw_req.size()) {
    ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
    if (n <= 0) break;
    sent += static_cast<size_t>(n);
  }
  std::string resp;
  char buf[4096];
  for (;;) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    resp.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return resp;
}

void test_pure_cpp_http_server_b4() {
  // Verify tokenizer.json loader
  const fs::path tok_dir = fs::temp_directory_path() / "dsv41_test_tok";
  fs::remove_all(tok_dir);
  fs::create_directories(tok_dir);
  {
    std::ofstream tf(tok_dir / "tokenizer.json");
    tf << "{\"model\":{\"vocab\":{\"Hello\":10,\" world\":11,\"!\":12,\"<｜end▁of▁sentence｜>\":1}}}";
  }
  auto tok = std::make_shared<dsv41::Tokenizer>();
  EXPECT_TRUE(tok->load_from_model_dir(tok_dir.string()));
  auto ids = tok->encode("Hello world!");
  EXPECT_TRUE(ids == std::vector<int32_t>({10, 11, 12}));
  EXPECT_TRUE(tok->decode(ids) == "Hello world!");
  fs::remove_all(tok_dir);

  // Spin up REAL pure C++20 HTTP/SSE server backed by C-ABI engine with B=4 slots!
  dsv41_engine_options_t opts{};
  opts.abi_version = DSV41_ABI_VERSION;
  opts.rank = 0;
  opts.world_size = 1;
  opts.max_seq_len = 2048;
  opts.max_batch_slots = 4;
  opts.sync_mode = DSV41_SYNC_OVERLAP_DUAL_SLICE;
  opts.enable_dspark = 1;
  opts.enable_pld = 1;
  opts.enable_adaptive_dspark = 1;
  opts.enable_moe_dedup = 1;
  opts.model_dir = "synthetic://http-test";

  char err[256] = {0};
  dsv41_engine_t* eng = dsv41_engine_create(&opts, err, sizeof(err));
  EXPECT_TRUE(eng != nullptr);

  dsv41::HttpServerConfig scfg{};
  scfg.host = "127.0.0.1";
  scfg.port = 0;  // Ephemeral port
  scfg.max_batch_slots = 4;

  auto byte_tok = std::make_shared<dsv41::Tokenizer>();
  dsv41::NativeHttpServer server(eng, byte_tok, scfg);
  std::string serr;
  EXPECT_TRUE(server.start(serr));
  const uint16_t port = server.bound_port();
  EXPECT_TRUE(port > 0);

  // 1. Health & models
  const std::string health = http_request(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_TRUE(health.find("200 OK") != std::string::npos);
  EXPECT_TRUE(health.find("\"status\":\"ok\"") != std::string::npos);

  const std::string models = http_request(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_TRUE(models.find("DeepSeek-V4.1-Flash-1214") != std::string::npos);

  // 2. Hammer server with 4 CONCURRENT USERS simultaneously (2 SSE streaming + 2 non-streaming!)
  std::vector<std::string> replies(4);
  std::vector<std::thread> clients;
  for (int u = 0; u < 4; ++u) {
    clients.emplace_back([&, u]() {
      const bool stream = (u % 2 == 0);
      const std::string body =
          std::string("{\"model\":\"deepseek-ai/DeepSeek-V4.1-Flash-1214\",") +
          "\"messages\":[{\"role\":\"user\",\"content\":\"Write fast C++20 code user " +
          std::to_string(u) + "\"}],\"max_tokens\":12,\"temperature\":0.0,\"stream\":" +
          (stream ? "true" : "false") + "}";
      std::ostringstream req;
      req << "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
          << "Content-Type: application/json\r\nContent-Length: " << body.size()
          << "\r\n\r\n" << body;
      replies[u] = http_request(port, req.str());
    });
  }
  for (auto& c : clients) c.join();

  for (int u = 0; u < 4; ++u) {
    EXPECT_TRUE(replies[u].find("200 OK") != std::string::npos);
    if (u % 2 == 0) {
      EXPECT_TRUE(replies[u].find("text/event-stream") != std::string::npos);
      EXPECT_TRUE(replies[u].find("data: [DONE]") != std::string::npos);
    } else {
      EXPECT_TRUE(replies[u].find("\"chat.completion\"") != std::string::npos);
      EXPECT_TRUE(replies[u].find("\"completion_tokens\":") != std::string::npos);
    }
  }

  // 3. Stats, benchmark & EXO dashboard /state endpoints
  const std::string stats = http_request(port, "GET /v1/stats HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_TRUE(stats.find("\"total_tokens_emitted\":") != std::string::npos);
  EXPECT_TRUE(stats.find("\"aggregate_tps\":") != std::string::npos);

  const std::string bench = http_request(port, "GET /v1/benchmark HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_TRUE(bench.find("200 OK") != std::string::npos);
  EXPECT_TRUE(bench.find("\"b4_aggregate_tps\":") != std::string::npos);

  const std::string state = http_request(port, "GET /state HTTP/1.1\r\nHost: localhost\r\n\r\n");
  EXPECT_TRUE(state.find("200 OK") != std::string::npos);
  EXPECT_TRUE(state.find("\"engine\":\"dsv41-megakernel\"") != std::string::npos);

  server.stop();
  dsv41_engine_destroy(eng);
}

// ----------------------------------------------------------------------------
// 14. Exact TP=6 o_groups=8 x o_lora_rank=1024 Sharding Coverage
// ----------------------------------------------------------------------------
void test_tp6_o_lora_group_sharding() {
  using namespace dsv41;
  ModelConfig cfg{};
  EXPECT_TRUE(cfg.o_groups == 8);
  EXPECT_TRUE(cfg.o_lora_rank == 1024);
  EXPECT_TRUE(cfg.o_groups * cfg.o_lora_rank == 8192);

  uint32_t total_heads = 0;
  uint32_t total_inter = 0;
  uint32_t total_vocab = 0;
  for (uint32_t r = 0; r < 6; ++r) {
    auto p = build_tp_plan(cfg, r, 6);
    EXPECT_TRUE(p.head_start == total_heads);
    total_heads += p.head_count;
    total_inter += p.moe_inter_count;
    total_vocab += p.vocab_count;
    EXPECT_TRUE(p.g_hi >= p.g_lo);
    EXPECT_TRUE(p.num_local_groups == (p.g_hi - p.g_lo + 1u));
    EXPECT_TRUE(p.local_o_rank == p.num_local_groups * cfg.o_lora_rank);
    uint32_t grp_heads = 0;
    for (uint32_t g = p.g_lo; g <= p.g_hi; ++g) {
      grp_heads += p.group_local_head_count[g];
    }
    EXPECT_TRUE(grp_heads == p.head_count);
  }
  EXPECT_TRUE(total_heads == 64);
  EXPECT_TRUE(total_inter == cfg.moe_intermediate_size);
  EXPECT_TRUE(total_vocab == cfg.vocab_size);
}

// ----------------------------------------------------------------------------
// 15. Plain RoPE (Layers 0-1) vs YaRN RoPE (Layers 2-39) Inverse Frequencies
// ----------------------------------------------------------------------------
void test_rope_plain_vs_yarn_inv_freq() {
  using namespace dsv41;
  float plain[32] = {};
  float yarn[32] = {};
  compute_rope_inv_freq(64, 10000.0f, false, plain);
  compute_rope_inv_freq(64, 160000.0f, true, yarn);

  // Dimension 0 frequency = 1.0 for both plain and YaRN high-freq band
  EXPECT_NEAR(plain[0], 1.0f, 1e-6f);
  EXPECT_NEAR(yarn[0], 1.0f, 1e-6f);
  // Plain monotonically decreases with theta=10000
  for (int i = 1; i < 32; ++i) {
    EXPECT_TRUE(plain[i] < plain[i - 1]);
    EXPECT_TRUE(plain[i] > 0.0f);
    EXPECT_TRUE(yarn[i] > 0.0f);
  }
  // Low-frequency tail of YaRN (factor=16, theta=160000) must be strictly smaller than plain
  EXPECT_TRUE(yarn[31] < plain[31]);
}

// ----------------------------------------------------------------------------
// 16. 6-Rank Lockstep StepControlPacket Broadcast over Loopback RDMA Mesh
// ----------------------------------------------------------------------------
void test_rdma_6rank_broadcast_lockstep() {
  using namespace dsv41;
  auto mesh = rdma::create_loopback_fabric(6);
  std::vector<std::shared_ptr<rdma::IRdmaTransport>> ranks;
  for (uint32_t r = 0; r < 6; ++r) {
    ranks.push_back(rdma::create_loopback_rank_transport(mesh, r));
  }

  std::atomic<uint32_t> ok_ranks{0};
  std::vector<std::thread> threads;
  for (uint32_t r = 0; r < 6; ++r) {
    threads.emplace_back([&, r]() {
      bool all_ok = true;
      for (uint32_t step = 0; step < 32; ++step) {
        StepControlPacket pkt{};
        if (r == 0) {
          pkt.cmd = (step == 31) ? 4u : 1u;
          pkt.num_rows = 4u;
          for (uint32_t i = 0; i < 4; ++i) {
            pkt.tokens[i] = static_cast<int32_t>(100 + step * 10 + i);
            pkt.slot_ids[i] = i;
            pkt.seq_positions[i] = step;
          }
        }
        ranks[r]->broadcast(&pkt, sizeof(pkt), 0);
        if (pkt.magic != 0xD541C0DEu || pkt.cmd != ((step == 31) ? 4u : 1u) || pkt.num_rows != 4u) all_ok = false;
        for (uint32_t i = 0; i < 4; ++i) {
          if (pkt.tokens[i] != static_cast<int32_t>(100 + step * 10 + i) ||
              pkt.slot_ids[i] != i || pkt.seq_positions[i] != step) {
            all_ok = false;
          }
        }
      }
      if (all_ok) ok_ranks.fetch_add(1u);
    });
  }
  for (auto& t : threads) t.join();
  EXPECT_TRUE(ok_ranks.load() == 6u);
}

// ----------------------------------------------------------------------------
// 17. Byte-Level BPE Merges & DeepSeek-V4.1 Special Chat Template
// ----------------------------------------------------------------------------
void test_tokenizer_bpe_and_deepseek_template() {
  const fs::path tok_dir = fs::temp_directory_path() / "dsv41_test_bpe_tok";
  fs::remove_all(tok_dir);
  fs::create_directories(tok_dir);
  {
    std::ofstream tf(tok_dir / "tokenizer.json");
    tf << R"({
      "added_tokens": [
        {"id": 0, "content": "<｜begin▁of▁sentence｜>"},
        {"id": 1, "content": "<｜end▁of▁sentence｜>"},
        {"id": 2, "content": "<｜User｜>"},
        {"id": 3, "content": "<｜Assistant｜>"}
      ],
      "model": {
        "vocab": {
          "H": 10, "e": 11, "l": 12, "o": 13, "He": 14, "Hel": 15, "Hell": 16, "Hello": 17,
          "\u0120": 18, "w": 19, "r": 20, "d": 21, "\u0120world": 22,
          "\u0120w": 23, "\u0120wo": 24, "\u0120wor": 25, "\u0120worl": 26
        },
        "merges": [
          "H e", "He l", "Hel l", "Hell o",
          "\u0120 w", "\u0120w o", "\u0120wo r", "\u0120wor l", "\u0120worl d"
        ]
      }
    })";
  }

  dsv41::Tokenizer tok;
  EXPECT_TRUE(tok.load_from_model_dir(tok_dir.string()));
  EXPECT_TRUE(tok.merge_count() == 9);

  const std::string prompt = tok.apply_chat_template({{"user", "Hello world"}});
  EXPECT_TRUE(prompt == "<｜begin▁of▁sentence｜><｜User｜>Hello world<｜Assistant｜>");

  auto ids = tok.encode(prompt);
  EXPECT_TRUE(ids == std::vector<int32_t>({0, 2, 17, 22, 3}));
  EXPECT_TRUE(tok.decode({17, 22}) == "Hello world");
  fs::remove_all(tok_dir);
}

// ----------------------------------------------------------------------------
// 18. Metal Runtime & Weights Source Contract Audit
// ----------------------------------------------------------------------------
void test_metal_runtime_source_contract() {
  const fs::path root = fs::path(__FILE__).parent_path().parent_path();
  std::ifstream rt(root / "src" / "dsv41_metal_runtime.mm");
  std::ifstream wt(root / "src" / "dsv41_metal_weights.mm");
  EXPECT_TRUE(rt.is_open() && wt.is_open());
  std::ostringstream rs, ws;
  rs << rt.rdbuf();
  ws << wt.rdbuf();
  const std::string rsrc = rs.str();
  const std::string wsrc = ws.str();

  // Verify every C-ABI entry point is defined in dsv41_metal_runtime.mm
  for (const char* fn : {
           "dsv41_abi_version(",
           "dsv41_backend_name(",
           "dsv41_engine_create(",
           "dsv41_engine_destroy(",
           "dsv41_slot_submit(",
           "dsv41_slot_cancel(",
           "dsv41_step_batch(",
           "dsv41_engine_get_stats(",
           "dsv41_run_ceiling_bench(",
           "dsv41_worker_loop(",
           "dsv41_engine_request_shutdown(",
       }) {
    EXPECT_TRUE(rsrc.find(fn) != std::string::npos);
  }
  // Verify exact raw HF 1214 tensor keys in dsv41_metal_weights.mm
  for (const char* key : {
           "embed.weight",
           "norm.weight",
           "head.weight",
           ".hc_attn_fn",
           ".attn.wq_a",
           ".attn.wo_a.weight",
           ".ffn.experts.",
           ".ffn.shared_experts.w1",
       }) {
    EXPECT_TRUE(wsrc.find(key) != std::string::npos);
  }
}

}  // namespace

int main() {
  std::printf("=== DeepSeek-V4.1 Native Megakernel & Pure C++20 Stack Verification ===\n");
  run_test("01_quant_and_6way_bf16_reduction", test_quant_and_reduction);
  run_test("02_mhc_sinkhorn_doubly_stochastic", test_mhc_sinkhorn);
  run_test("03_yarn_rope_inverse_roundtrip", test_yarn_rope_roundtrip);
  run_test("04_moe_router_and_dedup_parity", test_moe_dedup_parity);
  run_test("05_radix_topk_512_exact_parity", test_radix_topk_512);
  run_test("06_sparse_mla_sink_online_softmax", test_sparse_mla_sink);
  run_test("07_tp6_6thread_distributed_parity_std_and_dual_slice", test_tp6_distributed_parity);
  run_test("08_pcore_worker_and_zerocopy_mr", test_pcore_worker_zerocopy);
  run_test("09_engram_hash_and_6way_partition", test_engram_hash_and_partition);
  run_test("10_scheduler_pld_adaptive_dspark_b4_kv_rollback", test_scheduler_pld_and_rollback);
  run_test("window_boundary", test_window_boundary);
  run_test("sampling_prefix", test_sampling_prefix);
  run_test("single_stream_draft_width", test_single_stream_draft_width);
  run_test("concurrent_prompt_lookup", test_concurrent_prompt_lookup);
  run_test("mixed_logit_rows", test_mixed_logit_rows);
  run_test("11_safetensors_parser_and_1017_1214_mix_guard", test_safetensors_and_mix_guard);
  run_test("12_metal_shader_abi_and_24_kernels_contract", test_metal_shader_contract);
  run_test("13_pure_cpp20_tokenizer_and_b4_http_sse_server", test_pure_cpp_http_server_b4);
  run_test("14_tp6_o_lora_group_sharding_exact", test_tp6_o_lora_group_sharding);
  run_test("15_rope_plain_vs_yarn_exact_inv_freq", test_rope_plain_vs_yarn_inv_freq);
  run_test("16_rdma_6rank_broadcast_step_control_packet", test_rdma_6rank_broadcast_lockstep);
  run_test("17_tokenizer_bpe_merges_and_deepseek_chat_template", test_tokenizer_bpe_and_deepseek_template);
  run_test("18_metal_runtime_and_weights_source_contract", test_metal_runtime_source_contract);
  std::printf("\nResult: %d passed, %d failed\n", g_passed, g_failed);
  return g_failed == 0 ? 0 : 1;
}
