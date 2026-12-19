#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace dsv41 {

// ============================================================================
// DeepSeek-V4.1-Flash (1017 & 1214) Exact Architectural Constants
// Matches deepseek-ai/DeepSeek-V4.1-Flash-1214/config.json bit-for-bit.
// ============================================================================

inline constexpr uint32_t kVocabSize = 129280;
inline constexpr uint32_t kHiddenSize = 5120;
inline constexpr uint32_t kNumHiddenLayers = 40;
inline constexpr uint32_t kNumAttentionHeads = 64;
inline constexpr uint32_t kNumKvHeads = 1;
inline constexpr uint32_t kHeadDim = 512;
inline constexpr uint32_t kQkRopeHeadDim = 64;
inline constexpr uint32_t kQLoraRank = 1280;
inline constexpr uint32_t kOLoraRank = 1024;
inline constexpr uint32_t kOGroups = 8;
inline constexpr uint32_t kMoeIntermediateSize = 2304;
inline constexpr uint32_t kNumRoutedExperts = 384;
inline constexpr uint32_t kNumSharedExperts = 1;
inline constexpr uint32_t kNumExpertsPerTok = 6;
inline constexpr float kSwigluLimit = 10.0f;
inline constexpr float kRmsNormEps = 1e-20f;
inline constexpr float kRoutedScalingFactor = 1.5f;

inline constexpr uint32_t kSlidingWindow = 128;
inline constexpr float kRopeTheta = 10000.0f;
inline constexpr float kCompressRopeTheta = 160000.0f;
inline constexpr float kYarnFactor = 16.0f;
inline constexpr float kYarnBetaFast = 32.0f;
inline constexpr float kYarnBetaSlow = 1.0f;
inline constexpr uint32_t kOrigMaxPositionEmbeddings = 65536;
inline constexpr uint32_t kMaxPositionEmbeddings = 1048576;

inline constexpr uint32_t kIndexNHeads = 32;
inline constexpr uint32_t kIndexHeadDim = 128;
inline constexpr uint32_t kIndexTopk = 512;
inline constexpr uint32_t kCandidateSourceLayerId = 20;
inline constexpr uint32_t kCandidateTopkBlocks = 2048;
inline constexpr uint32_t kCandidateBlockSize = 8;

inline constexpr uint32_t kHcMult = 4;
inline constexpr uint32_t kHcSinkhornIters = 20;
inline constexpr float kHcEps = 1e-6f;

inline constexpr uint32_t kEngramLayer0 = 1;
inline constexpr uint32_t kEngramLayer1 = 14;
inline constexpr uint64_t kEngramNumEmbeddings0 = 384006168ULL;
inline constexpr uint64_t kEngramNumEmbeddings1 = 384016682ULL;
inline constexpr uint32_t kEngramMaxNgram = 4;
inline constexpr uint32_t kEngramVocabSize = 16000000;
inline constexpr uint32_t kEngramNHeads = 8;
inline constexpr uint32_t kEngramHeadDim = 256;
inline constexpr uint32_t kEngramCols = (kEngramMaxNgram - 1) * kEngramNHeads;  // 24
inline constexpr uint32_t kEngramRowDim = kEngramCols * kEngramHeadDim;         // 6144
inline constexpr uint64_t kEngramChunkRows = 8000000ULL;  // ~2.05 GB per Metal chunk (< 2.15 GB limit)
inline constexpr uint32_t kEngramPadTokenId = 2;
inline constexpr uint32_t kEngramCompressedVocab = 99092;

inline constexpr uint32_t kNumDsparkStages = 3;
inline constexpr uint32_t kDsparkBlockSize = 5;
inline constexpr uint32_t kDsparkNoiseTokenId = 128799;
inline constexpr uint32_t kDsparkMarkovRank = 256;
inline constexpr uint32_t kDsparkRoutedExperts = 128;
inline constexpr uint32_t kDsparkExpertsPerTok = 3;

// Continuous batching limits (targets B=4..8 concurrent users, S_total <= 40 rows/round)
inline constexpr uint32_t kMaxBatchSlots = 8;
inline constexpr uint32_t kMaxDraftPerSlot = 8;   // 4 DSpark or up to 7 PLD
inline constexpr uint32_t kMaxVerifyRows = 40;    // e.g. 4 users x 10 or 8 users x 5
inline constexpr uint32_t kQuantBlock32 = 32;
inline constexpr uint32_t kDualSliceSplit = 2;    // Overlap slice 0 RDMA with slice 1 GEMM
inline constexpr uint32_t kSwaRingSize = 256;     // Ring >= sliding_window(128) + max_verify(40)
inline constexpr uint32_t kDefaultMaxCsa = 8192;  // Up to 16,384 tokens on ratio=2 layers

// Helpers matching model.py layer routing bit-for-bit
inline constexpr int32_t kv_source_index_for_layer(uint32_t layer_idx) noexcept {
  if (layer_idx < 2u) return -1;
  if (layer_idx < 8u) return 0;
  if (layer_idx < 14u) return 1;
  if (layer_idx < 20u) return 2;
  return 3;
}
inline constexpr bool is_kv_source_layer(uint32_t layer_idx) noexcept {
  return layer_idx == 2u || layer_idx == 8u || layer_idx == 14u || layer_idx == 20u;
}
inline constexpr bool is_index_source_layer(uint32_t layer_idx) noexcept {
  return layer_idx == 2u || layer_idx == 8u || layer_idx == 14u || layer_idx == 20u ||
         layer_idx == 24u || layer_idx == 28u || layer_idx == 32u || layer_idx == 36u;
}
inline constexpr uint32_t compress_ratio_for_layer(uint32_t layer_idx) noexcept {
  if (layer_idx < 2u) return 0u;
  if (layer_idx < 20u) return 2u;
  return 1u;
}
inline constexpr int32_t engram_index_for_layer(uint32_t layer_idx) noexcept {
  if (layer_idx == kEngramLayer0) return 0;
  if (layer_idx == kEngramLayer1) return 1;
  return -1;
}

// Compress ratios per layer (layers 0..39 + 3 MTP stages)
inline constexpr std::array<uint8_t, 43> kCompressRatios = {
    0, 0, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0,
};

inline constexpr std::array<uint8_t, 4> kKvSourceLayerIds = {2, 8, 14, 20};
inline constexpr std::array<uint8_t, 8> kIndexSourceLayerIds = {2, 8, 14, 20, 24, 28, 32, 36};
inline constexpr std::array<uint8_t, 3> kDsparkTargetLayerIds = {37, 38, 39};

// Runtime model configuration (also supports tiny configs for unit/parity tests)
struct ModelConfig {
  uint32_t vocab_size = kVocabSize;
  uint32_t hidden_size = kHiddenSize;
  uint32_t num_hidden_layers = kNumHiddenLayers;
  uint32_t num_attention_heads = kNumAttentionHeads;
  uint32_t head_dim = kHeadDim;
  uint32_t qk_rope_head_dim = kQkRopeHeadDim;
  uint32_t q_lora_rank = kQLoraRank;
  uint32_t o_lora_rank = kOLoraRank;
  uint32_t o_groups = kOGroups;
  uint32_t moe_intermediate_size = kMoeIntermediateSize;
  uint32_t n_routed_experts = kNumRoutedExperts;
  uint32_t num_experts_per_tok = kNumExpertsPerTok;
  float routed_scaling_factor = kRoutedScalingFactor;
  float gate_temp = 1.0f;
  float swiglu_limit = kSwigluLimit;
  float rms_norm_eps = kRmsNormEps;
  uint32_t sliding_window = kSlidingWindow;
  uint32_t local_layer_count = 2;
  float rope_theta = kRopeTheta;
  float compress_rope_theta = kCompressRopeTheta;
  uint32_t index_n_heads = kIndexNHeads;
  uint32_t index_head_dim = kIndexHeadDim;
  uint32_t index_topk = kIndexTopk;
  uint32_t hc_mult = kHcMult;
  uint32_t hc_sinkhorn_iters = kHcSinkhornIters;
  float hc_eps = kHcEps;
  uint32_t max_seq_len = 131072;
  uint32_t max_batch_slots = kMaxBatchSlots;
  uint32_t num_dspark_stages = kNumDsparkStages;
  uint32_t dspark_block_size = kDsparkBlockSize;
  uint32_t dspark_markov_rank = kDsparkMarkovRank;
  uint32_t dspark_n_routed_experts = kDsparkRoutedExperts;
  uint32_t dspark_num_experts_per_tok = kDsparkExpertsPerTok;
  uint32_t engram_pad_token_id = kEngramPadTokenId;
  bool norm_topk_prob = true;
};

// Exact TP=1..N sharding plan matching model.py::_head_partition and sharding.py
struct TpPlan {
  uint32_t rank = 0;
  uint32_t world_size = 1;

  // Attention head partition (e.g. for 64 heads, TP=6 -> [11, 11, 10, 11, 11, 10])
  uint32_t head_start = 0;
  uint32_t head_count = 64;

  // Output LoRA group ownership per rank (group g spans [g*8, (g+1)*8))
  // Each rank owns the exact head intersection for each active group g in [g_lo..g_hi].
  uint32_t g_lo = 0;
  uint32_t g_hi = 7;
  uint32_t num_local_groups = 8;
  std::array<uint32_t, kOGroups> group_local_head_start{};
  std::array<uint32_t, kOGroups> group_local_head_count{};
  std::array<uint32_t, kOGroups> group_global_head_start{};
  uint32_t local_o_rank = 8192;  // num_local_groups * o_lora_rank (matches model.py!)

  // MoE intermediate slice (2304 / 6 = 384 = 12 x 32 exact MXFP4/MXFP8 blocks)
  uint32_t moe_inter_start = 0;
  uint32_t moe_inter_count = 2304;

  // Vocab-sharded LM head & Markov head
  uint32_t vocab_start = 0;
  uint32_t vocab_count = 129280;

  // 6-way RAM-resident Engram row partition (zero SSD reads during decode)
  uint64_t engram0_row_start = 0;
  uint64_t engram0_row_count = kEngramNumEmbeddings0;
  uint64_t engram1_row_start = 0;
  uint64_t engram1_row_count = kEngramNumEmbeddings1;

  // Dual-slice hidden split for overlapped RDMA
  uint32_t slice0_hidden_start = 0;
  uint32_t slice0_hidden_count = 2560;
  uint32_t slice1_hidden_start = 2560;
  uint32_t slice1_hidden_count = 2560;
};

// Matches src/exo/worker/engines/mlx/models/deepseek_v41/model.py::_head_partition bit-for-bit:
// base, rem = divmod(num_heads, world_size) -> [11, 11, 11, 11, 10, 10] for 64 heads / 6 ranks.
inline std::vector<uint32_t> compute_head_partition(uint32_t num_heads, uint32_t world_size) {
  std::vector<uint32_t> counts(world_size, 0);
  if (world_size == 0) return counts;
  const uint32_t base = num_heads / world_size;
  const uint32_t rem = num_heads % world_size;
  for (uint32_t r = 0; r < world_size; ++r) {
    counts[r] = base + (r < rem ? 1u : 0u);
  }
  return counts;
}

inline TpPlan compute_tp_plan(uint32_t rank, uint32_t world_size, const ModelConfig& cfg) {
  TpPlan p{};
  p.rank = rank;
  p.world_size = world_size;

  auto heads = compute_head_partition(cfg.num_attention_heads, world_size);
  uint32_t hs = 0;
  for (uint32_t r = 0; r < rank; ++r) hs += heads[r];
  p.head_start = hs;
  p.head_count = heads[rank];

  const uint32_t heads_per_group = cfg.num_attention_heads / cfg.o_groups;
  // Each output group has width o_lora_rank (1024), so o_b_proj total input is o_groups * o_lora_rank (8192).
  // Matches model.py::_extract_oa_slice and Model.shard lines 2911-2948 bit-for-bit!
  p.g_lo = p.head_start / heads_per_group;
  p.g_hi = (p.head_start + p.head_count - 1u) / heads_per_group;
  p.num_local_groups = p.g_hi - p.g_lo + 1u;
  uint32_t local_o = 0;
  for (uint32_t g = 0; g < cfg.o_groups && g < kOGroups; ++g) {
    const uint32_t g_lo = g * heads_per_group;
    const uint32_t g_hi = g_lo + heads_per_group;
    const uint32_t lo = std::max(g_lo, p.head_start);
    const uint32_t hi = std::min(g_hi, p.head_start + p.head_count);
    if (hi > lo) {
      p.group_global_head_start[g] = lo;
      p.group_local_head_start[g] = lo - p.head_start;
      p.group_local_head_count[g] = hi - lo;
      local_o += cfg.o_lora_rank;
    } else {
      p.group_global_head_start[g] = 0;
      p.group_local_head_start[g] = 0;
      p.group_local_head_count[g] = 0;
    }
  }
  p.local_o_rank = local_o;

  // MoE intermediate: exact 32-element block aligned division
  const uint32_t inter_blocks = cfg.moe_intermediate_size / kQuantBlock32;
  const uint32_t blocks_base = inter_blocks / world_size;
  const uint32_t blocks_rem = inter_blocks % world_size;
  uint32_t b_start = 0;
  for (uint32_t r = 0; r < rank; ++r) b_start += blocks_base + (r < blocks_rem ? 1u : 0u);
  const uint32_t b_cnt = blocks_base + (rank < blocks_rem ? 1u : 0u);
  p.moe_inter_start = b_start * kQuantBlock32;
  p.moe_inter_count = b_cnt * kQuantBlock32;

  // Vocab sharding
  const uint32_t v_base = cfg.vocab_size / world_size;
  const uint32_t v_rem = cfg.vocab_size % world_size;
  uint32_t v_start = 0;
  for (uint32_t r = 0; r < rank; ++r) v_start += v_base + (r < v_rem ? 1u : 0u);
  p.vocab_start = v_start;
  p.vocab_count = v_base + (rank < v_rem ? 1u : 0u);

  // 6-way Engram RAM sharding (row-contiguous)
  auto split_u64 = [world_size, rank](uint64_t total, uint64_t& start, uint64_t& count) {
    const uint64_t base = total / world_size;
    const uint64_t rem = total % world_size;
    start = rank * base + std::min<uint64_t>(rank, rem);
    count = base + (rank < rem ? 1ULL : 0ULL);
  };
  split_u64(kEngramNumEmbeddings0, p.engram0_row_start, p.engram0_row_count);
  split_u64(kEngramNumEmbeddings1, p.engram1_row_start, p.engram1_row_count);

  // Dual-slice split (aligned to 32 for MXFP8/MXFP4 blocks & NEON 32-element unroll)
  const uint32_t half = ((cfg.hidden_size / 2) / 32u) * 32u;
  p.slice0_hidden_start = 0;
  p.slice0_hidden_count = half;
  p.slice1_hidden_start = half;
  p.slice1_hidden_count = cfg.hidden_size - half;
  return p;
}

inline TpPlan build_tp_plan(const ModelConfig& cfg, uint32_t rank, uint32_t world_size) noexcept {
  return compute_tp_plan(rank, world_size, cfg);
}

// ============================================================================
// GPU <-> CPU Shared C-ABI Structures (100% identical to dsv41_megakernel.metal)
// Padded to 128-byte cache lines to eliminate UltraFusion cross-die false sharing.
// ============================================================================

struct alignas(128) GridBarrierLayout {
  uint32_t arrived;
  uint32_t _pad0[31];
  uint32_t epoch;
  uint32_t _pad1[31];
};
static_assert(sizeof(GridBarrierLayout) == 256, "GridBarrierLayout must span 2 x 128B cache lines");

struct alignas(128) UmaMailboxLayout {
  uint32_t gpu_to_cpu_seq;
  uint32_t gpu_to_cpu_op;      // 1=attn_allsum, 2=moe_allsum, 3=engram_allsum, 4=lm_allgather, 5=slice0, 6=slice1
  uint32_t gpu_to_cpu_layer;
  uint32_t gpu_to_cpu_bytes;
  uint32_t _pad0[28];

  uint32_t cpu_to_gpu_seq;
  uint32_t cpu_to_gpu_status;  // 0=ok, non-zero=abort
  uint32_t _pad1[30];
};
static_assert(sizeof(UmaMailboxLayout) == 256, "UmaMailboxLayout must span 2 x 128B cache lines");

// Per-row batch descriptor passed into every fused Metal kernel for B=1..8 continuous batching
struct alignas(16) BatchRowMeta {
  uint32_t slot_id;            // 0..kMaxBatchSlots-1
  uint32_t seq_pos;            // Absolute token position in slot's sequence
  uint32_t swa_len;            // Valid SWA window rows <= 128
  uint32_t csa_len;            // Valid compressed CSA2 rows
  uint32_t token_id;           // Token ID for embedding / Engram
  uint32_t row_in_slot;        // 0..(verify_len-1) within this slot
  uint32_t has_candidate_mask; // 1 for layers > 20 when csa_len > 16384
  uint32_t _pad;
};
static_assert(sizeof(BatchRowMeta) == 32, "BatchRowMeta must be 32 bytes");

// Kernel dispatch parameters passed in Metal constant buffer slot 0
struct alignas(16) KernelRunArgs {
  uint32_t layer_idx;
  uint32_t num_rows;           // S_total across all active batch slots (1..40)
  uint32_t hidden_size;        // 5120
  uint32_t q_lora_rank;        // 1280
  uint32_t local_heads;        // 11 or 10 for TP=6
  uint32_t head_dim;           // 512
  uint32_t rope_dim;           // 64
  uint32_t local_o_rank;       // active o_lora_rank on this rank
  uint32_t local_inter_size;   // 384 for TP=6
  uint32_t n_routed_experts;   // 384 (or 128 for DSpark)
  uint32_t top_k;              // 6 (or 3 for DSpark)
  uint32_t vocab_local;        // 21547 or 21546 for TP=6
  uint32_t vocab_start;        // Global token offset for this rank
  uint32_t slice_start;        // For dual-slice RDMA overlap (0 or 2560)
  uint32_t slice_count;        // 2560 or 5120
  uint32_t hc_mult;            // 4
  uint32_t hc_sinkhorn_iters;  // 20
  uint32_t compress_ratio;     // 0, 1, or 2
  uint32_t index_topk;         // 512
  uint32_t num_tgs;            // Persistent threadgroup count (60 or 80)
  float rms_norm_eps;          // 1e-20f
  float hc_eps;                // 1e-6f
  float swiglu_limit;          // 10.0f
  float routed_scale;          // 1.5f
  float attn_scale;            // 1 / sqrt(512)
  float rope_theta;            // 10000.0f
  uint32_t norm_topk_prob;     // 1
  uint32_t flags;              // bit 0=overlap_slice, bit 1=use_mma, bit 2=greedy_only, bit 3=engram_layer
};
static_assert(sizeof(KernelRunArgs) == 112, "KernelRunArgs must be 112 bytes");

// Exact Rank 0 -> Ranks 1..N lockstep step control packet broadcast over TB5 RDMA (~10 us).
// Enables ZERO-Python 6-Mac distributed serving where only Rank 0 runs HTTP/SSE + scheduler!
struct alignas(64) StepControlPacket {
  uint32_t magic = 0xD541C0DEu;
  uint32_t cmd = 0;  // 0=noop, 1=forward_step, 2=dspark_draft, 3=reset_slot, 4=shutdown, 5=rollback+emit, 6=empty_batch, 7=scheduled forward
  uint32_t num_rows = 0;
  uint32_t num_rollbacks = 0;
  uint32_t reset_slot_id = 0;
  uint32_t flags = 0;  // cmd==1: bit0=gather_full_logits; cmd==3: int32_t slot_id; cmd==5: n_emitted tokens
  int32_t tokens[kMaxVerifyRows]{};
  uint32_t slot_ids[kMaxVerifyRows]{};
  uint32_t seq_positions[kMaxVerifyRows]{};
  uint32_t rollback_slot_ids[kMaxBatchSlots]{};
  uint32_t rollback_seq_lens[kMaxBatchSlots]{};
  // DSpark batched draft payload (cmd == 2)
  uint32_t draft_num_slots = 0;
  uint32_t draft_proposal_len = 4;
  uint32_t draft_slot_ids[kMaxBatchSlots]{};
  int32_t draft_anchors[kMaxBatchSlots]{};
  uint32_t draft_ctx_counts[kMaxBatchSlots]{};
  // cmd 7 only. Bit i selects input row i for the LM head. flags bit 0 selects top-K.
  uint64_t logit_mask = 0;
};

static_assert(sizeof(StepControlPacket) == 704);
static_assert(kMaxVerifyRows <= 64);

inline uint64_t slot_logit_mask(uint32_t offset, uint32_t count, bool decoding,
                                bool finishes_prompt) {
  if (!count || (!decoding && !finishes_prompt)) return 0;
  if (!decoding) return uint64_t{1} << (offset + count - 1);
  return (~uint64_t{0} >> (64 - count)) << offset;
}

// A chunk may close a previous pair and write 20 new even positions
// before the previous pair is read. Keep all of them distinct.
inline constexpr uint32_t kPendingPairs = 32;
static_assert(kPendingPairs > (kMaxVerifyRows + 1) / 2);
static_assert((kPendingPairs & (kPendingPairs - 1)) == 0);

inline constexpr uint32_t kRowLocalExperts = 1u << 8;

// All ranks derive the same dispatch from the scheduled row mask and slots.
// The Metal router has eight SIMD groups, one per row in this mode.
inline bool row_local_verify(uint32_t n, uint32_t scored, const uint32_t* slots) {
  if (n < 2 || n > 8 || scored != n) return false;
  for (uint32_t i = 1; i < n; ++i)
    if (slots[i] != slots[0]) return false;
  return true;
}

// Dense GPU output index -> original scheduler row. Verification needs every proposal.
struct LogitRows {
  uint32_t ids[kMaxVerifyRows];
  uint32_t count = 0;
  explicit LogitRows(uint32_t rows, uint64_t mask = ~uint64_t{0}) {
    for (uint32_t i = 0; i < rows; ++i)
      if ((mask >> i) & 1u) ids[count++] = i;
  }
};

// Exact YaRN & Plain RoPE inverse frequency table matching model.py::rope_periods() bit-for-bit!
// out_inv_freq has size rope_dim / 2 (32 floats for qk_rope_head_dim = 64).
inline void compute_rope_inv_freq(
    uint32_t rope_dim,
    float base_theta,
    bool use_yarn,
    float* out_inv_freq,
    float factor = kYarnFactor,
    float beta_fast = kYarnBetaFast,
    float beta_slow = kYarnBetaSlow,
    uint32_t orig_max_pos = kOrigMaxPositionEmbeddings) noexcept {
  const uint32_t half = rope_dim >> 1;
  const double log_base = std::log(static_cast<double>(base_theta));
  auto corrected_dim = [&](double rotations) -> double {
    return (static_cast<double>(rope_dim) *
            std::log(static_cast<double>(orig_max_pos) / (rotations * 2.0 * 3.14159265358979323846))) /
           (2.0 * log_base);
  };
  const double low = use_yarn ? std::max(std::floor(corrected_dim(beta_fast)), 0.0) : 0.0;
  const double high = use_yarn ? std::min(std::ceil(corrected_dim(beta_slow)), static_cast<double>(rope_dim - 1u)) : 1.0;
  const double denom = std::max(high - low, 1e-3);

  for (uint32_t i = 0; i < half; ++i) {
    const double base_freq = 1.0 / std::pow(static_cast<double>(base_theta), (2.0 * static_cast<double>(i)) / static_cast<double>(rope_dim));
    if (!use_yarn) {
      out_inv_freq[i] = static_cast<float>(base_freq);
    } else {
      const double ramp = std::clamp((static_cast<double>(i) - low) / denom, 0.0, 1.0);
      const double smooth = 1.0 - ramp;
      out_inv_freq[i] = static_cast<float>((base_freq / static_cast<double>(factor)) * (1.0 - smooth) + base_freq * smooth);
    }
  }
}

}  // namespace dsv41
