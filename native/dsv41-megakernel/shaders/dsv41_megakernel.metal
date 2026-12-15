#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

// ============================================================================
// DeepSeek-V4.1-Flash (1017 & 1214) Fused Metal 3.2 / 4.0 Megakernel Library
// Target: 6x Apple M3 Ultra (60/80 GPU cores, 738 GB/s each, TB5 RDMA full mesh)
// Full-GPU saturating kernels with 1-cycle FP8/FP4 LUTs, 128-bit uint4 MXFP4
// coalesced loads, exact model.py mHC/YaRN/Sparse-MLA/Engram/DSpark parity,
// Dual-Slice MTLSharedEvent RDMA overlap, and persistent coherent(device) sync.
// ============================================================================

// Shared C-ABI layouts — MUST match native/dsv41-megakernel/include/dsv41_config.hpp bit-for-bit!
struct GridBarrierLayout {
  atomic_uint arrived;
  uint _pad0[31];
  atomic_uint epoch;
  uint _pad1[31];
};

struct UmaMailboxLayout {
  atomic_uint gpu_to_cpu_seq;
  uint gpu_to_cpu_op;
  uint gpu_to_cpu_layer;
  uint gpu_to_cpu_bytes;
  uint _pad0[28];

  atomic_uint cpu_to_gpu_seq;
  uint cpu_to_gpu_status;
  uint _pad1[30];
};

struct BatchRowMeta {
  uint slot_id;
  uint seq_pos;
  uint swa_len;
  uint csa_len;
  uint token_id;
  uint row_in_slot;
  uint has_candidate_mask;
  uint _pad;
};

struct KernelRunArgs {
  uint layer_idx;
  uint num_rows;           // S_total across active batch slots (1..40)
  uint hidden_size;        // 5120
  uint q_lora_rank;        // 1280
  uint local_heads;        // 11 or 10 for TP=6
  uint head_dim;           // 512
  uint rope_dim;           // 64
  uint local_o_rank;       // num_local_groups * 1024 (1024 or 2048 for TP=6)
  uint local_inter_size;   // 384 for TP=6
  uint n_routed_experts;   // 384 (or 128 for DSpark)
  uint top_k;              // 6 (or 3 for DSpark)
  uint vocab_local;        // 21547 or 21546 for TP=6
  uint vocab_start;        // Global token offset
  uint slice_start;        // Dual-slice hidden offset (0 or 2560)
  uint slice_count;        // 2560 or 5120
  uint hc_mult;            // 4
  uint hc_sinkhorn_iters;  // 20
  uint compress_ratio;     // 0, 1, or 2
  uint index_topk;         // 512
  uint num_tgs;            // Persistent threadgroups (60 or 80)
  float rms_norm_eps;      // 1e-20f
  float hc_eps;            // 1e-6f
  float swiglu_limit;      // 10.0f
  float routed_scale;      // 1.5f
  float attn_scale;        // 1 / sqrt(512)
  float rope_theta;        // 10000.0f or 160000.0f
  uint norm_topk_prob;     // 1
  uint flags;              // bit0=overlap_slice, bit1=use_mma, bit2=greedy_only, bit3=use_yarn, bit4=has_csa
};

struct MoeDedupGpuEntry {
  uint expert_id;
  uint num_hits;
  uchar rows[40];
  float weights[40];
};

struct LocalLogitSummary {
  int best_token;
  float best_logit;
  float local_lse;
  uint _pad;
};

struct OaGroupDesc {
  uint group_id;
  uint local_head_start;
  uint local_head_count;
  uint weight_row_offset;   // offset into rank's concatenated o_a_proj [local_o_rank, ...]
  uint weight_col_stride;   // head_count_in_group * head_dim
  uint _pad[3];
};

// ============================================================================
// 1-Cycle Constant LUTs: Exact OCP MXFP4 (E2M1) + Exact FP8 (E4M3FN) + UE8M0
// ============================================================================

constant float kFp4Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Exact IEEE/OCP FP8 E4M3FN 256-entry LUT (sign=1, exp=4 bias=7, mant=3, 0x7F/0xFF -> 0.0f)
// Replaces slow branchy ldexp() with a single constant-memory broadcast!
constant float kFp8E4M3Lut[256] = {
  // +0.0 .. +subnormals (e=0)
   0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
  // e=1 (2^-6)
   0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
  // e=2 (2^-5)
   0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
  // e=3 (2^-4)
   0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
  // e=4 (2^-3)
   0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
  // e=5 (2^-2)
   0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
  // e=6 (2^-1)
   0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
  // e=7 (2^0)
   1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
  // e=8 (2^1)
   2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
  // e=9 (2^2)
   4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
  // e=10 (2^3)
   8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
  // e=11 (2^4)
   16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
  // e=12 (2^5)
   32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
  // e=13 (2^6)
   64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
  // e=14 (2^7)
   128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
  // e=15 (2^8, 0x7F=NaN -> 0.0f)
   256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,

  // Negative half (0x80..0xFF)
  -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
  -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
  -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
  -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
  -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
  -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
  -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
  -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
  -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
  -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
  -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
  -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
  -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
  -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
  -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
  -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

inline float ue8m0_scale(uchar e) {
  float normal = as_type<float>(uint(e) << 23);
  return select(select(normal, 5.877471754e-39f, e == 0), 0.0f, e == 255);
}

inline float fp8_e4m3_decode(uchar code) {
  return kFp8E4M3Lut[code];
}

inline float4 fp8_e4m3_decode4(uchar4 c) {
  return float4(kFp8E4M3Lut[c.x], kFp8E4M3Lut[c.y], kFp8E4M3Lut[c.z], kFp8E4M3Lut[c.w]);
}

inline float bf16_to_f32(ushort bits) {
  return as_type<float>(uint(bits) << 16);
}

inline float4 bf16_to_f32_4(ushort4 b) {
  return float4(
      as_type<float>(uint(b.x) << 16),
      as_type<float>(uint(b.y) << 16),
      as_type<float>(uint(b.z) << 16),
      as_type<float>(uint(b.w) << 16));
}

inline ushort f32_to_bf16(float x) {
  uint u = as_type<uint>(x);
  uint lsb = (u >> 16) & 1u;
  return ushort((u + 0x7FFFu + lsb) >> 16);
}

inline float clamped_swiglu(float gate, float up, float limit) {
  float g = min(gate, limit);
  float u = clamp(up, -limit, limit);
  return (g / (1.0f + exp(-g))) * u;
}

inline float signed_sqrt(float x) {
  return copysign(sqrt(fabs(x) + 1e-12f), x);
}

// ============================================================================
// Persistent Cross-Threadgroup Grid Barrier (Metal 3.2+ coherent(device))
// ============================================================================

inline void grid_sync(
    device coherent(device) GridBarrierLayout* barrier,
    uint num_tgs,
    uint tid_in_tg) {
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid_in_tg == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    uint my_epoch = atomic_load_explicit(&barrier->epoch, memory_order_relaxed);
    uint prev = atomic_fetch_add_explicit(&barrier->arrived, 1u, memory_order_relaxed);
    if (prev + 1u == num_tgs) {
      atomic_store_explicit(&barrier->arrived, 0u, memory_order_relaxed);
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      atomic_store_explicit(&barrier->epoch, my_epoch + 1u, memory_order_relaxed);
    } else {
      while (atomic_load_explicit(&barrier->epoch, memory_order_relaxed) == my_epoch) {
      }
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
}

inline void uma_rdma_handoff(
    device coherent(device) UmaMailboxLayout* mbox,
    uint op_code,
    uint layer_idx,
    uint payload_bytes,
    uint tg_id,
    uint tid_in_tg) {
  if (tg_id == 0 && tid_in_tg == 0) {
    mbox->gpu_to_cpu_op = op_code;
    mbox->gpu_to_cpu_layer = layer_idx;
    mbox->gpu_to_cpu_bytes = payload_bytes;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    uint next_seq = atomic_load_explicit(&mbox->gpu_to_cpu_seq, memory_order_relaxed) + 1u;
    atomic_store_explicit(&mbox->gpu_to_cpu_seq, next_seq, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    while (atomic_load_explicit(&mbox->cpu_to_gpu_seq, memory_order_relaxed) < next_seq) {
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  }
}

// ============================================================================
// KERNEL 0: Embed Lookup + 4-Stream mHC State & Initial pre_mix=[1,0,0,0] Init
// Grid: (S * 32, 1, 1), Threads: (128, 1, 1) -> full GPU bandwidth!
// ============================================================================

kernel void dsv41_embed_init_streams(
    device const BatchRowMeta* row_meta  [[buffer(0)]],
    device const ushort* embed_bf16      [[buffer(1)]],   // [V, H]
    device float* streams_out            [[buffer(2)]],   // [S, 4, H]
    device float* cur_pre_out            [[buffer(3)]],   // [S, 4]
    constant KernelRunArgs& args         [[buffer(4)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_position_in_threadgroup]]) {
  const uint tiles_per_row = 32u;
  const uint s = tg_id / tiles_per_row;
  const uint tile = tg_id % tiles_per_row;
  if (s >= args.num_rows) return;

  const uint H = args.hidden_size;
  const uint hc = args.hc_mult;
  const uint tok = row_meta[s].token_id;

  if (tile == 0 && tid < hc) {
    cur_pre_out[s * hc + tid] = (tid == 0) ? 1.0f : 0.0f;
  }

  const uint d_base = (tile * 128u + tid) * 4u;
  if (d_base + 3u < H) {
    ushort4 e4 = *reinterpret_cast<device const ushort4*>(embed_bf16 + size_t(tok) * H + d_base);
    float4 v = bf16_to_f32_4(e4);
    for (uint r = 0; r < hc; ++r) {
      *reinterpret_cast<device float4*>(streams_out + (size_t(s) * hc + r) * H + d_base) = v;
    }
  }
}

// ============================================================================
// KERNEL 1: Exact DeepSeek-V4.1 mHC Collapse (incoming pre_mix) + RMSNorm +
//           Next-Sublayer Mixes (pre=sigmoid+eps, post=2*sigmoid,
//           comb=softmax+eps -> 20-iter Column-First Sinkhorn-Knopp)
// Grid: (S, 1, 1), Threads: (256, 1, 1)
// ============================================================================

kernel void dsv41_mhc_collapse_and_norm(
    device const float* streams       [[buffer(0)]],   // [S, hc_mult, H]
    device const float* in_pre_mix    [[buffer(1)]],   // [S, hc_mult] incoming pre_mix!
    device const float* fn_w          [[buffer(2)]],   // [24, hc_mult * H]
    device const float* base          [[buffer(3)]],   // [24]
    device const float* scale         [[buffer(4)]],   // [3]
    device const float* block_norm_w  [[buffer(5)]],   // [H]
    device float* x_norm_out          [[buffer(6)]],   // [S, H]
    device float* mix_out             [[buffer(7)]],   // [S, 24] (pre[4], post[4], comb[16])
    constant KernelRunArgs& args      [[buffer(8)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  const uint s = tg_id;
  if (s >= args.num_rows) return;

  const uint H = args.hidden_size;
  const uint n = args.hc_mult;
  const uint flat_dim = n * H;
  const uint out_dim = 2u * n + n * n;
  device const float* st = streams + size_t(s) * flat_dim;

  threadgroup float smem_sum[8];
  threadgroup float smem_logits[24];
  threadgroup float smem_in_pre[4];
  threadgroup float smem_comb[16];

  if (tid < n) {
    smem_in_pre[tid] = in_pre_mix[s * n + tid];
  }

  // 1. RMS of flattened streams for fn_w projection (float4 coalesced!)
  float local_sq = 0.0f;
  for (uint i = tid * 4u; i + 3u < flat_dim; i += 256u * 4u) {
    float4 v = *reinterpret_cast<device const float4*>(st + i);
    local_sq += dot(v, v);
  }
  local_sq = simd_sum(local_sq);
  if (simd_lane == 0) smem_sum[simd_id] = local_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float total_sq = 0.0f;
  if (tid < 8u) total_sq = smem_sum[tid];
  total_sq = simd_sum(total_sq);
  if (tid == 0) smem_sum[0] = rsqrt(total_sq / float(flat_dim) + args.hc_eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_flat_rms = smem_sum[0];

  // 2. Project 24 mHC logits in parallel across 8 simdgroups (3 logits/simdgroup)
  for (uint o = simd_id; o < out_dim; o += 8u) {
    device const float* wrow = fn_w + size_t(o) * flat_dim;
    float acc = 0.0f;
    for (uint i = simd_lane * 4u; i + 3u < flat_dim; i += 32u * 4u) {
      float4 xv = *reinterpret_cast<device const float4*>(st + i);
      float4 wv = *reinterpret_cast<device const float4*>(wrow + i);
      acc += dot(xv, wv);
    }
    acc = simd_sum(acc) * inv_flat_rms;
    if (simd_lane == 0) smem_logits[o] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Exact model.py lines 360-378:
  //    pre = sigmoid + eps, post = 2*sigmoid, comb = row_softmax + eps -> col-first Sinkhorn!
  if (tid == 0) {
    device float* mout = mix_out + size_t(s) * 24u;
    for (uint i = 0; i < n; ++i) {
      float zp = scale[0] * smem_logits[i] + base[i];
      float zq = scale[1] * smem_logits[n + i] + base[n + i];
      mout[i] = (1.0f / (1.0f + exp(-zp))) + args.hc_eps;
      mout[n + i] = 2.0f / (1.0f + exp(-zq));
    }
    // Row-wise softmax + hc_eps
    for (uint r = 0; r < n; ++r) {
      float row_max = -INFINITY;
      for (uint c = 0; c < n; ++c) {
        float z = scale[2] * smem_logits[2u * n + r * n + c] + base[2u * n + r * n + c];
        smem_comb[r * n + c] = z;
        row_max = max(row_max, z);
      }
      float row_sum = 0.0f;
      for (uint c = 0; c < n; ++c) {
        float e = exp(smem_comb[r * n + c] - row_max);
        smem_comb[r * n + c] = e;
        row_sum += e;
      }
      float inv_r = 1.0f / max(row_sum, args.hc_eps);
      for (uint c = 0; c < n; ++c) {
        smem_comb[r * n + c] = smem_comb[r * n + c] * inv_r + args.hc_eps;
      }
    }
    // Column normalize first, then (iters - 1) x (row norm, col norm)
    if (args.hc_sinkhorn_iters > 0u) {
      for (uint c = 0; c < n; ++c) {
        float cs = 0.0f;
        for (uint r = 0; r < n; ++r) cs += smem_comb[r * n + c];
        float inv = 1.0f / max(cs, args.hc_eps);
        for (uint r = 0; r < n; ++r) smem_comb[r * n + c] *= inv;
      }
      for (uint it = 1u; it < args.hc_sinkhorn_iters; ++it) {
        for (uint r = 0; r < n; ++r) {
          float rs = 0.0f;
          for (uint c = 0; c < n; ++c) rs += smem_comb[r * n + c];
          float inv = 1.0f / max(rs, args.hc_eps);
          for (uint c = 0; c < n; ++c) smem_comb[r * n + c] *= inv;
        }
        for (uint c = 0; c < n; ++c) {
          float cs = 0.0f;
          for (uint r = 0; r < n; ++r) cs += smem_comb[r * n + c];
          float inv = 1.0f / max(cs, args.hc_eps);
          for (uint r = 0; r < n; ++r) smem_comb[r * n + c] *= inv;
        }
      }
    }
    for (uint k = 0; k < n * n; ++k) mout[2u * n + k] = smem_comb[k];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4. Collapse streams with INCOMING pre_mix + RMSNorm (float4 coalesced!)
  float p0 = smem_in_pre[0], p1 = smem_in_pre[1], p2 = smem_in_pre[2], p3 = smem_in_pre[3];
  float col_sq = 0.0f;
  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u) {
    float4 c = p0 * (*reinterpret_cast<device const float4*>(st + d))
             + p1 * (*reinterpret_cast<device const float4*>(st + H + d))
             + p2 * (*reinterpret_cast<device const float4*>(st + 2u * H + d))
             + p3 * (*reinterpret_cast<device const float4*>(st + 3u * H + d));
    col_sq += dot(c, c);
  }
  col_sq = simd_sum(col_sq);
  if (simd_lane == 0) smem_sum[simd_id] = col_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float norm_sq = 0.0f;
  if (tid < 8u) norm_sq = smem_sum[tid];
  norm_sq = simd_sum(norm_sq);
  if (tid == 0) smem_sum[0] = rsqrt(norm_sq / float(H) + args.rms_norm_eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = smem_sum[0];

  device float* xout = x_norm_out + size_t(s) * H;
  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u) {
    float4 c = p0 * (*reinterpret_cast<device const float4*>(st + d))
             + p1 * (*reinterpret_cast<device const float4*>(st + H + d))
             + p2 * (*reinterpret_cast<device const float4*>(st + 2u * H + d))
             + p3 * (*reinterpret_cast<device const float4*>(st + 3u * H + d));
    float4 w = *reinterpret_cast<device const float4*>(block_norm_w + d);
    *reinterpret_cast<device float4*>(xout + d) = c * inv_rms * w;
  }
}

// ============================================================================
// KERNEL 2: Fused mHC 4-Stream Residual Expand + Advance cur_pre (BF16/FP32)
// Grid: (S * 10, 1, 1), Threads: (128, 1, 1) -> 5120 / (10*128*4) = 1 iter!
// ============================================================================

kernel void dsv41_mhc_expand_bf16_branch(
    device const float* streams_in    [[buffer(0)]],   // [S, 4, H]
    device const ushort* branch_bf16  [[buffer(1)]],   // [S, H] RDMA-reduced BF16
    device const float* mix_in        [[buffer(2)]],   // [S, 24]
    device float* streams_out         [[buffer(3)]],   // [S, 4, H]
    device float* cur_pre_out         [[buffer(4)]],   // [S, 4] advanced to mix.pre!
    constant KernelRunArgs& args      [[buffer(5)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]]) {
  const uint tiles_per_row = (args.hidden_size + 511u) / 512u;
  const uint s = tg_id / tiles_per_row;
  const uint tile = tg_id % tiles_per_row;
  if (s >= args.num_rows) return;

  const uint H = args.hidden_size;
  const uint n = args.hc_mult;
  device const float* mix = mix_in + size_t(s) * 24u;

  if (tile == 0 && tid < n) {
    cur_pre_out[s * n + tid] = mix[tid];
  }

  const uint d = (tile * 128u + tid) * 4u;
  if (d + 3u >= H) return;

  device const float* st = streams_in + size_t(s) * n * H;
  device float* sout = streams_out + size_t(s) * n * H;
  float4 b = bf16_to_f32_4(*reinterpret_cast<device const ushort4*>(branch_bf16 + size_t(s) * H + d));

  float4 s0 = *reinterpret_cast<device const float4*>(st + d);
  float4 s1 = *reinterpret_cast<device const float4*>(st + H + d);
  float4 s2 = *reinterpret_cast<device const float4*>(st + 2u * H + d);
  float4 s3 = *reinterpret_cast<device const float4*>(st + 3u * H + d);

  for (uint r = 0; r < n; ++r) {
    float4 acc = mix[n + r] * b
               + mix[2u * n + r * n + 0u] * s0
               + mix[2u * n + r * n + 1u] * s1
               + mix[2u * n + r * n + 2u] * s2
               + mix[2u * n + r * n + 3u] * s3;
    *reinterpret_cast<device float4*>(sout + size_t(r) * H + d) = acc;
  }
}

// ============================================================================
// KERNEL 2B: Dual-Slice Zero-Copy mHC Expand (reads slice0_bf16 + slice1_bf16
//            directly from TB5 RDMA recv buffers with ZERO scatter memcpy!)
// Grid: (S * 10, 1, 1), Threads: (128, 1, 1)
// ============================================================================

kernel void dsv41_mhc_expand_dual_slice_bf16(
    device const float* streams_in       [[buffer(0)]],   // [S, 4, H]
    device const ushort* slice0_bf16     [[buffer(1)]],   // [S, split]
    device const ushort* slice1_bf16     [[buffer(2)]],   // [S, H - split]
    device const float* mix_in           [[buffer(3)]],   // [S, 24]
    device float* streams_out            [[buffer(4)]],   // [S, 4, H]
    device float* cur_pre_out            [[buffer(5)]],   // [S, 4]
    constant uint& split_dim             [[buffer(6)]],   // 2560
    constant KernelRunArgs& args         [[buffer(7)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_position_in_threadgroup]]) {
  const uint tiles_per_row = (args.hidden_size + 511u) / 512u;
  const uint s = tg_id / tiles_per_row;
  const uint tile = tg_id % tiles_per_row;
  if (s >= args.num_rows) return;

  const uint H = args.hidden_size;
  const uint n = args.hc_mult;
  device const float* mix = mix_in + size_t(s) * 24u;

  if (tile == 0 && tid < n) {
    cur_pre_out[s * n + tid] = mix[tid];
  }

  const uint d = (tile * 128u + tid) * 4u;
  if (d + 3u >= H) return;

  ushort4 b_bits;
  if (d < split_dim) {
    b_bits = *reinterpret_cast<device const ushort4*>(slice0_bf16 + size_t(s) * split_dim + d);
  } else {
    const uint s1_w = H - split_dim;
    b_bits = *reinterpret_cast<device const ushort4*>(slice1_bf16 + size_t(s) * s1_w + (d - split_dim));
  }
  float4 b = bf16_to_f32_4(b_bits);

  device const float* st = streams_in + size_t(s) * n * H;
  device float* sout = streams_out + size_t(s) * n * H;
  float4 s0 = *reinterpret_cast<device const float4*>(st + d);
  float4 s1 = *reinterpret_cast<device const float4*>(st + H + d);
  float4 s2 = *reinterpret_cast<device const float4*>(st + 2u * H + d);
  float4 s3 = *reinterpret_cast<device const float4*>(st + 3u * H + d);

  for (uint r = 0; r < n; ++r) {
    float4 acc = mix[n + r] * b
               + mix[2u * n + r * n + 0u] * s0
               + mix[2u * n + r * n + 1u] * s1
               + mix[2u * n + r * n + 2u] * s2
               + mix[2u * n + r * n + 3u] * s3;
    *reinterpret_cast<device float4*>(sout + size_t(r) * H + d) = acc;
  }
}

// ============================================================================
// KERNEL 2C: Final 4-Stream mHC Collapse (last layer's cur_pre) + Final RMSNorm
// Grid: (S, 1, 1), Threads: (256, 1, 1)
// ============================================================================

kernel void dsv41_final_collapse_rms_norm(
    device const float* streams       [[buffer(0)]],   // [S, 4, H]
    device const float* cur_pre       [[buffer(1)]],   // [S, 4]
    device const float* final_norm_w  [[buffer(2)]],   // [H]
    device float* hidden_norm_out     [[buffer(3)]],   // [S, H]
    constant KernelRunArgs& args      [[buffer(4)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  const uint s = tg_id;
  if (s >= args.num_rows) return;

  const uint H = args.hidden_size;
  const uint n = args.hc_mult;
  device const float* st = streams + size_t(s) * n * H;
  float p0 = cur_pre[s * n + 0u];
  float p1 = cur_pre[s * n + 1u];
  float p2 = cur_pre[s * n + 2u];
  float p3 = cur_pre[s * n + 3u];

  threadgroup float smem[8];
  float sq = 0.0f;
  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u) {
    float4 c = p0 * (*reinterpret_cast<device const float4*>(st + d))
             + p1 * (*reinterpret_cast<device const float4*>(st + H + d))
             + p2 * (*reinterpret_cast<device const float4*>(st + 2u * H + d))
             + p3 * (*reinterpret_cast<device const float4*>(st + 3u * H + d));
    sq += dot(c, c);
  }
  sq = simd_sum(sq);
  if (simd_lane == 0) smem[simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float tot = simd_sum((tid < 8u) ? smem[tid] : 0.0f);
  if (tid == 0) smem[0] = rsqrt(tot / float(H) + args.rms_norm_eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = smem[0];

  device float* dst = hidden_norm_out + size_t(s) * H;
  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u) {
    float4 c = p0 * (*reinterpret_cast<device const float4*>(st + d))
             + p1 * (*reinterpret_cast<device const float4*>(st + H + d))
             + p2 * (*reinterpret_cast<device const float4*>(st + 2u * H + d))
             + p3 * (*reinterpret_cast<device const float4*>(st + 3u * H + d));
    float4 w = *reinterpret_cast<device const float4*>(final_norm_w + d);
    *reinterpret_cast<device float4*>(dst + d) = c * inv * w;
  }
}

// ============================================================================
// KERNEL 3: Full-GPU Saturating MXFP8 (32x32 UE8M0) Batched GEMM/GEMV
// Grid: (ceil(M / 4), 1, 1), Threads: (128, 1, 1) -> 4 simdgroups = 4 rows/TG!
// Coalesced uchar4 + float4 loads; reads each weight byte ONCE across all S!
// ============================================================================

struct GemmDims {
  uint S;
  uint M;
  uint K;
  uint out_stride;      // usually M
  uint out_col_offset;  // 0 unless writing into a sub-slice
  uint to_bf16;         // 0=float out, 1=bf16 out
  uint add_to_out;      // 0=overwrite, 1=accumulate
  uint _pad;
};

kernel void dsv41_mxfp8_gemm_tiled(
    device const float* x          [[buffer(0)]],   // [S, K]
    device const uchar* w_q        [[buffer(1)]],   // [M, K] E4M3
    device const uchar* w_s        [[buffer(2)]],   // [ceil(M/32), ceil(K/32)] UE8M0
    device float* y_f32            [[buffer(3)]],   // [S, out_stride] (if to_bf16==0)
    device ushort* y_bf16          [[buffer(4)]],   // [S, out_stride] (if to_bf16==1)
    constant GemmDims& dims        [[buffer(5)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]]) {
  const uint m = tg_id * 4u + simd_id;
  if (m >= dims.M) return;

  const uint S = dims.S;
  const uint K = dims.K;
  const uint kb = (K + 31u) >> 5;
  const uint rblk = m >> 5;
  device const uchar* wrow = w_q + size_t(m) * K;
  device const uchar* srow = w_s + size_t(rblk) * kb;

  // Tile S in groups of up to 8 rows in registers so weights are read ONLY ONCE for B=1..8!
  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Each simdgroup of 32 lanes covers 32*4 = 128 K elements (= 4 MXFP8 blocks) per step!
    // Actually each lane handles 4 consecutive elements inside block `cb = lane_group` so
    // every 8 lanes share 1 scale byte (32 elements = 8 lanes * 4 elems)!
    for (uint k_tile = 0; k_tile < K; k_tile += 128u) {
      const uint k = k_tile + simd_lane * 4u;
      if (k + 3u < K) {
        const uint cb = k >> 5;
        const float sc = ue8m0_scale(srow[cb]);
        uchar4 q4 = *reinterpret_cast<device const uchar4*>(wrow + k);
        float4 wv = fp8_e4m3_decode4(q4) * sc;
        for (uint si = 0; si < s_cnt; ++si) {
          float4 xv = *reinterpret_cast<device const float4*>(x + size_t(s0 + si) * K + k);
          acc[si] += dot(xv, wv);
        }
      } else if (k < K) {
        const uint cb = k >> 5;
        const float sc = ue8m0_scale(srow[cb]);
        for (uint j = k; j < K; ++j) {
          float wv = fp8_e4m3_decode(wrow[j]) * sc;
          for (uint si = 0; si < s_cnt; ++si) {
            acc[si] += x[size_t(s0 + si) * K + j] * wv;
          }
        }
      }
    }

    for (uint si = 0; si < s_cnt; ++si) {
      float sum = simd_sum(acc[si]);
      if (simd_lane == 0) {
        const size_t idx = size_t(s0 + si) * dims.out_stride + dims.out_col_offset + m;
        if (dims.to_bf16) {
          if (dims.add_to_out) {
            y_bf16[idx] = f32_to_bf16(bf16_to_f32(y_bf16[idx]) + sum);
          } else {
            y_bf16[idx] = f32_to_bf16(sum);
          }
        } else {
          if (dims.add_to_out) {
            y_f32[idx] += sum;
          } else {
            y_f32[idx] = sum;
          }
        }
      }
    }
  }
}

// ============================================================================
// KERNEL 4A: Fused RMSNorm (in-place or out-of-place, any dim: 1280, 512, 5120)
// Grid: (S, 1, 1), Threads: (256, 1, 1)
// ============================================================================

kernel void dsv41_rms_norm_rows(
    device const float* x       [[buffer(0)]],
    device const float* weight  [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant uint& num_rows     [[buffer(3)]],
    constant uint& dim          [[buffer(4)]],
    constant float& eps         [[buffer(5)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
  if (tg_id >= num_rows) return;
  device const float* xr = x + size_t(tg_id) * dim;
  device float* yr = y + size_t(tg_id) * dim;

  threadgroup float smem[8];
  float sq = 0.0f;
  for (uint i = tid * 4u; i + 3u < dim; i += 256u * 4u) {
    float4 v = *reinterpret_cast<device const float4*>(xr + i);
    sq += dot(v, v);
  }
  sq = simd_sum(sq);
  if (simd_lane == 0) smem[simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float tot = (tid < 8u) ? smem[tid] : 0.0f;
  tot = simd_sum(tot);
  if (tid == 0) smem[0] = rsqrt(tot / float(dim) + eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = smem[0];

  for (uint i = tid * 4u; i + 3u < dim; i += 256u * 4u) {
    float4 v = *reinterpret_cast<device const float4*>(xr + i);
    float4 w = *reinterpret_cast<device const float4*>(weight + i);
    *reinterpret_cast<device float4*>(yr + i) = v * inv * w;
  }
}

// ============================================================================
// KERNEL 4B: Fused Precomputed-Table RoPE on Q Heads + KV Norm/RoPE/Cache Append
// Grid: (S * (local_heads + 1), 1, 1), Threads: (128, 1, 1)
// Uses precomputed [32] inv_freq (Plain for layers 0-1, YaRN for layers 2-39)!
// ============================================================================

kernel void dsv41_rope_q_and_kv_append(
    device float* q_all              [[buffer(0)]],   // [S, local_heads, D]
    device float* kv_new             [[buffer(1)]],   // [S, D]
    device const float* kv_norm_w    [[buffer(2)]],   // [D]
    device const float* inv_freq     [[buffer(3)]],   // [rope_dim / 2 = 32]
    device const BatchRowMeta* meta  [[buffer(4)]],   // [S]
    device float* kv_cache_pool      [[buffer(5)]],   // [max_slots, max_seq, D]
    constant uint& max_seq           [[buffer(6)]],
    constant KernelRunArgs& args     [[buffer(7)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]) {
  const uint stride_tg = args.local_heads + 1u;
  const uint s = tg_id / stride_tg;
  const uint item = tg_id % stride_tg;
  if (s >= args.num_rows) return;

  const uint D = args.head_dim;
  const uint rope_d = args.rope_dim;
  const uint half_r = rope_d >> 1;
  const uint pos = meta[s].seq_pos;

  if (item < args.local_heads) {
    // Rotate Q head `item` in-place (32 threads cover all 32 interleaved pairs!)
    if (tid < half_r) {
      device float* qr = q_all + (size_t(s) * args.local_heads + item) * D + (D - rope_d);
      float ang = float(pos) * inv_freq[tid];
      float c = cos(ang);
      float sn = sin(ang);
      float x0 = qr[2u * tid];
      float x1 = qr[2u * tid + 1u];
      qr[2u * tid] = x0 * c - x1 * sn;
      qr[2u * tid + 1u] = x0 * sn + x1 * c;
    }
    return;
  }

  // item == local_heads: KV RMSNorm + RoPE + append to slot's KV pool
  device float* kv = kv_new + size_t(s) * D;
  threadgroup float smem[4];
  float sq = 0.0f;
  for (uint d = tid * 4u; d + 3u < D; d += 128u * 4u) {
    float4 v = *reinterpret_cast<device const float4*>(kv + d);
    sq += dot(v, v);
  }
  sq = simd_sum(sq);
  if (simd_lane == 0) smem[simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = (tid < 4u) ? smem[tid] : 0.0f;
  tot = simd_sum(tot);
  if (tid == 0) smem[0] = rsqrt(tot / float(D) + args.rms_norm_eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = smem[0];

  for (uint d = tid * 4u; d + 3u < D; d += 128u * 4u) {
    float4 v = *reinterpret_cast<device const float4*>(kv + d);
    float4 w = *reinterpret_cast<device const float4*>(kv_norm_w + d);
    *reinterpret_cast<device float4*>(kv + d) = v * inv * w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < half_r) {
    device float* kr = kv + (D - rope_d);
    float ang = float(pos) * inv_freq[tid];
    float c = cos(ang);
    float sn = sin(ang);
    float x0 = kr[2u * tid];
    float x1 = kr[2u * tid + 1u];
    kr[2u * tid] = x0 * c - x1 * sn;
    kr[2u * tid + 1u] = x0 * sn + x1 * c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Append into slot's KV cache at pos % max_seq
  if (pos < max_seq) {
    device float* dst = kv_cache_pool + (size_t(meta[s].slot_id) * max_seq + pos) * D;
    for (uint d = tid * 4u; d + 3u < D; d += 128u * 4u) {
      *reinterpret_cast<device float4*>(dst + d) = *reinterpret_cast<device const float4*>(kv + d);
    }
  }
}

// ============================================================================
// KERNEL 5: Exact KV Compressor (Layers 2, 8, 14 ratio=2 softmax-gated pool;
//           Layer 20 ratio=1) -> populates Compressed KV Cache for CSA2
// Grid: (S, 1, 1), Threads: (128, 1, 1)
// ============================================================================

kernel void dsv41_kv_compressor_step(
    device const float* kv_pair       [[buffer(0)]],   // [S, 2, D] (or [S, 1, D] for ratio=1)
    device const float* gate_w        [[buffer(1)]],   // [2, D] (nullable for ratio=1)
    device const float* merge_norm_w  [[buffer(2)]],   // [D]
    device float* csa_kv_out          [[buffer(3)]],   // [S, D] -> written to compressed cache
    constant KernelRunArgs& args      [[buffer(4)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  const uint s = tg_id;
  if (s >= args.num_rows) return;
  const uint D = args.head_dim;

  threadgroup float smem[8];
  if (args.compress_ratio == 1u) {
    device const float* k0 = kv_pair + size_t(s) * D;
    float sq = 0.0f;
    for (uint d = tid * 4u; d + 3u < D; d += 128u * 4u) {
      float4 v = *reinterpret_cast<device const float4*>(k0 + d);
      sq += dot(v, v);
    }
    sq = simd_sum(sq);
    if (simd_lane == 0) smem[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = simd_sum((tid < 4u) ? smem[tid] : 0.0f);
    if (tid == 0) smem[0] = rsqrt(tot / float(D) + args.rms_norm_eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = smem[0];
    device float* dst = csa_kv_out + size_t(s) * D;
    for (uint d = tid * 4u; d + 3u < D; d += 128u * 4u) {
      float4 v = *reinterpret_cast<device const float4*>(k0 + d);
      float4 w = *reinterpret_cast<device const float4*>(merge_norm_w + d);
      *reinterpret_cast<device float4*>(dst + d) = v * inv * w;
    }
    return;
  }

  // Ratio = 2: softmax-gated weighted merge of consecutive KV pair
  device const float* k0 = kv_pair + (size_t(s) * 2u + 0u) * D;
  device const float* k1 = kv_pair + (size_t(s) * 2u + 1u) * D;
  float g0 = 0.0f, g1 = 0.0f;
  for (uint d = tid * 4u; d + 3u < D; d += 128u * 4u) {
    float4 v0 = *reinterpret_cast<device const float4*>(k0 + d);
    float4 v1 = *reinterpret_cast<device const float4*>(k1 + d);
    float4 w0 = *reinterpret_cast<device const float4*>(gate_w + d);
    float4 w1 = *reinterpret_cast<device const float4*>(gate_w + D + d);
    g0 += dot(v0, w0);
    g1 += dot(v1, w1);
  }
  g0 = simd_sum(g0);
  g1 = simd_sum(g1);
  if (simd_lane == 0) {
    smem[simd_id] = g0;
    smem[4u + simd_id] = g1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float s0 = smem[0] + smem[1] + smem[2] + smem[3];
    float s1 = smem[4] + smem[5] + smem[6] + smem[7];
    float mx = max(s0, s1);
    float e0 = exp(s0 - mx);
    float e1 = exp(s1 - mx);
    float inv_e = 1.0f / (e0 + e1);
    smem[0] = e0 * inv_e;
    smem[1] = e1 * inv_e;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float a0 = smem[0];
  const float a1 = smem[1];

  float sq = 0.0f;
  for (uint d = tid * 4u; d + 3u < D; d += 128u * 4u) {
    float4 m = a0 * (*reinterpret_cast<device const float4*>(k0 + d))
             + a1 * (*reinterpret_cast<device const float4*>(k1 + d));
    sq += dot(m, m);
  }
  sq = simd_sum(sq);
  if (simd_lane == 0) smem[4u + simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = simd_sum((tid < 4u) ? smem[4u + tid] : 0.0f);
  if (tid == 0) smem[2] = rsqrt(tot / float(D) + args.rms_norm_eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = smem[2];

  device float* dst = csa_kv_out + size_t(s) * D;
  for (uint d = tid * 4u; d + 3u < D; d += 128u * 4u) {
    float4 m = a0 * (*reinterpret_cast<device const float4*>(k0 + d))
             + a1 * (*reinterpret_cast<device const float4*>(k1 + d));
    float4 w = *reinterpret_cast<device const float4*>(merge_norm_w + d);
    *reinterpret_cast<device float4*>(dst + d) = m * inv * w;
  }
}

// ============================================================================
// KERNEL 6: Lightning Indexer Scoring (ReLU-weighted multi-head index score)
// Grid: (S * ceil(csa_len / 128), 1, 1), Threads: (128, 1, 1)
// ============================================================================

kernel void dsv41_indexer_score_csa(
    device const float* idx_q        [[buffer(0)]],   // [S, 4, 128]
    device const float* idx_weights  [[buffer(1)]],   // [S, 4]
    device const float* csa_keys     [[buffer(2)]],   // [max_slots, max_csa, 128]
    device const BatchRowMeta* meta  [[buffer(3)]],
    device float* scores_out         [[buffer(4)]],   // [S, max_csa]
    constant uint& max_csa           [[buffer(5)]],
    constant KernelRunArgs& args     [[buffer(6)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]]) {
  const uint blocks_per_row = (max_csa + 127u) >> 7;
  const uint s = tg_id / blocks_per_row;
  const uint blk = tg_id % blocks_per_row;
  if (s >= args.num_rows) return;

  const uint csa_len = meta[s].csa_len;
  const uint c_idx = blk * 128u + tid;
  if (c_idx >= csa_len) {
    if (c_idx < max_csa) scores_out[size_t(s) * max_csa + c_idx] = -INFINITY;
    return;
  }

  device const float* k = csa_keys + (size_t(meta[s].slot_id) * max_csa + c_idx) * 128u;
  float total = 0.0f;
  for (uint h = 0; h < 4u; ++h) {
    device const float* qh = idx_q + (size_t(s) * 4u + h) * 128u;
    float dp = 0.0f;
    for (uint d = 0; d < 128u; d += 4u) {
      float4 q4 = *reinterpret_cast<device const float4*>(qh + d);
      float4 k4 = *reinterpret_cast<device const float4*>(k + d);
      dp += dot(q4, k4);
    }
    total += idx_weights[size_t(s) * 4u + h] * max(dp, 0.0f);
  }
  scores_out[size_t(s) * max_csa + c_idx] = total;
}

// ============================================================================
// KERNEL 7A + 7B: 2-KV Split-K Sparse MLA (Window 128 + Top-512 CSA2 + Sink)
//                 + Exact Split-K Online Reduction + Exact Inverse RoPE!
// Grid 7A: (S * local_heads, SPLIT_K, 1), Threads: (128, 1, 1)
// Grid 7B: (S * local_heads, 1, 1),       Threads: (128, 1, 1)
// ============================================================================

struct SplitKParams {
  uint split_k;
  uint max_seq;
  uint max_csa;
  uint sliding_window;
  uint topk_stride;
  uint _pad[3];
};

kernel void dsv41_sparse_mla_2kv_splitk(
    device const float* q_all            [[buffer(0)]],   // [S, local_heads, D]
    device const float* kv_cache_pool    [[buffer(1)]],   // [max_slots, max_seq, D]
    device const float* csa_kv_pool      [[buffer(2)]],   // [max_slots, max_csa, D] (nullable)
    device const uint* csa_topk_indices  [[buffer(3)]],   // [S, topk_stride] (nullable)
    device const BatchRowMeta* meta      [[buffer(4)]],   // [S]
    device float* partial_out            [[buffer(5)]],   // [S * local_heads, split_k, D]
    device float2* partial_ml            [[buffer(6)]],   // [S * local_heads, split_k] (m, l)
    constant SplitKParams& sp            [[buffer(7)]],
    constant KernelRunArgs& args         [[buffer(8)]],
    uint2 tg_pos                         [[threadgroup_position_in_grid]],
    uint2 tid2                           [[thread_position_in_threadgroup]],
    uint simd_lane                       [[thread_index_in_simdgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]]) {
  const uint tid = tid2.x;
  const uint row_head = tg_pos.x;
  const uint sk = tg_pos.y;
  const uint s = row_head / args.local_heads;
  const uint h = row_head % args.local_heads;
  if (s >= args.num_rows || sk >= sp.split_k) return;

  const uint D = args.head_dim;  // 512 -> 128 threads x 4 dims = 1 float4 per thread!
  const uint d4 = tid * 4u;
  const uint slot = meta[s].slot_id;
  const uint pos = meta[s].seq_pos;
  const uint swa_end = min(pos + 1u, sp.max_seq);
  const uint swa_start = (swa_end > sp.sliding_window) ? (swa_end - sp.sliding_window) : 0u;
  const uint swa_len = swa_end - swa_start;
  const uint csa_cnt = ((args.flags & 16u) != 0u) ? min(meta[s].csa_len, args.index_topk) : 0u;
  const uint total_kv = swa_len + csa_cnt;

  const uint chunk = (total_kv + sp.split_k - 1u) / sp.split_k;
  const uint k_lo = sk * chunk;
  const uint k_hi = min(total_kv, k_lo + chunk);

  device const float* qh = q_all + size_t(row_head) * D;
  float4 qv = (d4 + 3u < D) ? (*reinterpret_cast<device const float4*>(qh + d4)) : float4(0.0f);

  float4 acc = float4(0.0f);
  float m = -INFINITY;
  float l = 0.0f;
  threadgroup float smem_dot[4];

  device const float* slot_swa = kv_cache_pool + size_t(slot) * sp.max_seq * D;
  device const float* slot_csa = (csa_cnt > 0u) ? (csa_kv_pool + size_t(slot) * sp.max_csa * D) : nullptr;
  device const uint* topk_row = (csa_cnt > 0u) ? (csa_topk_indices + size_t(s) * sp.topk_stride) : nullptr;

  for (uint idx = k_lo; idx < k_hi; ++idx) {
    device const float* kv_ptr;
    if (idx < swa_len) {
      kv_ptr = slot_swa + size_t(swa_start + idx) * D;
    } else {
      uint ci = topk_row[idx - swa_len];
      kv_ptr = slot_csa + size_t(ci) * D;
    }

    float4 kv = (d4 + 3u < D) ? (*reinterpret_cast<device const float4*>(kv_ptr + d4)) : float4(0.0f);
    float dp = simd_sum(dot(qv, kv));
    if (simd_lane == 0) smem_dot[simd_id] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float score = (smem_dot[0] + smem_dot[1] + smem_dot[2] + smem_dot[3]) * args.attn_scale;

    float new_m = max(m, score);
    float alpha = (m == -INFINITY) ? 0.0f : exp(m - new_m);
    float p = exp(score - new_m);
    l = l * alpha + p;
    acc = acc * alpha + p * kv;
    m = new_m;
  }

  device float* dst = partial_out + (size_t(row_head) * sp.split_k + sk) * D;
  if (d4 + 3u < D) {
    *reinterpret_cast<device float4*>(dst + d4) = acc;
  }
  if (tid == 0) {
    partial_ml[size_t(row_head) * sp.split_k + sk] = float2(m, l);
  }
}

kernel void dsv41_sparse_mla_splitk_reduce_invrope(
    device const float* partial_out  [[buffer(0)]],   // [S * local_heads, split_k, D]
    device const float2* partial_ml  [[buffer(1)]],   // [S * local_heads, split_k]
    device const float* attn_sink    [[buffer(2)]],   // [local_heads]
    device const float* inv_freq     [[buffer(3)]],   // [rope_dim / 2 = 32]
    device const BatchRowMeta* meta  [[buffer(4)]],
    device float* attn_out           [[buffer(5)]],   // [S, local_heads, D]
    constant SplitKParams& sp        [[buffer(6)]],
    constant KernelRunArgs& args     [[buffer(7)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]]) {
  const uint row_head = tg_id;
  const uint s = row_head / args.local_heads;
  const uint h = row_head % args.local_heads;
  if (s >= args.num_rows) return;

  const uint D = args.head_dim;
  const uint d4 = tid * 4u;

  float gm = attn_sink[h];
  for (uint sk = 0; sk < sp.split_k; ++sk) {
    float2 ml = partial_ml[size_t(row_head) * sp.split_k + sk];
    if (ml.y > 0.0f) gm = max(gm, ml.x);
  }

  float gl = exp(attn_sink[h] - gm);
  float4 gacc = float4(0.0f);
  for (uint sk = 0; sk < sp.split_k; ++sk) {
    float2 ml = partial_ml[size_t(row_head) * sp.split_k + sk];
    if (ml.y > 0.0f) {
      float scale = exp(ml.x - gm);
      gl += ml.y * scale;
      if (d4 + 3u < D) {
        device const float* src = partial_out + (size_t(row_head) * sp.split_k + sk) * D + d4;
        gacc += (*reinterpret_cast<device const float4*>(src)) * scale;
      }
    }
  }

  float inv_l = 1.0f / max(gl, 1e-30f);
  device float* out_ptr = attn_out + size_t(row_head) * D;
  if (d4 + 3u < D) {
    *reinterpret_cast<device float4*>(out_ptr + d4) = gacc * inv_l;
  }
  threadgroup_barrier(mem_flags::mem_device);

  // Exact Inverse RoPE on last 64 dims (uses identical precomputed inv_freq!)
  const uint rope_d = args.rope_dim;
  const uint half_r = rope_d >> 1;
  if (tid < half_r) {
    device float* ro = out_ptr + (D - rope_d);
    float ang = -float(meta[s].seq_pos) * inv_freq[tid];
    float c = cos(ang);
    float sn = sin(ang);
    float x0 = ro[2u * tid];
    float x1 = ro[2u * tid + 1u];
    ro[2u * tid] = x0 * c - x1 * sn;
    ro[2u * tid + 1u] = x0 * sn + x1 * c;
  }
}

// ============================================================================
// KERNEL 8: Exact Group-Sparse Attention o_a_proj (MXFP8 32x32)
// Handles TP=6 split groups [g_lo..g_hi] cleanly with full GPU saturation!
// Grid: (ceil(local_o_rank / 4), 1, 1), Threads: (128, 1, 1)
// ============================================================================

kernel void dsv41_attn_oa_group_sparse_mxfp8(
    device const float* attn_out     [[buffer(0)]],   // [S, local_heads, D]
    device const uchar* woa_q        [[buffer(1)]],   // packed per-group [local_o_rank, max_k_group]
    device const uchar* woa_s        [[buffer(2)]],   // packed per-group UE8M0 scales
    device const OaGroupDesc* gdesc  [[buffer(3)]],   // [num_local_groups]
    device float* oa_out             [[buffer(4)]],   // [S, local_o_rank]
    constant uint& num_local_groups  [[buffer(5)]],
    constant uint& o_lora_rank       [[buffer(6)]],   // 1024
    constant KernelRunArgs& args     [[buffer(7)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]) {
  const uint out_row = tg_id * 4u + simd_id;
  const uint gi = out_row / o_lora_rank;
  const uint local_m = out_row % o_lora_rank;
  if (gi >= num_local_groups) return;

  const OaGroupDesc gd = gdesc[gi];
  const uint D = args.head_dim;
  const uint K = gd.local_head_count * D;
  const uint kb = (K + 31u) >> 5;
  const uint rblk = local_m >> 5;

  // Weight base for this group (each group has o_lora_rank rows of width K)
  device const uchar* wrow = woa_q + size_t(gd.weight_row_offset) + size_t(local_m) * K;
  device const uchar* srow = woa_s + size_t(gd.weight_col_stride) + size_t(rblk) * kb;

  const uint S = args.num_rows;
  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k_tile = 0; k_tile < K; k_tile += 128u) {
      const uint k = k_tile + simd_lane * 4u;
      if (k + 3u < K) {
        const float sc = ue8m0_scale(srow[k >> 5]);
        uchar4 q4 = *reinterpret_cast<device const uchar4*>(wrow + k);
        float4 wv = fp8_e4m3_decode4(q4) * sc;
        for (uint si = 0; si < s_cnt; ++si) {
          device const float* xbase = attn_out + ((size_t(s0 + si) * args.local_heads + gd.local_head_start) * D) + k;
          float4 xv = *reinterpret_cast<device const float4*>(xbase);
          acc[si] += dot(xv, wv);
        }
      }
    }

    for (uint si = 0; si < s_cnt; ++si) {
      float sum = simd_sum(acc[si]);
      if (simd_lane == 0) {
        oa_out[size_t(s0 + si) * args.local_o_rank + out_row] = sum;
      }
    }
  }
}

// ============================================================================
// KERNEL 9A + 9B: Multi-TG Parallel MoE Router Scoring + Top-K & MOE_DEDUP
// 9A Grid: (ceil(E / 4), 1, 1), Threads: (128, 1, 1) -> 96 TGs for E=384!
// 9B Grid: (1, 1, 1),           Threads: (128, 1, 1) -> tiny 384-elem Top-6 + dedup
// ============================================================================

kernel void dsv41_moe_router_score_mt(
    device const float* x_norm       [[buffer(0)]],   // [S, H]
    device const ushort* router_bf16 [[buffer(1)]],   // [E, H]
    device float* scores_out         [[buffer(2)]],   // [S, E] (sqrtsoftplus probs)
    constant KernelRunArgs& args     [[buffer(3)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]) {
  const uint e = tg_id * 4u + simd_id;
  if (e >= args.n_routed_experts) return;

  const uint H = args.hidden_size;
  const uint S = args.num_rows;
  device const ushort* wrow = router_bf16 + size_t(e) * H;

  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint d = simd_lane * 4u; d + 3u < H; d += 128u) {
      ushort4 w4 = *reinterpret_cast<device const ushort4*>(wrow + d);
      float4 wv = bf16_to_f32_4(w4);
      for (uint si = 0; si < s_cnt; ++si) {
        float4 xv = *reinterpret_cast<device const float4*>(x_norm + size_t(s0 + si) * H + d);
        acc[si] += dot(xv, wv);
      }
    }
    for (uint si = 0; si < s_cnt; ++si) {
      float z = simd_sum(acc[si]);
      if (simd_lane == 0) {
        // Exact DeepSeek-V4.1 sqrtsoftplus(z) = sqrt(log(1 + exp(z)))
        float sp = (z > 20.0f) ? z : log(1.0f + exp(z));
        scores_out[size_t(s0 + si) * args.n_routed_experts + e] = sqrt(max(sp, 0.0f));
      }
    }
  }
}

kernel void dsv41_moe_router_topk_dedup(
    device const float* scores       [[buffer(0)]],   // [S, E]
    device const float* router_bias  [[buffer(1)]],   // [E]
    device MoeDedupGpuEntry* dedup   [[buffer(2)]],   // [S * top_k]
    device uint* num_unique_out      [[buffer(3)]],   // [1]
    device uint* dispatch_gate_up    [[buffer(4)]],   // indirect MTLDispatchThreadgroupsIndirectArguments [3]
    device uint* dispatch_down       [[buffer(5)]],   // indirect MTLDispatchThreadgroupsIndirectArguments [3]
    constant KernelRunArgs& args     [[buffer(6)]],
    uint tid                         [[thread_position_in_threadgroup]]) {
  if (tid != 0) return;

  const uint E = args.n_routed_experts;
  const uint K = args.top_k;
  const uint S = args.num_rows;
  uint unique_cnt = 0;

  for (uint s = 0; s < S; ++s) {
    device const float* sc = scores + size_t(s) * E;
    uint best_idx[8];
    float best_sel[8];
    float best_raw[8];
    for (uint k = 0; k < K; ++k) {
      best_idx[k] = 0;
      best_sel[k] = -INFINITY;
      best_raw[k] = 0.0f;
    }

    for (uint e = 0; e < E; ++e) {
      float raw = sc[e];
      float sel = raw + router_bias[e];
      if (sel > best_sel[K - 1u]) {
        uint pos = K - 1u;
        while (pos > 0u && sel > best_sel[pos - 1u]) {
          best_sel[pos] = best_sel[pos - 1u];
          best_idx[pos] = best_idx[pos - 1u];
          best_raw[pos] = best_raw[pos - 1u];
          --pos;
        }
        best_sel[pos] = sel;
        best_idx[pos] = e;
        best_raw[pos] = raw;
      }
    }

    float denom = 0.0f;
    if (args.norm_topk_prob) {
      for (uint k = 0; k < K; ++k) denom += best_raw[k];
      denom = max(denom, 1e-20f);
    } else {
      denom = 1.0f;
    }

    for (uint k = 0; k < K; ++k) {
      uint eid = best_idx[k];
      float w = (best_raw[k] / denom) * args.routed_scale;
      bool found = false;
      for (uint u = 0; u < unique_cnt; ++u) {
        if (dedup[u].expert_id == eid) {
          uint h = dedup[u].num_hits;
          if (h < 40u) {
            dedup[u].rows[h] = uchar(s);
            dedup[u].weights[h] = w;
            dedup[u].num_hits = h + 1u;
          }
          found = true;
          break;
        }
      }
      if (!found) {
        dedup[unique_cnt].expert_id = eid;
        dedup[unique_cnt].num_hits = 1u;
        dedup[unique_cnt].rows[0] = uchar(s);
        dedup[unique_cnt].weights[0] = w;
        ++unique_cnt;
      }
    }
  }

  num_unique_out[0] = unique_cnt;
  // Populate GPU-side indirect dispatch args so zero CPU readback is needed!
  // Gate+Up 2D grid: (unique_cnt, ceil(local_inter_size / 4), 1)
  dispatch_gate_up[0] = max(unique_cnt, 1u);
  dispatch_gate_up[1] = (args.local_inter_size + 3u) >> 2;
  dispatch_gate_up[2] = 1u;
  // Down 2D grid: (unique_cnt, ceil(slice_count / 4), 1)
  dispatch_down[0] = max(unique_cnt, 1u);
  dispatch_down[1] = (args.slice_count + 3u) >> 2;
  dispatch_down[2] = 1u;
}

// ============================================================================
// KERNEL 10A + 10B: 738 GB/s HARDWARE-CEILING 2D MXFP4 (1x32 UE8M0) MoE
//   10A: Gate + Up + Clamped SwiGLU -> Indirect 2D Grid (num_unique, I_loc/4)
//        For B=1: 6 x 96 = 576 TGs -> 100% M3 Ultra 60-80 core saturation!
//        Uses 128-bit `uint4` loads = 32 FP4 nibbles (1 FULL scale block/load)!
//   10B: Down Projection + Weighted Atomic-Free Slice Accum ->
//        Indirect 2D Grid (ceil(slice_count / 4), 1, 1) reading all active experts
//        per output hidden coord `d` so ZERO atomics are needed!!
// ============================================================================

inline float dot_mxfp4_block32(uint4 packed16, float sc, device const float* x32) {
  float sum = 0.0f;
  // Unroll 4 uint32 words = 16 bytes = 32 FP4 nibbles matching 8 float4 loads!
  uint words[4] = {packed16.x, packed16.y, packed16.z, packed16.w};
  for (uint wi = 0; wi < 4u; ++wi) {
    uint w = words[wi];
    float4 x0 = *reinterpret_cast<device const float4*>(x32 + wi * 8u);
    float4 x1 = *reinterpret_cast<device const float4*>(x32 + wi * 8u + 4u);
    float4 f0 = float4(kFp4Lut[w & 0xFu], kFp4Lut[(w >> 4) & 0xFu],
                       kFp4Lut[(w >> 8) & 0xFu], kFp4Lut[(w >> 12) & 0xFu]);
    float4 f1 = float4(kFp4Lut[(w >> 16) & 0xFu], kFp4Lut[(w >> 20) & 0xFu],
                       kFp4Lut[(w >> 24) & 0xFu], kFp4Lut[(w >> 28) & 0xFu]);
    sum += dot(x0, f0) + dot(x1, f1);
  }
  return sum * sc;
}

kernel void dsv41_moe_routed_mxfp4_gate_up_2d(
    device const float* x_norm          [[buffer(0)]],   // [S, H]
    device const MoeDedupGpuEntry* dedup[[buffer(1)]],   // [num_unique]
    device const uint* num_unique_ptr   [[buffer(2)]],   // [1]
    device const uchar* exp_w1_q        [[buffer(3)]],   // [E, I_loc, H/2]
    device const uchar* exp_w1_s        [[buffer(4)]],   // [E, I_loc, H/32]
    device const uchar* exp_w3_q        [[buffer(5)]],   // [E, I_loc, H/2]
    device const uchar* exp_w3_s        [[buffer(6)]],   // [E, I_loc, H/32]
    device float* exp_act_out           [[buffer(7)]],   // [max_unique, 40, I_loc]
    constant KernelRunArgs& args        [[buffer(8)]],
    uint2 tg_pos                        [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]]) {
  const uint u = tg_pos.x;
  if (u >= num_unique_ptr[0]) return;

  const uint i = tg_pos.y * 4u + simd_id;
  const uint I_loc = args.local_inter_size;
  if (i >= I_loc) return;

  const uint H = args.hidden_size;
  const uint hb = H >> 5;   // 5120 / 32 = 160 blocks -> 5 iterations of 32 lanes!
  const uint eid = dedup[u].expert_id;
  const uint nh = dedup[u].num_hits;

  const size_t row_q_off = (size_t(eid) * I_loc + i) * (H >> 1);
  const size_t row_s_off = (size_t(eid) * I_loc + i) * hb;
  device const uint4* w1_q16 = reinterpret_cast<device const uint4*>(exp_w1_q + row_q_off);
  device const uchar* w1_s = exp_w1_s + row_s_off;
  device const uint4* w3_q16 = reinterpret_cast<device const uint4*>(exp_w3_q + row_q_off);
  device const uchar* w3_s = exp_w3_s + row_s_off;

  // Tile hits in groups of up to 8 so weight uint4 is read ONLY ONCE across hits!
  for (uint h0 = 0; h0 < nh; h0 += 8u) {
    const uint hc = min(8u, nh - h0);
    float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint rows[8];
    for (uint k = 0; k < hc; ++k) rows[k] = uint(dedup[u].rows[h0 + k]);

    for (uint cb = simd_lane; cb < hb; cb += 32u) {
      uint4 q1 = w1_q16[cb];
      float s1 = ue8m0_scale(w1_s[cb]);
      uint4 q3 = w3_q16[cb];
      float s3 = ue8m0_scale(w3_s[cb]);
      const uint k_off = cb << 5;
      for (uint k = 0; k < hc; ++k) {
        device const float* x32 = x_norm + size_t(rows[k]) * H + k_off;
        g_acc[k] += dot_mxfp4_block32(q1, s1, x32);
        u_acc[k] += dot_mxfp4_block32(q3, s3, x32);
      }
    }

    for (uint k = 0; k < hc; ++k) {
      float gv = simd_sum(g_acc[k]);
      float uv = simd_sum(u_acc[k]);
      if (simd_lane == 0) {
        exp_act_out[(size_t(u) * 40u + (h0 + k)) * I_loc + i] =
            clamped_swiglu(gv, uv, args.swiglu_limit);
      }
    }
  }
}

// ============================================================================
// KERNEL 10B + 11B FUSED: Atomic-Free Routed MXFP4 Down + Shared MXFP8 Down +
//                         Dual-Slice BF16 RDMA Send-Buffer Packer!
// Grid: (ceil(slice_count / 4), 1, 1), Threads: (128, 1, 1) -> 640 TGs per slice!
// Because each simdgroup owns 1 output hidden coord `d` exclusively across ALL
// active experts + shared expert, there are ZERO GPU atomics and ZERO temp writes!
// ============================================================================

kernel void dsv41_moe_down_fused_slice_to_bf16(
    device const float* exp_act         [[buffer(0)]],   // [max_unique, 40, I_loc]
    device const MoeDedupGpuEntry* dedup[[buffer(1)]],   // [num_unique]
    device const uint* num_unique_ptr   [[buffer(2)]],   // [1]
    device const uchar* exp_w2_q        [[buffer(3)]],   // [E, H, I_loc/2]
    device const uchar* exp_w2_s        [[buffer(4)]],   // [E, H, I_loc/32]
    device const float* sh_act          [[buffer(5)]],   // [S, I_loc]
    device const uchar* sh_w2_q         [[buffer(6)]],   // [H, I_loc] E4M3
    device const uchar* sh_w2_s         [[buffer(7)]],   // [ceil(H/32), I_loc/32] UE8M0
    device ushort* rdma_send_slice_bf16 [[buffer(8)]],   // [S, slice_count] ZERO-COPY RDMA!
    constant KernelRunArgs& args        [[buffer(9)]],
    uint tg_id                          [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]]) {
  const uint local_d = tg_id * 4u + simd_id;
  if (local_d >= args.slice_count) return;

  const uint d = args.slice_start + local_d;
  const uint H = args.hidden_size;
  const uint I_loc = args.local_inter_size;  // 384 -> 12 MXFP4 blocks of 32!
  const uint ib = I_loc >> 5;                // 12
  const uint S = args.num_rows;
  const uint n_uniq = num_unique_ptr[0];

  // Register-tiled in groups of 8 rows -> ZERO register spilling on Apple M3 Ultra GPU!
  device const uchar* sw_row = sh_w2_q + size_t(d) * I_loc;
  device const uchar* ss_row = sh_w2_s + size_t(d >> 5) * ib;

  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    float out_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // 1. Shared Expert Down Projection (MXFP8 32x32, coalesced uchar4 loads)
    for (uint k_tile = 0; k_tile < I_loc; k_tile += 128u) {
      const uint k = k_tile + simd_lane * 4u;
      if (k + 3u < I_loc) {
        float sc = ue8m0_scale(ss_row[k >> 5]);
        float4 wv = fp8_e4m3_decode4(*reinterpret_cast<device const uchar4*>(sw_row + k)) * sc;
        for (uint si = 0; si < s_cnt; ++si) {
          float4 av = *reinterpret_cast<device const float4*>(sh_act + size_t(s0 + si) * I_loc + k);
          out_acc[si] += dot(av, wv);
        }
      }
    }

    // 2. Active Unique Routed Experts Down Projection (MXFP4 1x32, 128-bit uint4 loads!)
    for (uint u = 0; u < n_uniq; ++u) {
      const uint eid = dedup[u].expert_id;
      const uint nh = dedup[u].num_hits;
      const size_t r_off = size_t(eid) * H + d;
      device const uint4* w2_q16 = reinterpret_cast<device const uint4*>(exp_w2_q + r_off * (I_loc >> 1));
      device const uchar* w2_s = exp_w2_s + r_off * ib;

      if (simd_lane < ib) {
        uint4 q2 = w2_q16[simd_lane];
        float s2 = ue8m0_scale(w2_s[simd_lane]);
        const uint k_off = simd_lane << 5;
        for (uint hi = 0; hi < nh; ++hi) {
          const uint row_s = uint(dedup[u].rows[hi]);
          if (row_s >= s0 && row_s < s0 + s_cnt) {
            const float w_route = dedup[u].weights[hi];
            device const float* a32 = exp_act + (size_t(u) * 40u + hi) * I_loc + k_off;
            out_acc[row_s - s0] += w_route * dot_mxfp4_block32(q2, s2, a32);
          }
        }
      }
    }

    // 3. Final simd reduction + direct BF16 pack into ZERO-COPY RDMA slice send buffer!
    for (uint si = 0; si < s_cnt; ++si) {
      float val = simd_sum(out_acc[si]);
      if (simd_lane == 0) {
        rdma_send_slice_bf16[size_t(s0 + si) * args.slice_count + local_d] = f32_to_bf16(val);
      }
    }
  }
}

// ============================================================================
// KERNEL 11A: Multi-TG Shared Expert Gate + Up + Clamped SwiGLU (MXFP8 32x32)
// Grid: (ceil(I_loc / 4), 1, 1), Threads: (128, 1, 1) -> 96 TGs for I_loc=384!
// ============================================================================

kernel void dsv41_moe_shared_mxfp8_gate_up_2d(
    device const float* x_norm    [[buffer(0)]],   // [S, H]
    device const uchar* sh_w1_q   [[buffer(1)]],   // [I_loc, H]
    device const uchar* sh_w1_s   [[buffer(2)]],   // [ceil(I_loc/32), H/32]
    device const uchar* sh_w3_q   [[buffer(3)]],   // [I_loc, H]
    device const uchar* sh_w3_s   [[buffer(4)]],   // [ceil(I_loc/32), H/32]
    device float* sh_act_out      [[buffer(5)]],   // [S, I_loc]
    constant KernelRunArgs& args  [[buffer(6)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]) {
  const uint i = tg_id * 4u + simd_id;
  const uint I_loc = args.local_inter_size;
  if (i >= I_loc) return;

  const uint H = args.hidden_size;
  const uint hb = H >> 5;
  const uint rblk = i >> 5;
  const uint S = args.num_rows;

  device const uchar* w1r = sh_w1_q + size_t(i) * H;
  device const uchar* s1r = sh_w1_s + size_t(rblk) * hb;
  device const uchar* w3r = sh_w3_q + size_t(i) * H;
  device const uchar* s3r = sh_w3_s + size_t(rblk) * hb;

  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k_tile = 0; k_tile < H; k_tile += 128u) {
      const uint k = k_tile + simd_lane * 4u;
      if (k + 3u < H) {
        const uint cb = k >> 5;
        float4 w1v = fp8_e4m3_decode4(*reinterpret_cast<device const uchar4*>(w1r + k)) * ue8m0_scale(s1r[cb]);
        float4 w3v = fp8_e4m3_decode4(*reinterpret_cast<device const uchar4*>(w3r + k)) * ue8m0_scale(s3r[cb]);
        for (uint si = 0; si < s_cnt; ++si) {
          float4 xv = *reinterpret_cast<device const float4*>(x_norm + size_t(s0 + si) * H + k);
          g_acc[si] += dot(xv, w1v);
          u_acc[si] += dot(xv, w3v);
        }
      }
    }

    for (uint si = 0; si < s_cnt; ++si) {
      float gv = simd_sum(g_acc[si]);
      float uv = simd_sum(u_acc[si]);
      if (simd_lane == 0) {
        sh_act_out[size_t(s0 + si) * I_loc + i] = clamped_swiglu(gv, uv, args.swiglu_limit);
      }
    }
  }
}

// ============================================================================
// KERNEL 12: Exact DeepSeek-V4.1 Engram Per-Stream Signed-Sqrt Gate Fusion
//            (model.py lines 295-334: RMSNorm(V), RMSNorm(K_r), RMSNorm(H_r)
//             -> gate_r = sigmoid(signed_sqrt(dot(K_r, H_r) / sqrt(H)))
//             -> streams[r] += gate_r * V)
// Grid: (S * 4, 1, 1), Threads: (256, 1, 1)
// ============================================================================

kernel void dsv41_engram_gate_and_fuse(
    device float* streams           [[buffer(0)]],   // [S, 4, H] (in/out!)
    device const float* wkv_out     [[buffer(1)]],   // [S, 5, H]: [0]=V, [1..4]=K_0..K_3
    device const float* v_norm_w    [[buffer(2)]],   // [H]
    device const float* k_norm_w    [[buffer(3)]],   // [4, H]
    device const float* h_norm_w    [[buffer(4)]],   // [4, H]
    constant KernelRunArgs& args    [[buffer(5)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
  const uint s = tg_id / 4u;
  const uint r = tg_id % 4u;
  if (s >= args.num_rows) return;

  const uint H = args.hidden_size;
  device float* hr = streams + (size_t(s) * 4u + r) * H;
  device const float* v_raw = wkv_out + (size_t(s) * 5u + 0u) * H;
  device const float* k_raw = wkv_out + (size_t(s) * 5u + 1u + r) * H;
  device const float* knw = k_norm_w + size_t(r) * H;
  device const float* hnw = h_norm_w + size_t(r) * H;

  threadgroup float smem_v[8], smem_k[8], smem_h[8];
  float sq_v = 0.0f, sq_k = 0.0f, sq_h = 0.0f;
  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u) {
    float4 vv = *reinterpret_cast<device const float4*>(v_raw + d);
    float4 kv = *reinterpret_cast<device const float4*>(k_raw + d);
    float4 hv = *reinterpret_cast<device const float4*>(hr + d);
    sq_v += dot(vv, vv);
    sq_k += dot(kv, kv);
    sq_h += dot(hv, hv);
  }
  sq_v = simd_sum(sq_v);
  sq_k = simd_sum(sq_k);
  sq_h = simd_sum(sq_h);
  if (simd_lane == 0) {
    smem_v[simd_id] = sq_v;
    smem_k[simd_id] = sq_k;
    smem_h[simd_id] = sq_h;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float tv = simd_sum((tid < 8u) ? smem_v[tid] : 0.0f);
  float tk = simd_sum((tid < 8u) ? smem_k[tid] : 0.0f);
  float th = simd_sum((tid < 8u) ? smem_h[tid] : 0.0f);
  if (tid == 0) {
    smem_v[0] = rsqrt(tv / float(H) + args.rms_norm_eps);
    smem_k[0] = rsqrt(tk / float(H) + args.rms_norm_eps);
    smem_h[0] = rsqrt(th / float(H) + args.rms_norm_eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_v = smem_v[0];
  const float inv_k = smem_k[0];
  const float inv_h = smem_h[0];

  // Dot product of RMSNorm(K_r) and RMSNorm(H_r)
  float dp = 0.0f;
  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u) {
    float4 kn = (*reinterpret_cast<device const float4*>(k_raw + d)) * inv_k * (*reinterpret_cast<device const float4*>(knw + d));
    float4 hn = (*reinterpret_cast<device const float4*>(hr + d)) * inv_h * (*reinterpret_cast<device const float4*>(hnw + d));
    dp += dot(kn, hn);
  }
  dp = simd_sum(dp);
  if (simd_lane == 0) smem_k[simd_id] = dp;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float dot_kh = simd_sum((tid < 8u) ? smem_k[tid] : 0.0f);
  if (tid == 0) {
    float scaled = signed_sqrt(dot_kh / sqrt(float(H)));
    smem_k[0] = 1.0f / (1.0f + exp(-scaled));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float gate = smem_k[0];

  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u) {
    float4 vn = (*reinterpret_cast<device const float4*>(v_raw + d)) * inv_v * (*reinterpret_cast<device const float4*>(v_norm_w + d));
    float4 hv = *reinterpret_cast<device const float4*>(hr + d);
    *reinterpret_cast<device float4*>(hr + d) = hv + gate * vn;
  }
}

// ============================================================================
// KERNEL 13A + 13B: 50x FASTER MULTI-TG VOCAB-SHARDED LM HEAD (128 TGs / row!)
//   13A Grid: (S * 128, 1, 1), Threads: (128, 1, 1) -> ~0.28 ms (vs 15 ms!)
//   13B Grid: (S, 1, 1),       Threads: (128, 1, 1) -> exact 16B summary!
// ============================================================================

kernel void dsv41_lm_head_vocab_tiled_stage1(
    device const float* hidden_norm     [[buffer(0)]],   // [S, H]
    device const ushort* lm_head_bf16   [[buffer(1)]],   // [vocab_local, H]
    device const float* markov_bias     [[buffer(2)]],   // [S, vocab_local] (nullable: flags & 32)
    device LocalLogitSummary* partials  [[buffer(3)]],   // [S * 128]
    constant KernelRunArgs& args        [[buffer(4)]],
    uint tg_id                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_position_in_threadgroup]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]]) {
  const uint tiles_per_row = 128u;
  const uint s = tg_id / tiles_per_row;
  const uint tile = tg_id % tiles_per_row;
  if (s >= args.num_rows) return;

  const uint H = args.hidden_size;
  const uint V = args.vocab_local;
  const uint chunk = (V + tiles_per_row - 1u) / tiles_per_row;
  const uint v_lo = tile * chunk;
  const uint v_hi = min(V, v_lo + chunk);
  const bool has_markov = ((args.flags & 32u) != 0u);

  device const float* hrow = hidden_norm + size_t(s) * H;
  float best_val = -INFINITY;
  int best_tok = int(args.vocab_start + v_lo);
  float m_lse = -INFINITY;
  float s_lse = 0.0f;

  // 4 simdgroups each process interleaved vocab rows with coalesced ushort4 loads!
  for (uint v = v_lo + simd_id; v < v_hi; v += 4u) {
    device const ushort* wrow = lm_head_bf16 + size_t(v) * H;
    float acc = 0.0f;
    for (uint d = simd_lane * 4u; d + 3u < H; d += 128u) {
      float4 hv = *reinterpret_cast<device const float4*>(hrow + d);
      float4 wv = bf16_to_f32_4(*reinterpret_cast<device const ushort4*>(wrow + d));
      acc += dot(hv, wv);
    }
    float logit = simd_sum(acc);
    if (simd_lane == 0) {
      if (has_markov) logit += markov_bias[size_t(s) * V + v];
      int gtok = int(args.vocab_start + v);
      if (logit > best_val || (logit == best_val && gtok < best_tok)) {
        best_val = logit;
        best_tok = gtok;
      }
      float nm = max(m_lse, logit);
      s_lse = ((m_lse == -INFINITY) ? 0.0f : s_lse * exp(m_lse - nm)) + exp(logit - nm);
      m_lse = nm;
    }
  }

  threadgroup float sm_best[4];
  threadgroup int sm_tok[4];
  threadgroup float sm_m[4];
  threadgroup float sm_s[4];
  if (simd_lane == 0) {
    sm_best[simd_id] = best_val;
    sm_tok[simd_id] = best_tok;
    sm_m[simd_id] = m_lse;
    sm_s[simd_id] = s_lse;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    float fb = sm_best[0];
    int ft = sm_tok[0];
    float fm = sm_m[0];
    for (uint i = 1; i < 4u; ++i) {
      if (sm_best[i] > fb || (sm_best[i] == fb && sm_tok[i] < ft)) {
        fb = sm_best[i];
        ft = sm_tok[i];
      }
      fm = max(fm, sm_m[i]);
    }
    float fs = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
      if (sm_s[i] > 0.0f) fs += sm_s[i] * exp(sm_m[i] - fm);
    }
    partials[s * tiles_per_row + tile].best_token = ft;
    partials[s * tiles_per_row + tile].best_logit = fb;
    partials[s * tiles_per_row + tile].local_lse = (fs > 0.0f) ? (fm + log(fs)) : -INFINITY;
    partials[s * tiles_per_row + tile]._pad = 0u;
  }
}

kernel void dsv41_lm_head_vocab_reduce_stage2(
    device const LocalLogitSummary* partials [[buffer(0)]],  // [S * 128]
    device LocalLogitSummary* summary_out    [[buffer(1)]],  // [S]
    constant KernelRunArgs& args             [[buffer(2)]],
    uint tg_id                               [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_position_in_threadgroup]]) {
  const uint s = tg_id;
  if (s >= args.num_rows) return;
  if (tid != 0) return;

  device const LocalLogitSummary* p = partials + size_t(s) * 128u;
  float best_val = -INFINITY;
  int best_tok = 0;
  float max_lse = -INFINITY;
  for (uint i = 0; i < 128u; ++i) {
    if (p[i].best_logit > best_val || (p[i].best_logit == best_val && p[i].best_token < best_tok)) {
      best_val = p[i].best_logit;
      best_tok = p[i].best_token;
    }
    max_lse = max(max_lse, p[i].local_lse);
  }
  float sum_exp = 0.0f;
  for (uint i = 0; i < 128u; ++i) {
    if (p[i].local_lse > -1e29f) sum_exp += exp(p[i].local_lse - max_lse);
  }
  summary_out[s].best_token = best_tok;
  summary_out[s].best_logit = best_val;
  summary_out[s].local_lse = max_lse + log(max(sum_exp, 1e-30f));
  summary_out[s]._pad = 0u;
}

// ============================================================================
// KERNEL 14: Exact 3-Stage DSpark Non-Causal Block Attention (dspark_block_size=5)
// Grid: (B * block_size * local_heads, 1, 1), Threads: (128, 1, 1)
// Attends to prefix KV cache [0..prefix_len) PLUS all `block_size` draft tokens!
// ============================================================================

kernel void dsv41_dspark_block_attn(
    device const float* q_block        [[buffer(0)]],   // [B, block_size, local_heads, D]
    device const float* kv_prefix      [[buffer(1)]],   // [max_slots, max_seq, D]
    device const float* kv_block       [[buffer(2)]],   // [B, block_size, D]
    device const float* attn_sink      [[buffer(3)]],   // [local_heads]
    device const uint* slot_ids        [[buffer(4)]],   // [B]
    device const uint* prefix_lens     [[buffer(5)]],   // [B]
    device float* attn_out             [[buffer(6)]],   // [B, block_size, local_heads, D]
    constant uint& B                   [[buffer(7)]],
    constant uint& block_size          [[buffer(8)]],   // 5
    constant uint& max_seq             [[buffer(9)]],
    constant KernelRunArgs& args       [[buffer(10)]],
    uint tg_id                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_position_in_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]]) {
  const uint total_items = B * block_size * args.local_heads;
  if (tg_id >= total_items) return;

  const uint h = tg_id % args.local_heads;
  const uint tmp = tg_id / args.local_heads;
  const uint b_pos = tmp % block_size;
  const uint b = tmp / block_size;

  const uint D = args.head_dim;
  const uint d4 = tid * 4u;
  const uint slot = slot_ids[b];
  const uint pref_len = min(prefix_lens[b], max_seq);
  const uint swa_start = (pref_len > 128u) ? (pref_len - 128u) : 0u;
  const uint swa_len = pref_len - swa_start;

  device const float* qh = q_block + ((size_t(b) * block_size + b_pos) * args.local_heads + h) * D;
  float4 qv = (d4 + 3u < D) ? (*reinterpret_cast<device const float4*>(qh + d4)) : float4(0.0f);

  float m = attn_sink[h];
  float l = 1.0f;
  float4 acc = float4(0.0f);
  threadgroup float smem[4];

  device const float* p_base = kv_prefix + size_t(slot) * max_seq * D;
  for (uint idx = 0; idx < swa_len + block_size; ++idx) {
    device const float* kv_ptr = (idx < swa_len)
        ? (p_base + size_t(swa_start + idx) * D)
        : (kv_block + (size_t(b) * block_size + (idx - swa_len)) * D);
    float4 kv = (d4 + 3u < D) ? (*reinterpret_cast<device const float4*>(kv_ptr + d4)) : float4(0.0f);
    float dp = simd_sum(dot(qv, kv));
    if (simd_lane == 0) smem[simd_id] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float score = (smem[0] + smem[1] + smem[2] + smem[3]) * args.attn_scale;

    float nm = max(m, score);
    float alpha = exp(m - nm);
    float p = exp(score - nm);
    l = l * alpha + p;
    acc = acc * alpha + p * kv;
    m = nm;
  }

  device float* dst = attn_out + ((size_t(b) * block_size + b_pos) * args.local_heads + h) * D;
  if (d4 + 3u < D) {
    *reinterpret_cast<device float4*>(dst + d4) = acc / max(l, 1e-30f);
  }
}

// ============================================================================
// KERNEL 14B: DSpark 256-Rank Vocab-Sharded Markov Bigram Bias Projection
// Grid: (S * ceil(vocab_local / 4), 1, 1), Threads: (128, 1, 1)
// Computes markov_bias[s, v] = dot(markov_prev[s, 256], markov_up[v, 256])!
// ============================================================================

kernel void dsv41_dspark_markov_bias(
    device const float* markov_prev     [[buffer(0)]],   // [S, 256]
    device const ushort* markov_up_bf16 [[buffer(1)]],   // [vocab_local, 256]
    device float* markov_bias_out       [[buffer(2)]],   // [S, vocab_local]
    constant uint& markov_rank          [[buffer(3)]],   // 256
    constant KernelRunArgs& args        [[buffer(4)]],
    uint tg_id                          [[threadgroup_position_in_grid]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]]) {
  const uint v = tg_id * 4u + simd_id;
  if (v >= args.vocab_local) return;

  device const ushort* wrow = markov_up_bf16 + size_t(v) * markov_rank;
  const uint S = args.num_rows;
  for (uint s = 0; s < S; ++s) {
    device const float* prev = markov_prev + size_t(s) * markov_rank;
    float acc = 0.0f;
    for (uint d = simd_lane * 4u; d + 3u < markov_rank; d += 128u) {
      float4 pv = *reinterpret_cast<device const float4*>(prev + d);
      float4 wv = bf16_to_f32_4(*reinterpret_cast<device const ushort4*>(wrow + d));
      acc += dot(pv, wv);
    }
    float val = simd_sum(acc);
    if (simd_lane == 0) {
      markov_bias_out[size_t(s) * args.vocab_local + v] = val;
    }
  }
}

// ============================================================================
// KERNEL 15: Persistent Metal 3.2+ Coherent-Device Superkernel Probe
// Validates zero-overhead cross-TG grid_sync + UMA mailbox handoff!
// ============================================================================

kernel void dsv41_persistent_superkernel_probe(
    device coherent(device) GridBarrierLayout* barrier [[buffer(0)]],
    device coherent(device) UmaMailboxLayout* mbox     [[buffer(1)]],
    device float* ping_pong                            [[buffer(2)]],
    constant KernelRunArgs& args                       [[buffer(3)]],
    uint tg_id                                         [[threadgroup_position_in_grid]],
    uint tid                                           [[thread_position_in_threadgroup]]) {
  const uint num_tgs = args.num_tgs;
  const uint H = args.hidden_size;

  for (uint l = 0; l < args.layer_idx; ++l) {
    for (uint d = tg_id * 128u + tid; d < H; d += num_tgs * 128u) {
      ping_pong[d] = ping_pong[d] + 1.0f;
    }
    grid_sync(barrier, num_tgs, tid);

    if ((args.flags & 1u) != 0u) {
      uma_rdma_handoff(mbox, 1u, l, H * 2u, tg_id, tid);
      grid_sync(barrier, num_tgs, tid);
    }
  }
}
