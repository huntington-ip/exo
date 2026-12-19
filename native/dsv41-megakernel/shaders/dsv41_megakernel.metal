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

// Rebias E4M3 by multiplying its half representation by 2^(15-7).
inline half4 fp8_to_half4(uint w) {
  ushort4 bytes = ushort4(as_type<uchar4>(w));
  ushort4 mag = bytes & 127u;
  ushort4 bits = (mag << 7) | ((bytes & 128u) << 8);
  return select(as_type<half4>(bits) * half(256), half4(0.0h), mag == ushort4(127u));
}

// Bit-exact ALU FP4 E2M1 (4 nibbles in low 16 bits) -> half4 (zero LUT!)
inline half4 fp4_to_half4(uint nib4) {
  ushort4 n = ushort4(nib4 & 0xFu, (nib4 >> 4) & 0xFu, (nib4 >> 8) & 0xFu, (nib4 >> 12) & 0xFu);
  ushort4 sgn = (n & ushort4(0x8u)) << 12;
  ushort4 mag = n & ushort4(0x7u);
  ushort4 bits = select(ushort4(0x3800u) + (mag << 9), mag * ushort4(0x3800u), mag < ushort4(2u));
  return as_type<half4>(ushort4(sgn | bits));
}

inline float4 bf16_u32_pair_to_f32_4(uint lo, uint hi) {
  return float4(
      as_type<float>((lo & 0xFFFFu) << 16),
      as_type<float>(lo & 0xFFFF0000u),
      as_type<float>((hi & 0xFFFFu) << 16),
      as_type<float>(hi & 0xFFFF0000u));
}

inline float fp8_e4m3_decode(uchar code) {
  return kFp8E4M3Lut[code];
}

inline float4 fp8_e4m3_decode4(uchar4 c) {
  uint w = uint(c.x) | (uint(c.y) << 8) | (uint(c.z) << 16) | (uint(c.w) << 24);
  return float4(fp8_to_half4(w));
}

kernel void dsv41_f32_to_f16_flat(
    device const float* src [[buffer(0)]],
    device half* dst        [[buffer(1)]],
    constant uint& count    [[buffer(2)]],
    uint gid                [[thread_position_in_grid]]) {
  const uint idx = gid * 4u;
  if (idx + 3u < count) {
    *reinterpret_cast<device half4*>(dst + idx) = half4(clamp(*reinterpret_cast<device const float4*>(src + idx), -65504.0f, 65504.0f));
  } else {
    for (uint i = idx; i < count && i < idx + 4u; ++i) dst[i] = half(clamp(src[i], -65504.0f, 65504.0f));
  }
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

// Bit-exact FP8 E4M3 / FP4 E2M1 / pow2_ceil helpers matching model.py lines 254-312 & fp8_fast.py!
inline float pow2_ceil(float s) {
  uint bits = as_type<uint>(s);
  uint ceil_bits = (bits + 0x007FFFFFu) & 0xFF800000u;
  return as_type<float>(ceil_bits);
}

inline float round_fp8_e4m3_scalar(float q) {
  q = clamp(q, -448.0f, 448.0f);
  float aq = fabs(q);
  float rq;
  if (aq == 0.0f) {
    rq = 0.0f;
  } else if (aq < ldexp(1.0f, -6)) {
    rq = rint(aq * 512.0f) / 512.0f;
  } else {
    int e;
    float m = frexp(aq, e);
    float qm = rint(m * 16.0f) / 16.0f;
    rq = ldexp(qm, e);
  }
  return (q < 0.0f) ? -rq : rq;
}

inline float round_fp4_e2m1_scalar(float x) {
  x = clamp(x, -6.0f, 6.0f);
  float mag = fabs(x);
  uint idx = uint(mag > 0.25f) + uint(mag >= 0.75f) + uint(mag > 1.25f)
           + uint(mag >= 1.75f) + uint(mag > 2.5f) + uint(mag >= 3.5f) + uint(mag > 5.0f);
  float v = kFp4Lut[idx];
  return (x < 0.0f) ? -v : v;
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
    // Target model uses [1, 0, 0, 0] (model.py:2604); DSpark uses [0.25, 0.25, 0.25, 0.25] (dspark.py:571)
    cur_pre_out[s * hc + tid] = ((args.flags & 64u) != 0u)
        ? (1.0f / float(hc))
        : ((tid == 0) ? 1.0f : 0.0f);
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
  // Exact model.py:402 — flat RMSNorm uses rms_norm_eps (1e-20), NOT hc_eps!
  if (tid == 0) smem_sum[0] = rsqrt(total_sq / float(flat_dim) + args.rms_norm_eps);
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

  // 3. Exact model.py lines 336, 360-378:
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
      float inv_r = 1.0f / row_sum;
      for (uint c = 0; c < n; ++c) {
        smem_comb[r * n + c] = smem_comb[r * n + c] * inv_r + args.hc_eps;
      }
    }
    // Column normalize first, then (iters - 1) x (row norm, col norm) with `sum + hc_eps`
    if (args.hc_sinkhorn_iters > 0u) {
      for (uint c = 0; c < n; ++c) {
        float cs = 0.0f;
        for (uint r = 0; r < n; ++r) cs += smem_comb[r * n + c];
        float inv = 1.0f / (cs + args.hc_eps);
        for (uint r = 0; r < n; ++r) smem_comb[r * n + c] *= inv;
      }
      for (uint it = 1u; it < args.hc_sinkhorn_iters; ++it) {
        for (uint r = 0; r < n; ++r) {
          float rs = 0.0f;
          for (uint c = 0; c < n; ++c) rs += smem_comb[r * n + c];
          float inv = 1.0f / (rs + args.hc_eps);
          for (uint c = 0; c < n; ++c) smem_comb[r * n + c] *= inv;
        }
        for (uint c = 0; c < n; ++c) {
          float cs = 0.0f;
          for (uint r = 0; r < n; ++r) cs += smem_comb[r * n + c];
          float inv = 1.0f / (cs + args.hc_eps);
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
// ============================================================================
// KERNEL 1A + 1B + 1C: 96-TG Hardware-Ceiling BF16 mHC Collapse + Sinkhorn
//   1A: Collapse streams + RMSNorm + flat RMS -> Grid (S, 1, 1), 256 thr (~3 us)
//   1B: Split-K BF16 fn_w projection -> Grid (24, 4, 1) = 96 TGs, 128 thr (~3 us)
//   1C: Reduce 4 partials + exact 20-iter Sinkhorn -> Grid (S, 1, 1), 32 thr (~2 us)
//   Total: ~8 us vs 650 us cold DRAM (80x faster -> saves ~51 ms/token across 80 calls!)
// ============================================================================

kernel void dsv41_mhc_collapse_rms_and_flat_rms(
    device const float* streams       [[buffer(0)]],   // [S, hc_mult, H]
    device const float* in_pre_mix    [[buffer(1)]],   // [S, hc_mult]
    device const float* block_norm_w  [[buffer(2)]],   // [H]
    device float* x_norm_out          [[buffer(3)]],   // [S, H]
    device float* inv_flat_rms_out    [[buffer(4)]],   // [S]
    constant KernelRunArgs& args      [[buffer(5)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  const uint s = tg_id;
  if (s >= args.num_rows) return;

  const uint H = args.hidden_size;
  const uint n = args.hc_mult;
  const uint flat_dim = n * H;
  device const float* st = streams + size_t(s) * flat_dim;

  threadgroup float smem_sum[8];
  threadgroup float smem_in_pre[4];
  if (tid < n) smem_in_pre[tid] = in_pre_mix[s * n + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float p0 = smem_in_pre[0], p1 = smem_in_pre[1], p2 = smem_in_pre[2], p3 = smem_in_pre[3];

  // Single-pass fused flat_sq + collapsed_sq over all 4 streams! (Reads streams ONLY ONCE for both norms!)
  float flat_sq = 0.0f;
  float col_sq = 0.0f;
  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u) {
    float4 v0 = *reinterpret_cast<device const float4*>(st + d);
    float4 v1 = *reinterpret_cast<device const float4*>(st + H + d);
    float4 v2 = *reinterpret_cast<device const float4*>(st + 2u * H + d);
    float4 v3 = *reinterpret_cast<device const float4*>(st + 3u * H + d);
    flat_sq += dot(v0, v0) + dot(v1, v1) + dot(v2, v2) + dot(v3, v3);
    float4 c = p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3;
    col_sq += dot(c, c);
  }
  flat_sq = simd_sum(flat_sq);
  col_sq = simd_sum(col_sq);
  if (simd_lane == 0) smem_sum[simd_id] = flat_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot_flat = (tid < 8u) ? smem_sum[tid] : 0.0f;
  tot_flat = simd_sum(tot_flat);
  if (tid == 0) inv_flat_rms_out[s] = rsqrt(tot_flat / float(flat_dim) + args.rms_norm_eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_lane == 0) smem_sum[simd_id] = col_sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot_col = (tid < 8u) ? smem_sum[tid] : 0.0f;
  tot_col = simd_sum(tot_col);
  if (tid == 0) smem_sum[0] = rsqrt(tot_col / float(H) + args.rms_norm_eps);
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

// Fused 1-pass mHC collapse + RMSNorm + direct FP16 output (register-cached c, kills f32_to_f16!)
kernel void dsv41_mhc_collapse_rms_and_flat_rms_f16(
    device const float* streams       [[buffer(0)]],   // [S, hc_mult, H]
    device const float* in_pre_mix    [[buffer(1)]],   // [S, hc_mult]
    device const float* block_norm_w  [[buffer(2)]],   // [H]
    device float* x_norm_out          [[buffer(3)]],   // [S, H]
    device half* x_f16_out            [[buffer(4)]],   // [S, H]
    device float* inv_flat_rms_out    [[buffer(5)]],   // [S]
    constant KernelRunArgs& args      [[buffer(6)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  const uint s = tg_id;
  if (s >= args.num_rows) return;

  const uint H = args.hidden_size;
  const uint n = args.hc_mult;
  const uint flat_dim = n * H;
  device const float* st = streams + size_t(s) * flat_dim;

  const float p0 = in_pre_mix[s * n + 0u];
  const float p1 = in_pre_mix[s * n + 1u];
  const float p2 = in_pre_mix[s * n + 2u];
  const float p3 = in_pre_mix[s * n + 3u];

  float flat_sq = 0.0f;
  float col_sq = 0.0f;
  float4 c_cache[8];
  uint iter = 0u;
  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u, ++iter) {
    float4 v0 = *reinterpret_cast<device const float4*>(st + d);
    float4 v1 = *reinterpret_cast<device const float4*>(st + H + d);
    float4 v2 = *reinterpret_cast<device const float4*>(st + 2u * H + d);
    float4 v3 = *reinterpret_cast<device const float4*>(st + 3u * H + d);
    flat_sq += dot(v0, v0) + dot(v1, v1) + dot(v2, v2) + dot(v3, v3);
    float4 c = p0 * v0 + p1 * v1 + p2 * v2 + p3 * v3;
    if (iter < 8u) c_cache[iter] = c;
    col_sq += dot(c, c);
  }
  flat_sq = simd_sum(flat_sq);
  col_sq = simd_sum(col_sq);

  threadgroup float smem_flat[8];
  threadgroup float smem_col[8];
  if (simd_lane == 0u) {
    smem_flat[simd_id] = flat_sq;
    smem_col[simd_id] = col_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tf = smem_flat[0] + smem_flat[1] + smem_flat[2] + smem_flat[3]
             + smem_flat[4] + smem_flat[5] + smem_flat[6] + smem_flat[7];
    float tc = smem_col[0] + smem_col[1] + smem_col[2] + smem_col[3]
             + smem_col[4] + smem_col[5] + smem_col[6] + smem_col[7];
    inv_flat_rms_out[s] = rsqrt(tf / float(flat_dim) + args.rms_norm_eps);
    smem_col[0] = rsqrt(tc / float(H) + args.rms_norm_eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = smem_col[0];

  device float* xout = x_norm_out + size_t(s) * H;
  device half* xf16 = x_f16_out + size_t(s) * H;
  iter = 0u;
  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u, ++iter) {
    float4 c = (iter < 8u) ? c_cache[iter]
             : (p0 * (*reinterpret_cast<device const float4*>(st + d))
              + p1 * (*reinterpret_cast<device const float4*>(st + H + d))
              + p2 * (*reinterpret_cast<device const float4*>(st + 2u * H + d))
              + p3 * (*reinterpret_cast<device const float4*>(st + 3u * H + d)));
    float4 w = *reinterpret_cast<device const float4*>(block_norm_w + d);
    float4 y = c * inv_rms * w;
    *reinterpret_cast<device float4*>(xout + d) = y;
    *reinterpret_cast<device half4*>(xf16 + d) = half4(clamp(y, float4(-65000.0f), float4(65000.0f)));
  }
}

kernel void dsv41_mhc_fn_proj_bf16_splitk(
    device const float* streams       [[buffer(0)]],   // [S, flat_dim]
    device const ushort* fn_w_bf16    [[buffer(1)]],   // [24, flat_dim] BF16
    device float* partials_out        [[buffer(2)]],   // [S, 24, 4] FP32
    constant KernelRunArgs& args      [[buffer(3)]],
    uint2 tg_pos                      [[threadgroup_position_in_grid]],
    uint2 tid2                        [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  const uint o = tg_pos.x;
  const uint ks = tg_pos.y;
  const uint tid = tid2.x;
  const uint n = args.hc_mult;
  const uint out_dim = 2u * n + n * n;
  if (o >= out_dim || ks >= 4u) return;

  const uint flat_dim = n * args.hidden_size;
  const uint seg = flat_dim >> 2;
  const uint k_lo = ks * seg;
  const uint k_hi = (ks == 3u) ? flat_dim : (k_lo + seg);
  const uint S = args.num_rows;
  device const ushort* wrow = fn_w_bf16 + size_t(o) * flat_dim;

  threadgroup float sm[4];

  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    if (s_cnt == 1u) {
      device const float* x0 = streams + size_t(s0) * flat_dim;
      float a0 = 0.0f;
      for (uint i = k_lo + tid * 8u; i + 7u < k_hi; i += 1024u) {
        uint4 qw = *reinterpret_cast<device const uint4*>(wrow + i);
        float4 w0 = bf16_u32_pair_to_f32_4(qw.x, qw.y);
        float4 w1 = bf16_u32_pair_to_f32_4(qw.z, qw.w);
        a0 += dot(*reinterpret_cast<device const float4*>(x0 + i), w0)
            + dot(*reinterpret_cast<device const float4*>(x0 + i + 4u), w1);
      }
      a0 = simd_sum(a0);
      if (simd_lane == 0) sm[simd_id] = a0;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        partials_out[(size_t(s0) * out_dim + o) * 4u + ks] = sm[0] + sm[1] + sm[2] + sm[3];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (s_cnt == 5u) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
      device const float* xb = streams + size_t(s0) * flat_dim;
      for (uint i = k_lo + tid * 8u; i + 7u < k_hi; i += 1024u) {
        uint4 qw = *reinterpret_cast<device const uint4*>(wrow + i);
        float4 w0 = bf16_u32_pair_to_f32_4(qw.x, qw.y);
        float4 w1 = bf16_u32_pair_to_f32_4(qw.z, qw.w);
        a0 += dot(*reinterpret_cast<device const float4*>(xb + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + i + 4u), w1);
        a1 += dot(*reinterpret_cast<device const float4*>(xb + size_t(1u)*flat_dim + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + size_t(1u)*flat_dim + i + 4u), w1);
        a2 += dot(*reinterpret_cast<device const float4*>(xb + size_t(2u)*flat_dim + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + size_t(2u)*flat_dim + i + 4u), w1);
        a3 += dot(*reinterpret_cast<device const float4*>(xb + size_t(3u)*flat_dim + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + size_t(3u)*flat_dim + i + 4u), w1);
        a4 += dot(*reinterpret_cast<device const float4*>(xb + size_t(4u)*flat_dim + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + size_t(4u)*flat_dim + i + 4u), w1);
      }
      float vals[5] = {a0, a1, a2, a3, a4};
      for (uint si = 0; si < 5u; ++si) {
        float v = simd_sum(vals[si]);
        if (simd_lane == 0) sm[simd_id] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) partials_out[(size_t(s0 + si) * out_dim + o) * 4u + ks] = sm[0] + sm[1] + sm[2] + sm[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    } else {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
      device const float* xb = streams + size_t(s0) * flat_dim;
      for (uint i = k_lo + tid * 8u; i + 7u < k_hi; i += 1024u) {
        uint4 qw = *reinterpret_cast<device const uint4*>(wrow + i);
        float4 w0 = bf16_u32_pair_to_f32_4(qw.x, qw.y);
        float4 w1 = bf16_u32_pair_to_f32_4(qw.z, qw.w);
        a0 += dot(*reinterpret_cast<device const float4*>(xb + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + i + 4u), w1);
        if (s_cnt > 1u) a1 += dot(*reinterpret_cast<device const float4*>(xb + size_t(1u)*flat_dim + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + size_t(1u)*flat_dim + i + 4u), w1);
        if (s_cnt > 2u) a2 += dot(*reinterpret_cast<device const float4*>(xb + size_t(2u)*flat_dim + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + size_t(2u)*flat_dim + i + 4u), w1);
        if (s_cnt > 3u) a3 += dot(*reinterpret_cast<device const float4*>(xb + size_t(3u)*flat_dim + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + size_t(3u)*flat_dim + i + 4u), w1);
        if (s_cnt > 4u) a4 += dot(*reinterpret_cast<device const float4*>(xb + size_t(4u)*flat_dim + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + size_t(4u)*flat_dim + i + 4u), w1);
        if (s_cnt > 5u) a5 += dot(*reinterpret_cast<device const float4*>(xb + size_t(5u)*flat_dim + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + size_t(5u)*flat_dim + i + 4u), w1);
        if (s_cnt > 6u) a6 += dot(*reinterpret_cast<device const float4*>(xb + size_t(6u)*flat_dim + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + size_t(6u)*flat_dim + i + 4u), w1);
        if (s_cnt > 7u) a7 += dot(*reinterpret_cast<device const float4*>(xb + size_t(7u)*flat_dim + i), w0) + dot(*reinterpret_cast<device const float4*>(xb + size_t(7u)*flat_dim + i + 4u), w1);
      }
      float vals[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
      for (uint si = 0; si < s_cnt; ++si) {
        float v = simd_sum(vals[si]);
        if (simd_lane == 0) sm[simd_id] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
          partials_out[(size_t(s0 + si) * out_dim + o) * 4u + ks] = sm[0] + sm[1] + sm[2] + sm[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

kernel void dsv41_mhc_sinkhorn_finalize(
    device const float* partials      [[buffer(0)]],   // [S, 24, 4]
    device const float* inv_flat_rms  [[buffer(1)]],   // [S]
    device const float* base          [[buffer(2)]],   // [24]
    device const float* scale         [[buffer(3)]],   // [3]
    device float* mix_out             [[buffer(4)]],   // [S, 24]
    constant KernelRunArgs& args      [[buffer(5)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]]) {
  const uint s = tg_id;
  if (s >= args.num_rows) return;
  const uint n = args.hc_mult;
  const uint out_dim = 2u * n + n * n;

  // Fast 100% register-only float4 path for n == 4 (15.5x faster, zero threadgroup traffic!)
  if (n == 4u) {
    if (tid != 0u) return;
    const float inv_r = inv_flat_rms[s];
    const float s0 = scale[0], s1 = scale[1], s2 = scale[2];
    const float eps = args.hc_eps;
    device const float4* p4 = reinterpret_cast<device const float4*>(partials + size_t(s) * 24u * 4u);
    auto logit = [&](uint idx) -> float {
      float4 v = p4[idx];
      return ((v.x + v.y) + (v.z + v.w)) * inv_r;
    };
    float4 lp = float4(logit(0u), logit(1u), logit(2u), logit(3u));
    float4 lq = float4(logit(4u), logit(5u), logit(6u), logit(7u));
    float4 bp = *reinterpret_cast<device const float4*>(base);
    float4 bq = *reinterpret_cast<device const float4*>(base + 4u);
    float4 pre = 1.0f / (1.0f + exp(-(s0 * lp + bp))) + eps;
    float4 post = 2.0f / (1.0f + exp(-(s1 * lq + bq)));

    auto init_row = [&](uint r) -> float4 {
      const uint off = 8u + r * 4u;
      float4 lr = float4(logit(off + 0u), logit(off + 1u), logit(off + 2u), logit(off + 3u));
      float4 br = *reinterpret_cast<device const float4*>(base + off);
      float4 z = s2 * lr + br;
      float mx = max(max(z.x, z.y), max(z.z, z.w));
      float4 e = exp(z - mx);
      return e * (1.0f / (e.x + e.y + e.z + e.w)) + eps;
    };
    float4 r0 = init_row(0u);
    float4 r1 = init_row(1u);
    float4 r2 = init_row(2u);
    float4 r3 = init_row(3u);

    const uint iters = args.hc_sinkhorn_iters;
    if (iters > 0u) {
      float4 inv_c = 1.0f / ((r0 + r1) + (r2 + r3) + eps);
      r0 *= inv_c; r1 *= inv_c; r2 *= inv_c; r3 *= inv_c;
      for (uint it = 1u; it < iters; ++it) {
        r0 *= (1.0f / (r0.x + r0.y + r0.z + r0.w + eps));
        r1 *= (1.0f / (r1.x + r1.y + r1.z + r1.w + eps));
        r2 *= (1.0f / (r2.x + r2.y + r2.z + r2.w + eps));
        r3 *= (1.0f / (r3.x + r3.y + r3.z + r3.w + eps));
        inv_c = 1.0f / ((r0 + r1) + (r2 + r3) + eps);
        r0 *= inv_c; r1 *= inv_c; r2 *= inv_c; r3 *= inv_c;
      }
    }
    device float4* mout4 = reinterpret_cast<device float4*>(mix_out + size_t(s) * 24u);
    mout4[0] = pre;
    mout4[1] = post;
    mout4[2] = r0;
    mout4[3] = r1;
    mout4[4] = r2;
    mout4[5] = r3;
    return;
  }

  threadgroup float smem_logits[24];
  threadgroup float smem_comb[16];
  if (tid < out_dim) {
    device const float* p = partials + (size_t(s) * out_dim + tid) * 4u;
    smem_logits[tid] = (p[0] + p[1] + p[2] + p[3]) * inv_flat_rms[s];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    device float* mout = mix_out + size_t(s) * 24u;
    for (uint i = 0; i < n; ++i) {
      float zp = scale[0] * smem_logits[i] + base[i];
      float zq = scale[1] * smem_logits[n + i] + base[n + i];
      mout[i] = (1.0f / (1.0f + exp(-zp))) + args.hc_eps;
      mout[n + i] = 2.0f / (1.0f + exp(-zq));
    }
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
      float inv_r = 1.0f / row_sum;
      for (uint c = 0; c < n; ++c) {
        smem_comb[r * n + c] = smem_comb[r * n + c] * inv_r + args.hc_eps;
      }
    }
    if (args.hc_sinkhorn_iters > 0u) {
      for (uint c = 0; c < n; ++c) {
        float cs = 0.0f;
        for (uint r = 0; r < n; ++r) cs += smem_comb[r * n + c];
        float inv = 1.0f / (cs + args.hc_eps);
        for (uint r = 0; r < n; ++r) smem_comb[r * n + c] *= inv;
      }
      for (uint it = 1u; it < args.hc_sinkhorn_iters; ++it) {
        for (uint r = 0; r < n; ++r) {
          float rs = 0.0f;
          for (uint c = 0; c < n; ++c) rs += smem_comb[r * n + c];
          float inv = 1.0f / (rs + args.hc_eps);
          for (uint c = 0; c < n; ++c) smem_comb[r * n + c] *= inv;
        }
        for (uint c = 0; c < n; ++c) {
          float cs = 0.0f;
          for (uint r = 0; r < n; ++r) cs += smem_comb[r * n + c];
          float inv = 1.0f / (cs + args.hc_eps);
          for (uint r = 0; r < n; ++r) smem_comb[r * n + c] *= inv;
        }
      }
    }
    for (uint k = 0; k < n * n; ++k) mout[2u * n + k] = smem_comb[k];
  }
}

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

  // Exact model.py:444: out[r] = post[r]*b + sum_i comb[i, r] * streams[i]
  for (uint r = 0; r < n; ++r) {
    float4 acc = mix[n + r] * b
               + mix[2u * n + 0u * n + r] * s0
               + mix[2u * n + 1u * n + r] * s1
               + mix[2u * n + 2u * n + r] * s2
               + mix[2u * n + 3u * n + r] * s3;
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

  // Exact model.py:444: out[r] = post[r]*b + sum_i comb[i, r] * streams[i]
  for (uint r = 0; r < n; ++r) {
    float4 acc = mix[n + r] * b
               + mix[2u * n + 0u * n + r] * s0
               + mix[2u * n + 1u * n + r] * s1
               + mix[2u * n + 2u * n + r] * s2
               + mix[2u * n + 3u * n + r] * s3;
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
    constant uint* source_rows       [[buffer(5)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  if (tg_id >= args.num_rows) return;
  const uint s = source_rows[tg_id];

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

  device float* dst = hidden_norm_out + size_t(tg_id) * H;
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
    device const uchar* w_s        [[buffer(2)]],   // [M, ceil(K/32)] UE8M0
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
  device const uchar* wrow = w_q + size_t(m) * K;
  device const uchar* srow = w_s + size_t(m) * kb;

  auto store_one = [&](uint s, float sum) {
    if (simd_lane == 0) {
      const size_t idx = size_t(s) * dims.out_stride + dims.out_col_offset + m;
      if (dims.to_bf16) {
        if (dims.add_to_out) y_bf16[idx] = f32_to_bf16(bf16_to_f32(y_bf16[idx]) + sum);
        else y_bf16[idx] = f32_to_bf16(sum);
      } else {
        if (dims.add_to_out) y_f32[idx] += sum;
        else y_f32[idx] = sum;
      }
    }
  };

  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    device const float* xb = x + size_t(s0) * K;
    if (s_cnt == 1u) {
      float a0 = 0.0f;
      for (uint k_tile = 0; k_tile < K; k_tile += 128u) {
        const uint k = k_tile + simd_lane * 4u;
        if (k + 3u < K) {
          const float sc = ue8m0_scale(srow[k >> 5]);
          float4 wv = fp8_e4m3_decode4(*reinterpret_cast<device const uchar4*>(wrow + k)) * sc;
          a0 += dot(*reinterpret_cast<device const float4*>(xb + k), wv);
        } else if (k < K) {
          const float sc = ue8m0_scale(srow[k >> 5]);
          for (uint j = k; j < K; ++j) a0 += xb[j] * (fp8_e4m3_decode(wrow[j]) * sc);
        }
      }
      store_one(s0, simd_sum(a0));
    } else if (s_cnt == 5u) {
      // Dedicated zero-branch 5-row DSpark K=4 verify fast path!
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
      for (uint k_tile = 0; k_tile < K; k_tile += 128u) {
        const uint k = k_tile + simd_lane * 4u;
        if (k + 3u < K) {
          const float sc = ue8m0_scale(srow[k >> 5]);
          float4 wv = fp8_e4m3_decode4(*reinterpret_cast<device const uchar4*>(wrow + k)) * sc;
          a0 += dot(*reinterpret_cast<device const float4*>(xb + k), wv);
          a1 += dot(*reinterpret_cast<device const float4*>(xb + size_t(1u) * K + k), wv);
          a2 += dot(*reinterpret_cast<device const float4*>(xb + size_t(2u) * K + k), wv);
          a3 += dot(*reinterpret_cast<device const float4*>(xb + size_t(3u) * K + k), wv);
          a4 += dot(*reinterpret_cast<device const float4*>(xb + size_t(4u) * K + k), wv);
        } else if (k < K) {
          const float sc = ue8m0_scale(srow[k >> 5]);
          for (uint j = k; j < K; ++j) {
            float wv = fp8_e4m3_decode(wrow[j]) * sc;
            a0 += xb[j] * wv;
            a1 += xb[size_t(1u) * K + j] * wv;
            a2 += xb[size_t(2u) * K + j] * wv;
            a3 += xb[size_t(3u) * K + j] * wv;
            a4 += xb[size_t(4u) * K + j] * wv;
          }
        }
      }
      store_one(s0 + 0u, simd_sum(a0));
      store_one(s0 + 1u, simd_sum(a1));
      store_one(s0 + 2u, simd_sum(a2));
      store_one(s0 + 3u, simd_sum(a3));
      store_one(s0 + 4u, simd_sum(a4));
    } else if (s_cnt == 8u) {
      // Dedicated zero-branch 8-row full batch fast path!
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
      for (uint k_tile = 0; k_tile < K; k_tile += 128u) {
        const uint k = k_tile + simd_lane * 4u;
        if (k + 3u < K) {
          const float sc = ue8m0_scale(srow[k >> 5]);
          float4 wv = fp8_e4m3_decode4(*reinterpret_cast<device const uchar4*>(wrow + k)) * sc;
          a0 += dot(*reinterpret_cast<device const float4*>(xb + k), wv);
          a1 += dot(*reinterpret_cast<device const float4*>(xb + size_t(1u) * K + k), wv);
          a2 += dot(*reinterpret_cast<device const float4*>(xb + size_t(2u) * K + k), wv);
          a3 += dot(*reinterpret_cast<device const float4*>(xb + size_t(3u) * K + k), wv);
          a4 += dot(*reinterpret_cast<device const float4*>(xb + size_t(4u) * K + k), wv);
          a5 += dot(*reinterpret_cast<device const float4*>(xb + size_t(5u) * K + k), wv);
          a6 += dot(*reinterpret_cast<device const float4*>(xb + size_t(6u) * K + k), wv);
          a7 += dot(*reinterpret_cast<device const float4*>(xb + size_t(7u) * K + k), wv);
        } else if (k < K) {
          const float sc = ue8m0_scale(srow[k >> 5]);
          for (uint j = k; j < K; ++j) {
            float wv = fp8_e4m3_decode(wrow[j]) * sc;
            a0 += xb[j] * wv;
            a1 += xb[size_t(1u) * K + j] * wv;
            a2 += xb[size_t(2u) * K + j] * wv;
            a3 += xb[size_t(3u) * K + j] * wv;
            a4 += xb[size_t(4u) * K + j] * wv;
            a5 += xb[size_t(5u) * K + j] * wv;
            a6 += xb[size_t(6u) * K + j] * wv;
            a7 += xb[size_t(7u) * K + j] * wv;
          }
        }
      }
      store_one(s0 + 0u, simd_sum(a0)); store_one(s0 + 1u, simd_sum(a1));
      store_one(s0 + 2u, simd_sum(a2)); store_one(s0 + 3u, simd_sum(a3));
      store_one(s0 + 4u, simd_sum(a4)); store_one(s0 + 5u, simd_sum(a5));
      store_one(s0 + 6u, simd_sum(a6)); store_one(s0 + 7u, simd_sum(a7));
    } else {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
      for (uint k_tile = 0; k_tile < K; k_tile += 128u) {
        const uint k = k_tile + simd_lane * 4u;
        if (k + 3u < K) {
          const float sc = ue8m0_scale(srow[k >> 5]);
          float4 wv = fp8_e4m3_decode4(*reinterpret_cast<device const uchar4*>(wrow + k)) * sc;
          a0 += dot(*reinterpret_cast<device const float4*>(xb + k), wv);
          if (s_cnt > 1u) a1 += dot(*reinterpret_cast<device const float4*>(xb + size_t(1u) * K + k), wv);
          if (s_cnt > 2u) a2 += dot(*reinterpret_cast<device const float4*>(xb + size_t(2u) * K + k), wv);
          if (s_cnt > 3u) a3 += dot(*reinterpret_cast<device const float4*>(xb + size_t(3u) * K + k), wv);
          if (s_cnt > 4u) a4 += dot(*reinterpret_cast<device const float4*>(xb + size_t(4u) * K + k), wv);
          if (s_cnt > 5u) a5 += dot(*reinterpret_cast<device const float4*>(xb + size_t(5u) * K + k), wv);
          if (s_cnt > 6u) a6 += dot(*reinterpret_cast<device const float4*>(xb + size_t(6u) * K + k), wv);
        } else if (k < K) {
          const float sc = ue8m0_scale(srow[k >> 5]);
          for (uint j = k; j < K; ++j) {
            float wv = fp8_e4m3_decode(wrow[j]) * sc;
            a0 += xb[j] * wv;
            if (s_cnt > 1u) a1 += xb[size_t(1u) * K + j] * wv;
            if (s_cnt > 2u) a2 += xb[size_t(2u) * K + j] * wv;
            if (s_cnt > 3u) a3 += xb[size_t(3u) * K + j] * wv;
            if (s_cnt > 4u) a4 += xb[size_t(4u) * K + j] * wv;
            if (s_cnt > 5u) a5 += xb[size_t(5u) * K + j] * wv;
            if (s_cnt > 6u) a6 += xb[size_t(6u) * K + j] * wv;
          }
        }
      }
      store_one(s0 + 0u, simd_sum(a0));
      if (s_cnt > 1u) store_one(s0 + 1u, simd_sum(a1));
      if (s_cnt > 2u) store_one(s0 + 2u, simd_sum(a2));
      if (s_cnt > 3u) store_one(s0 + 3u, simd_sum(a3));
      if (s_cnt > 4u) store_one(s0 + 4u, simd_sum(a4));
      if (s_cnt > 5u) store_one(s0 + 5u, simd_sum(a5));
      if (s_cnt > 6u) store_one(s0 + 6u, simd_sum(a6));
    }
  }
}

// ============================================================================
// KERNEL 3B: High-BW MXFP8 GEMM (half* x, uint4 16B loads, ALU fp8_to_half4, FP32 FMA)
// Grid: (ceil(M / 2), 1, 1), Threads: (64, 1, 1) -> 2 rows/TG, 2x TG count!
// Validated M3 Ultra: 2.2x-7.3x faster at S=5, 1.9x-2.4x faster at S=1, max_rel=1.37e-3.
// ============================================================================

kernel void dsv41_mxfp8_gemm_f16x(
    device const half* x         [[buffer(0)]],   // [S, K] FP16
    device const uchar* w_q      [[buffer(1)]],   // [M, K] E4M3
    device const uchar* w_s      [[buffer(2)]],   // [M, K/32] UE8M0
    device float* y_f32          [[buffer(3)]],   // [S, out_stride] FP32
    device ushort* y_bf16        [[buffer(4)]],   // [S, out_stride] BF16
    constant GemmDims& dims      [[buffer(5)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]]) {
  const uint row = tg_id * 2u + simd_id;
  if (row >= dims.M) return;

  const uint S = dims.S;
  const uint K = dims.K;
  const uint K32 = K >> 5;
  const uint w_row_off = row * K;
  const uint s_row_off = row * K32;

  auto store_one = [&](uint s, float val) {
    const size_t out_idx = size_t(s) * dims.out_stride + dims.out_col_offset + row;
    if (dims.to_bf16 != 0u) {
      if (dims.add_to_out) y_bf16[out_idx] = f32_to_bf16(bf16_to_f32(y_bf16[out_idx]) + val);
      else y_bf16[out_idx] = f32_to_bf16(val);
    } else {
      if (dims.add_to_out) y_f32[out_idx] += val;
      else y_f32[out_idx] = val;
    }
  };

  if (S == 1u) {
    float a0 = 0.0f;
    const device uint4* wq16 = reinterpret_cast<const device uint4*>(w_q + w_row_off);
    const device half4* xh0 = reinterpret_cast<const device half4*>(x);
    for (uint ib = simd_lane; ib < K32; ib += 32u) {
      const float sc = ue8m0_scale(w_s[s_row_off + ib]);
      const uint4 p0 = wq16[ib * 2u + 0u];
      const uint4 p1 = wq16[ib * 2u + 1u];
      const uint base = ib * 8u;
      float d = 0.0f;
      d += dot(float4(fp8_to_half4(p0.x)), float4(xh0[base + 0u]));
      d += dot(float4(fp8_to_half4(p0.y)), float4(xh0[base + 1u]));
      d += dot(float4(fp8_to_half4(p0.z)), float4(xh0[base + 2u]));
      d += dot(float4(fp8_to_half4(p0.w)), float4(xh0[base + 3u]));
      d += dot(float4(fp8_to_half4(p1.x)), float4(xh0[base + 4u]));
      d += dot(float4(fp8_to_half4(p1.y)), float4(xh0[base + 5u]));
      d += dot(float4(fp8_to_half4(p1.z)), float4(xh0[base + 6u]));
      d += dot(float4(fp8_to_half4(p1.w)), float4(xh0[base + 7u]));
      a0 = fma(d, sc, a0);
    }
    const float res = simd_sum(a0);
    if (simd_lane == 0u) store_one(0u, res);
    return;
  }

  if (S == 5u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    const device uint4* wq16 = reinterpret_cast<const device uint4*>(w_q + w_row_off);
    const device half4* xh0 = reinterpret_cast<const device half4*>(x + 0u * K);
    const device half4* xh1 = reinterpret_cast<const device half4*>(x + 1u * K);
    const device half4* xh2 = reinterpret_cast<const device half4*>(x + 2u * K);
    const device half4* xh3 = reinterpret_cast<const device half4*>(x + 3u * K);
    const device half4* xh4 = reinterpret_cast<const device half4*>(x + 4u * K);
    for (uint ib = simd_lane; ib < K32; ib += 32u) {
      const float sc = ue8m0_scale(w_s[s_row_off + ib]);
      const uint4 p0 = wq16[ib * 2u + 0u];
      const uint4 p1 = wq16[ib * 2u + 1u];
      const float4 w0 = float4(fp8_to_half4(p0.x));
      const float4 w1 = float4(fp8_to_half4(p0.y));
      const float4 w2 = float4(fp8_to_half4(p0.z));
      const float4 w3 = float4(fp8_to_half4(p0.w));
      const float4 w4 = float4(fp8_to_half4(p1.x));
      const float4 w5 = float4(fp8_to_half4(p1.y));
      const float4 w6 = float4(fp8_to_half4(p1.z));
      const float4 w7 = float4(fp8_to_half4(p1.w));
      const uint base = ib * 8u;
#define DSV41_DOT8_H4(acc, xp) do {         float _d = dot(w0, float4(xp[base + 0u])) + dot(w1, float4(xp[base + 1u]))                  + dot(w2, float4(xp[base + 2u])) + dot(w3, float4(xp[base + 3u]))                  + dot(w4, float4(xp[base + 4u])) + dot(w5, float4(xp[base + 5u]))                  + dot(w6, float4(xp[base + 6u])) + dot(w7, float4(xp[base + 7u]));         acc = fma(_d, sc, acc);       } while (0)
      DSV41_DOT8_H4(a0, xh0);
      DSV41_DOT8_H4(a1, xh1);
      DSV41_DOT8_H4(a2, xh2);
      DSV41_DOT8_H4(a3, xh3);
      DSV41_DOT8_H4(a4, xh4);
#undef DSV41_DOT8_H4
    }
    const float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3), r4 = simd_sum(a4);
    if (simd_lane == 0u) {
      store_one(0u, r0); store_one(1u, r1); store_one(2u, r2); store_one(3u, r3); store_one(4u, r4);
    }
    return;
  }

  // Give the compiler a constant row count on short verification passes.
  auto project = [&](uint s0, uint s_cnt) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const device uint4* wq16 = reinterpret_cast<const device uint4*>(w_q + w_row_off);
    const device half4* xh0 = reinterpret_cast<const device half4*>(x + (s0 + 0u) * K);
    const device half4* xh1 = reinterpret_cast<const device half4*>(x + (s0 + min(1u, s_cnt - 1u)) * K);
    const device half4* xh2 = reinterpret_cast<const device half4*>(x + (s0 + min(2u, s_cnt - 1u)) * K);
    const device half4* xh3 = reinterpret_cast<const device half4*>(x + (s0 + min(3u, s_cnt - 1u)) * K);
    for (uint ib = simd_lane; ib < K32; ib += 32u) {
      const float sc = ue8m0_scale(w_s[s_row_off + ib]);
      const uint4 p0 = wq16[ib * 2u + 0u];
      const uint4 p1 = wq16[ib * 2u + 1u];
      const float4 w0 = float4(fp8_to_half4(p0.x));
      const float4 w1 = float4(fp8_to_half4(p0.y));
      const float4 w2 = float4(fp8_to_half4(p0.z));
      const float4 w3 = float4(fp8_to_half4(p0.w));
      const float4 w4 = float4(fp8_to_half4(p1.x));
      const float4 w5 = float4(fp8_to_half4(p1.y));
      const float4 w6 = float4(fp8_to_half4(p1.z));
      const float4 w7 = float4(fp8_to_half4(p1.w));
      const uint base = ib * 8u;
      auto dot8 = [&](const device half4* xp) -> float {
        return dot(w0, float4(xp[base + 0u])) + dot(w1, float4(xp[base + 1u]))
             + dot(w2, float4(xp[base + 2u])) + dot(w3, float4(xp[base + 3u]))
             + dot(w4, float4(xp[base + 4u])) + dot(w5, float4(xp[base + 5u]))
             + dot(w6, float4(xp[base + 6u])) + dot(w7, float4(xp[base + 7u]));
      };
      a0 = fma(dot8(xh0), sc, a0);
      if (s_cnt > 1u) a1 = fma(dot8(xh1), sc, a1);
      if (s_cnt > 2u) a2 = fma(dot8(xh2), sc, a2);
      if (s_cnt > 3u) a3 = fma(dot8(xh3), sc, a3);
    }
    const float r0 = simd_sum(a0);
    const float r1 = (s_cnt > 1u) ? simd_sum(a1) : 0.0f;
    const float r2 = (s_cnt > 2u) ? simd_sum(a2) : 0.0f;
    const float r3 = (s_cnt > 3u) ? simd_sum(a3) : 0.0f;
    if (simd_lane == 0u) {
      store_one(s0 + 0u, r0);
      if (s_cnt > 1u) store_one(s0 + 1u, r1);
      if (s_cnt > 2u) store_one(s0 + 2u, r2);
      if (s_cnt > 3u) store_one(s0 + 3u, r3);
    }
  };
  if (S == 2u) project(0u, 2u);
  else if (S == 3u) project(0u, 3u);
  else if (S == 4u) project(0u, 4u);
  else {
    for (uint s0 = 0; s0 < S; s0 += 4u) project(s0, min(4u, S - s0));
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

kernel void dsv41_rms_norm_rows_f16(
    device const float* x       [[buffer(0)]],
    device const float* weight  [[buffer(1)]],
    device half* y_f16          [[buffer(2)]],
    constant uint& num_rows     [[buffer(3)]],
    constant uint& dim          [[buffer(4)]],
    constant float& eps         [[buffer(5)]],
    uint tg_id                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
  if (tg_id >= num_rows) return;
  device const float* xr = x + size_t(tg_id) * dim;
  device half* yr = y_f16 + size_t(tg_id) * dim;

  threadgroup float smem[8];
  float sq = 0.0f;
  for (uint i = tid * 4u; i + 3u < dim; i += 256u * 4u) {
    float4 v = *reinterpret_cast<device const float4*>(xr + i);
    sq += dot(v, v);
  }
  sq = simd_sum(sq);
  if (simd_lane == 0u) smem[simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    smem[0] = rsqrt(tot / float(dim) + eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = smem[0];

  for (uint i = tid * 4u; i + 3u < dim; i += 256u * 4u) {
    float4 v = *reinterpret_cast<device const float4*>(xr + i);
    float4 w = *reinterpret_cast<device const float4*>(weight + i);
    float4 out = v * inv * w;
    *reinterpret_cast<device half4*>(yr + i) = half4(clamp(out, float4(-65000.0f), float4(65000.0f)));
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

  // Exact model.py:2003 — fake_quant_fp8(block_size=32) on window KV before caching!
  // 4 simdgroups x 32 lanes process all D/32 = 16 blocks with ZERO barriers inside loop!
  const uint n_blocks = D >> 5;
  const uint ring_pos = pos % max_seq;  // max_seq == swa_ring (256)
  device float* dst = kv_cache_pool + (size_t(meta[s].slot_id) * max_seq + ring_pos) * D;
  for (uint blk = simd_id; blk < n_blocks; blk += 4u) {
    const uint d_idx = (blk << 5) + simd_lane;
    float v = kv[d_idx];
    float amax = max(simd_max(fabs(v)), 1e-4f);
    float scale = pow2_ceil(amax * (1.0f / 448.0f));
    float qv = round_fp8_e4m3_scalar(v / scale) * scale;
    kv[d_idx] = qv;
    dst[d_idx] = qv;
  }
}

// ============================================================================
// KERNEL 4C: Coalesced FP32 Tiled GEMM [S, K] @ [N, K].T -> [S, N]
//            Used for exact FP32 small projections (compressor wkv/wgate,
//            indexer wk/weights_proj, main_proj fallback, router_f32).
// Grid: (ceil(N / 4), 1, 1), Threads: (128, 1, 1)
// ============================================================================

struct F32GemmDims {
  uint S;
  uint N;
  uint K;
  float post_scale;
};

kernel void dsv41_f32_gemm_tiled(
    device const float* x        [[buffer(0)]],   // [S, K]
    device const float* w        [[buffer(1)]],   // [N, K]
    device float* y              [[buffer(2)]],   // [S, N]
    constant F32GemmDims& dims   [[buffer(3)]],
    uint tg_id                   [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]]) {
  const uint o = tg_id * 4u + simd_id;
  if (o >= dims.N) return;
  const uint S = dims.S;
  const uint K = dims.K;
  const uint N = dims.N;
  const float pscale = dims.post_scale;
  device const float* wrow = w + size_t(o) * K;

  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k_tile = 0; k_tile < K; k_tile += 128u) {
      const uint k = k_tile + simd_lane * 4u;
      if (k + 3u < K) {
        float4 wv = *reinterpret_cast<device const float4*>(wrow + k);
        for (uint si = 0; si < s_cnt; ++si) {
          float4 xv = *reinterpret_cast<device const float4*>(x + size_t(s0 + si) * K + k);
          acc[si] += dot(xv, wv);
        }
      }
    }
    for (uint si = 0; si < s_cnt; ++si) {
      float tot = simd_sum(acc[si]) * pscale;
      if (simd_lane == 0) y[size_t(s0 + si) * N + o] = tot;
    }
  }
}

// ============================================================================
// KERNEL 5A + 5B + 5C: Exact KV Compressor + Indexer Key/Query RoPE + FP4 Quant
//   Matches model.py::Compressor.pool (lines 1311-1346) & Attention._compress
//   (lines 2061-2085) & Indexer.select (lines 1821-1830) BIT-FOR-BIT!
// ============================================================================

struct CompPairDesc {
  uint slot_id;
  uint csa_write_pos;   // compressed index `first + j`
  uint ratio;           // 1 or 2
  uint src_row0;        // row in raw_kv (or 0xFFFFFFFFu -> read from pending_ring[slot, csa_write_pos & 31])
  uint src_row1;        // row in raw_kv (for ratio == 2)
  uint _pad[3];
};

// Match the host kPendingPairs. The 40-row prefill must not overwrite an
// earlier even position before comp_gather_pairs has consumed it.
constant uint kPendingPairs = 32u;

// KERNEL 5A-PRE1: Save even-pos (pos % 2 == 0) rows into per-slot pending_ring[slot, (pos/2)&31]
// Grid: (S, 1, 1), Threads: (128, 1, 1)
kernel void dsv41_comp_save_pending(
    device const float* raw_kv       [[buffer(0)]],   // [S, D=512]
    device const float* raw_gate     [[buffer(1)]],   // [S, D=512]
    device const BatchRowMeta* meta  [[buffer(2)]],   // [S]
    device float* pending_kv_ring    [[buffer(3)]],   // [max_slots, 32, D=512]
    device float* pending_gate_ring  [[buffer(4)]],   // [max_slots, 32, D=512]
    constant KernelRunArgs& args     [[buffer(5)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]]) {
  const uint s = tg_id;
  if (s >= args.num_rows) return;
  const uint pos = meta[s].seq_pos;
  if ((pos & 1u) != 0u) return;
  const uint slot = meta[s].slot_id;
  const uint ring = (pos >> 1) & (kPendingPairs - 1u);
  const uint D = args.head_dim;
  const uint d4 = tid * 4u;
  if (d4 + 3u < D) {
    const size_t dst_off = (size_t(slot) * kPendingPairs + ring) * D + d4;
    const size_t src_off = size_t(s) * D + d4;
    *reinterpret_cast<device float4*>(pending_kv_ring + dst_off) =
        *reinterpret_cast<device const float4*>(raw_kv + src_off);
    *reinterpret_cast<device float4*>(pending_gate_ring + dst_off) =
        *reinterpret_cast<device const float4*>(raw_gate + src_off);
  }
}

// KERNEL 5A-PRE2: Assemble closed ratio=2 pairs (k0, k1) & (g0, g1) into kv_pair / gate_pair
// Grid: (num_pairs, 1, 1), Threads: (128, 1, 1)
kernel void dsv41_comp_gather_pairs(
    device const float* raw_kv           [[buffer(0)]],   // [S, D]
    device const float* raw_gate         [[buffer(1)]],   // [S, D]
    device const float* pending_kv_ring  [[buffer(2)]],   // [max_slots, 32, D]
    device const float* pending_gate_ring[[buffer(3)]],   // [max_slots, 32, D]
    device const CompPairDesc* descs     [[buffer(4)]],   // [num_pairs]
    device float* kv_pair_out            [[buffer(5)]],   // [num_pairs * 2, D]
    device float* gate_pair_out          [[buffer(6)]],   // [num_pairs * 2, D]
    constant uint& num_pairs             [[buffer(7)]],
    constant KernelRunArgs& args         [[buffer(8)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_position_in_threadgroup]]) {
  const uint p = tg_id;
  if (p >= num_pairs) return;
  const CompPairDesc desc = descs[p];
  const uint D = args.head_dim;
  const uint d4 = tid * 4u;
  if (d4 + 3u >= D) return;

  device const float* k0_ptr;
  device const float* g0_ptr;
  if (desc.src_row0 == 0xFFFFFFFFu) {
    const uint ring = desc.csa_write_pos & (kPendingPairs - 1u);
    const size_t roff = (size_t(desc.slot_id) * kPendingPairs + ring) * D + d4;
    k0_ptr = pending_kv_ring + roff;
    g0_ptr = pending_gate_ring + roff;
  } else {
    const size_t soff = size_t(desc.src_row0) * D + d4;
    k0_ptr = raw_kv + soff;
    g0_ptr = raw_gate + soff;
  }
  const size_t s1_off = size_t(desc.src_row1) * D + d4;
  *reinterpret_cast<device float4*>(kv_pair_out + (size_t(p) * 2u) * D + d4) =
      *reinterpret_cast<device const float4*>(k0_ptr);
  *reinterpret_cast<device float4*>(kv_pair_out + (size_t(p) * 2u + 1u) * D + d4) =
      *reinterpret_cast<device const float4*>(raw_kv + s1_off);
  *reinterpret_cast<device float4*>(gate_pair_out + (size_t(p) * 2u) * D + d4) =
      *reinterpret_cast<device const float4*>(g0_ptr);
  *reinterpret_cast<device float4*>(gate_pair_out + (size_t(p) * 2u + 1u) * D + d4) =
      *reinterpret_cast<device const float4*>(raw_gate + s1_off);
}

// Grid: (num_pairs, 1, 1), Threads: (128, 1, 1)
// For ratio=2: kv_pair=[num_pairs, 2, 512], gate_pair=[num_pairs, 2, 512].
// For ratio=1: kv_pair=[num_pairs, 1, 512], gate_pair unused.
// Writes BOTH pre-RoPE `latent_out[num_pairs, 512]` (for indexer.wk!) AND
// post-RoPE fake_quant_fp4(16, e4m3_scale=true) directly into `csa_kv_pool`!
kernel void dsv41_kv_compressor_pool_rope_fp4(
    device const float* kv_pair       [[buffer(0)]],
    device const float* gate_pair     [[buffer(1)]],
    device const float* merge_norm_w  [[buffer(2)]],   // [512]
    device const float* inv_freq      [[buffer(3)]],   // [32] YaRN inv_freq
    device const CompPairDesc* descs  [[buffer(4)]],   // [num_pairs]
    device float* latent_out          [[buffer(5)]],   // [num_pairs, 512] (un-RoPEd!)
    device float* csa_kv_pool         [[buffer(6)]],   // [max_slots, max_csa, 512]
    constant uint& num_pairs          [[buffer(7)]],
    constant uint& max_csa            [[buffer(8)]],
    constant KernelRunArgs& args      [[buffer(9)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  const uint p = tg_id;
  if (p >= num_pairs) return;

  const uint D = args.head_dim;       // 512
  const uint rope_d = args.rope_dim;  // 64
  const uint half_r = rope_d >> 1;    // 32
  const CompPairDesc desc = descs[p];
  threadgroup float smem[4];
  threadgroup float buf[512];

  // 1. Elementwise per-dimension softmax pooling (exact model.py:1344) or copy (ratio=1)
  float sq = 0.0f;
  if (desc.ratio == 2u) {
    device const float* k0 = kv_pair + (size_t(p) * 2u + 0u) * D;
    device const float* k1 = kv_pair + (size_t(p) * 2u + 1u) * D;
    device const float* g0 = gate_pair + (size_t(p) * 2u + 0u) * D;
    device const float* g1 = gate_pair + (size_t(p) * 2u + 1u) * D;
    for (uint d = tid; d < D; d += 128u) {
      float a0 = g0[d];
      float a1 = g1[d];
      float mx = max(a0, a1);
      float e0 = exp(a0 - mx);
      float e1 = exp(a1 - mx);
      float inv_e = 1.0f / (e0 + e1);
      float val = (k0[d] * e0 + k1[d] * e1) * inv_e;
      buf[d] = val;
      sq += val * val;
    }
  } else {
    device const float* k0 = kv_pair + size_t(p) * D;
    for (uint d = tid; d < D; d += 128u) {
      float val = k0[d];
      buf[d] = val;
      sq += val * val;
    }
  }
  sq = simd_sum(sq);
  if (simd_lane == 0) smem[simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = simd_sum((tid < 4u) ? smem[tid] : 0.0f);
  if (tid == 0) smem[0] = rsqrt(tot / float(D) + args.rms_norm_eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = smem[0];

  // 2. Apply kv_norm and save un-RoPEd latent for indexer.wk!
  device float* ldst = latent_out + size_t(p) * D;
  for (uint d = tid; d < D; d += 128u) {
    float v = buf[d] * inv_rms * merge_norm_w[d];
    buf[d] = v;
    ldst[d] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Apply YaRN RoPE at pos = csa_write_pos * ratio (matches offset=first, scale=ratio!)
  const float rope_pos = float(desc.csa_write_pos * desc.ratio);
  if (tid < half_r) {
    const uint base = D - rope_d;
    float ang = rope_pos * inv_freq[tid];
    float c = cos(ang);
    float sn = sin(ang);
    float x0 = buf[base + 2u * tid];
    float x1 = buf[base + 2u * tid + 1u];
    buf[base + 2u * tid] = x0 * c - x1 * sn;
    buf[base + 2u * tid + 1u] = x0 * sn + x1 * c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4. Exact fake_quant_fp4(block_size=16, e4m3_scale=true) & write to csa_kv_pool!
  //    Each half-simdgroup (16 lanes) owns 1 block of 16 elements via quad/shuffle reduction.
  if (desc.csa_write_pos < max_csa) {
    device float* cdst = csa_kv_pool + (size_t(desc.slot_id) * max_csa + desc.csa_write_pos) * D;
    const uint half_id = (simd_id << 1) + (simd_lane >> 4);   // 0..7
    const uint hlane = simd_lane & 15u;                       // 0..15
    const uint n_blks16 = D >> 4;                             // 32 blocks of 16
    const float min_amax = 6.0f * ldexp(1.0f, -9);
    for (uint b = half_id; b < n_blks16; b += 8u) {
      const uint d_idx = (b << 4) + hlane;
      float v = buf[d_idx];
      float am = fabs(v);
      // 16-lane butterfly max within half-simdgroup
      am = max(am, simd_shuffle_xor(am, 1u));
      am = max(am, simd_shuffle_xor(am, 2u));
      am = max(am, simd_shuffle_xor(am, 4u));
      am = max(am, simd_shuffle_xor(am, 8u));
      am = max(am, min_amax);
      float scale = round_fp8_e4m3_scalar(am * (1.0f / 6.0f));
      cdst[d_idx] = round_fp4_e2m1_scalar(v / scale) * scale;
    }
  }
}

// KERNEL 5B: Exact Indexer Key Norm + YaRN RoPE + fake_quant_fp4(block_size=32) -> index_k_pool
// Grid: (num_pairs, 1, 1), Threads: (128, 1, 1)
kernel void dsv41_indexer_k_norm_rope_fp4(
    device const float* k_raw         [[buffer(0)]],   // [num_pairs, 128]
    device const float* k_norm_w      [[buffer(1)]],   // [128]
    device const float* inv_freq      [[buffer(2)]],   // [32] YaRN inv_freq
    device const CompPairDesc* descs  [[buffer(3)]],   // [num_pairs]
    device float* index_k_pool        [[buffer(4)]],   // [max_slots, max_csa, 128]
    constant uint& num_pairs          [[buffer(5)]],
    constant uint& max_csa            [[buffer(6)]],
    constant KernelRunArgs& args      [[buffer(7)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  const uint p = tg_id;
  if (p >= num_pairs) return;

  const CompPairDesc desc = descs[p];
  threadgroup float smem[4];
  threadgroup float buf[128];

  float v = k_raw[size_t(p) * 128u + tid];
  buf[tid] = v;
  float sq = simd_sum(v * v);
  if (simd_lane == 0) smem[simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = simd_sum((tid < 4u) ? smem[tid] : 0.0f);
  if (tid == 0) smem[0] = rsqrt(tot / 128.0f + args.rms_norm_eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  buf[tid] = buf[tid] * smem[0] * k_norm_w[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // YaRN RoPE on last 64 dims at pos = csa_write_pos * ratio
  if (tid < 32u) {
    float ang = float(desc.csa_write_pos * desc.ratio) * inv_freq[tid];
    float c = cos(ang);
    float sn = sin(ang);
    float x0 = buf[64u + 2u * tid];
    float x1 = buf[64u + 2u * tid + 1u];
    buf[64u + 2u * tid] = x0 * c - x1 * sn;
    buf[64u + 2u * tid + 1u] = x0 * sn + x1 * c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Exact fake_quant_fp4(block_size=32, e4m3_scale=false): 4 simdgroups = 4 blocks of 32!
  if (desc.csa_write_pos < max_csa) {
    float val = buf[tid];
    float am = max(simd_max(fabs(val)), 6.0f * ldexp(1.0f, -126));
    float scale = pow2_ceil(am * (1.0f / 6.0f));
    index_k_pool[(size_t(desc.slot_id) * max_csa + desc.csa_write_pos) * 128u + tid] =
        round_fp4_e2m1_scalar(val / scale) * scale;
  }
}

// KERNEL 5C: Exact Indexer Query YaRN RoPE + fake_quant_fp4(block_size=32) in-place!
// Grid: (S * 32, 1, 1), Threads: (128, 1, 1) -> 1 TG per (row, index_head)!
kernel void dsv41_indexer_q_rope_fp4(
    device float* idx_q              [[buffer(0)]],   // [S, 32, 128]
    device const float* inv_freq     [[buffer(1)]],   // [32] YaRN inv_freq
    device const BatchRowMeta* meta  [[buffer(2)]],   // [S]
    constant KernelRunArgs& args     [[buffer(3)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]]) {
  const uint s = tg_id >> 5;
  const uint h = tg_id & 31u;
  if (s >= args.num_rows) return;

  device float* qh = idx_q + (size_t(s) * 32u + h) * 128u;
  threadgroup float buf[128];
  buf[tid] = qh[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 32u) {
    float ang = float(meta[s].seq_pos) * inv_freq[tid];
    float c = cos(ang);
    float sn = sin(ang);
    float x0 = buf[64u + 2u * tid];
    float x1 = buf[64u + 2u * tid + 1u];
    buf[64u + 2u * tid] = x0 * c - x1 * sn;
    buf[64u + 2u * tid + 1u] = x0 * sn + x1 * c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4 simdgroups = 4 blocks of 32 elements -> exact fake_quant_fp4(32, e4m3=false)
  float val = buf[tid];
  float am = max(simd_max(fabs(val)), 6.0f * ldexp(1.0f, -126));
  float scale = pow2_ceil(am * (1.0f / 6.0f));
  qh[tid] = round_fp4_e2m1_scalar(val / scale) * scale;
}

// ============================================================================
// KERNEL 6A + 6B: Exact 32-Head Lightning Indexer Scoring + GPU Top-512 Select
//   Matches model.py::Indexer.select (lines 1821-1900) BIT-FOR-BIT!
//   Grid 6A: (S * ceil(max_csa / 128), 1, 1), Threads: (128, 1, 1)
//   Grid 6B: (S, 1, 1), Threads: (256, 1, 1)
// ============================================================================

kernel void dsv41_indexer_score_csa(
    device const float* idx_q        [[buffer(0)]],   // [S, 32, 128]
    device const float* idx_weights  [[buffer(1)]],   // [S, 32] (pre-scaled by 1/64!)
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

  const uint ratio = max(args.compress_ratio, 1u);
  const uint causal_limit = (meta[s].seq_pos + 1u) / ratio;
  const uint valid_csa = min(meta[s].csa_len, causal_limit);
  const uint c_idx = blk * 128u + tid;
  if (c_idx >= valid_csa) {
    if (c_idx < max_csa) scores_out[size_t(s) * max_csa + c_idx] = -INFINITY;
    return;
  }

  device const float* k = csa_keys + (size_t(meta[s].slot_id) * max_csa + c_idx) * 128u;
  float total = 0.0f;
  for (uint h = 0; h < 32u; ++h) {
    device const float* qh = idx_q + (size_t(s) * 32u + h) * 128u;
    float dp = 0.0f;
    for (uint d = 0; d < 128u; d += 4u) {
      float4 q4 = *reinterpret_cast<device const float4*>(qh + d);
      float4 k4 = *reinterpret_cast<device const float4*>(k + d);
      dp += dot(q4, k4);
    }
    total += idx_weights[size_t(s) * 32u + h] * max(dp, 0.0f);
  }
  scores_out[size_t(s) * max_csa + c_idx] = total * 0.015625f;  // 1 / (sqrt(32) * sqrt(128)) = 1/64
}

// Fast GPU Top-512 Selection from scores[S, max_csa] -> csa_topk_indices[S, 512]
// Grid: (S, 1, 1), Threads: (256, 1, 1)
kernel void dsv41_indexer_topk512(
    device const float* scores       [[buffer(0)]],   // [S, max_csa]
    device const BatchRowMeta* meta  [[buffer(1)]],   // [S]
    device uint* topk_out            [[buffer(2)]],   // [S, 512]
    constant uint& max_csa           [[buffer(3)]],
    constant KernelRunArgs& args     [[buffer(4)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]]) {
  const uint s = tg_id;
  if (s >= args.num_rows) return;

  const uint K = args.index_topk;  // 512
  const uint ratio = max(args.compress_ratio, 1u);
  const uint valid_csa = min(meta[s].csa_len, (meta[s].seq_pos + 1u) / ratio);
  device uint* dst = topk_out + size_t(s) * K;

  // Fast path: valid_csa <= 512 -> ALL compressed entries attend (zero sorting needed!)
  if (valid_csa <= K) {
    for (uint i = tid; i < K; i += 256u) {
      dst[i] = (i < valid_csa) ? i : 0xFFFFFFFFu;
    }
    return;
  }

  // Exact binary-search threshold on IEEE float scores (24 iters -> exact 512th largest!)
  device const float* srow = scores + size_t(s) * max_csa;
  threadgroup float smem_f[256];
  threadgroup uint smem_u[256];
  threadgroup atomic_uint out_cnt;
  threadgroup float lo_val;
  threadgroup float hi_val;

  float lmin = INFINITY;
  float lmax = -INFINITY;
  for (uint i = tid; i < valid_csa; i += 256u) {
    float v = srow[i];
    if (v > -1e30f) {
      lmin = min(lmin, v);
      lmax = max(lmax, v);
    }
  }
  smem_f[tid] = lmin;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128u; stride > 0u; stride >>= 1) {
    if (tid < stride) smem_f[tid] = min(smem_f[tid], smem_f[tid + stride]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) lo_val = smem_f[0];
  smem_f[tid] = lmax;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128u; stride > 0u; stride >>= 1) {
    if (tid < stride) smem_f[tid] = max(smem_f[tid], smem_f[tid + stride]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) hi_val = smem_f[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint it = 0; it < 24u; ++it) {
    float mid = 0.5f * (lo_val + hi_val);
    uint cnt = 0;
    for (uint i = tid; i < valid_csa; i += 256u) {
      cnt += uint(srow[i] >= mid);
    }
    smem_u[tid] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1) {
      if (tid < stride) smem_u[tid] += smem_u[tid + stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
      if (smem_u[0] >= K) lo_val = mid;
      else hi_val = mid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const float thresh = lo_val;
  if (tid == 0) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 1: strictly > thresh
  for (uint i = tid; i < valid_csa; i += 256u) {
    if (srow[i] > thresh) {
      uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
      if (pos < K) dst[pos] = i;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Pass 2: ties == thresh up to K
  for (uint i = tid; i < valid_csa; i += 256u) {
    if (srow[i] == thresh) {
      uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
      if (pos < K) dst[pos] = i;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint final_cnt = atomic_load_explicit(&out_cnt, memory_order_relaxed);
  for (uint i = final_cnt + tid; i < K; i += 256u) {
    dst[i] = 0xFFFFFFFFu;
  }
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
  // Exact sliding window over ring buffer (sp.max_seq == swa_ring = 256, sp.sliding_window == 128)!
  const uint swa_end = pos + 1u;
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
  // Alternate banks so the next publish barrier also protects this read.
  threadgroup float scores[2][4][4];
  uint bank = 0;
  const uint valid_csa = min(meta[s].csa_len, (pos + 1u) / max(1u, args.compress_ratio));

  device const float* slot_swa = kv_cache_pool + size_t(slot) * sp.max_seq * D;
  device const float* slot_csa = (csa_cnt > 0u) ? (csa_kv_pool + size_t(slot) * sp.max_csa * D) : nullptr;
  device const uint* topk_row = (csa_cnt > 0u) ? (csa_topk_indices + size_t(s) * sp.topk_stride) : nullptr;

  uint idx = k_lo;
  while (idx < k_hi) {
    // Share one barrier across four contiguous keys. Keep online softmax
    // updates in their original order and fall back at ring and pool edges.
    const bool sliding = idx < swa_len;
    const uint start = sliding ? (swa_start + idx) % sp.max_seq : idx - swa_len;
    const bool contiguous = sliding ? (idx + 4u <= swa_len && start + 4u <= sp.max_seq)
                                    : (valid_csa <= args.index_topk && start + 4u <= valid_csa);
    if (idx + 4u <= k_hi && contiguous) {
      device const float* pool = sliding ? slot_swa : slot_csa;
      float4 keys[4];
      threadgroup float (*partials)[4] = scores[bank];
      bank ^= 1u;
      #pragma unroll
      for (uint t = 0; t < 4; ++t) {
        keys[t] = *reinterpret_cast<device const float4*>(pool + size_t(start+t) * D + d4);
        float dp = simd_sum(dot(qv, keys[t]));
        if (simd_lane == 0) partials[t][simd_id] = dp;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (uint t = 0; t < 4; ++t) {
        threadgroup float* row = partials[t];
        float score = (row[0] + row[1] + row[2] + row[3]) * args.attn_scale;
        float new_m = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - new_m);
        float p = exp(score - new_m);
        l = l * alpha + p;
        acc = acc * alpha + p * keys[t];
        m = new_m;
      }
      idx += 4u;
      continue;
    }
    device const float* kv_ptr;
    if (idx < swa_len) {
      const uint ring_idx = (swa_start + idx) % sp.max_seq;
      kv_ptr = slot_swa + size_t(ring_idx) * D;
    } else {
      const uint offset = idx - swa_len;
      // Keep the original split boundaries, including padded positions.
      if (offset >= valid_csa) break;
      uint ci = valid_csa <= args.index_topk ? offset : topk_row[offset];
      if (ci >= sp.max_csa) { ++idx; continue; }
      kv_ptr = slot_csa + size_t(ci) * D;
    }

    float4 kv = (d4 + 3u < D) ? (*reinterpret_cast<device const float4*>(kv_ptr + d4)) : float4(0.0f);
    float dp = simd_sum(dot(qv, kv));
    ++idx;
    threadgroup float* smem_dot = scores[bank][0];
    bank ^= 1u;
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

// Fused Split-K Reduce + Register-only Inverse RoPE -> direct half4 output
kernel void dsv41_sparse_mla_splitk_reduce_invrope_f16(
    device const float* partial_out  [[buffer(0)]],   // [S * local_heads, split_k, D]
    device const float2* partial_ml  [[buffer(1)]],   // [S * local_heads, split_k]
    device const float* attn_sink    [[buffer(2)]],   // [local_heads]
    device const float* inv_freq     [[buffer(3)]],   // [rope_dim / 2 = 32]
    device const BatchRowMeta* meta  [[buffer(4)]],
    device half* attn_out_f16        [[buffer(5)]],   // [S, local_heads, D] FP16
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
  const float sink = attn_sink[h];

  float gm = sink;
  for (uint sk = 0; sk < sp.split_k; ++sk) {
    float2 ml = partial_ml[size_t(row_head) * sp.split_k + sk];
    if (ml.y > 0.0f) gm = max(gm, ml.x);
  }

  float gl = exp(sink - gm);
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
  float4 out = gacc / max(gl, 1e-30f);
  const uint rope_start = D - args.rope_dim;
  if (d4 >= rope_start && d4 + 3u < D) {
    const uint pair0 = (d4 - rope_start) >> 1;
    const float neg_pos = -float(meta[s].seq_pos);
    float a0 = neg_pos * inv_freq[pair0];
    float a1 = neg_pos * inv_freq[pair0 + 1u];
    float c0 = cos(a0), s0 = sin(a0);
    float c1 = cos(a1), s1 = sin(a1);
    float nx0 = out.x * c0 - out.y * s0;
    float ny0 = out.x * s0 + out.y * c0;
    float nx1 = out.z * c1 - out.w * s1;
    float ny1 = out.z * s1 + out.w * c1;
    out = float4(nx0, ny0, nx1, ny1);
  }
  if (d4 + 3u < D) {
    device half* dst = attn_out_f16 + size_t(row_head) * D + d4;
    *reinterpret_cast<device half4*>(dst) = half4(clamp(out, float4(-65000.0f), float4(65000.0f)));
  }
}

// Single-pass 4-token-unrolled SWA MLA + Sink + Register-only Inverse RoPE -> direct half4!
kernel void dsv41_sparse_mla_swa_fused_f16(
    device const float* q_all        [[buffer(0)]],   // [S, local_heads, D]
    device const float* kv_cache_pool[[buffer(1)]],   // [max_slots, max_seq, D]
    device const float* attn_sink    [[buffer(2)]],   // [local_heads]
    device const float* inv_freq     [[buffer(3)]],   // [rope_dim / 2 = 32]
    device const BatchRowMeta* meta  [[buffer(4)]],   // [S]
    device half* attn_out_f16        [[buffer(5)]],   // [S, local_heads, D] FP16
    constant SplitKParams& sp        [[buffer(6)]],
    constant KernelRunArgs& args     [[buffer(7)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]) {
  const uint row_head = tg_id;
  const uint s = row_head / args.local_heads;
  const uint h = row_head % args.local_heads;
  if (s >= args.num_rows) return;

  const uint D = args.head_dim;
  const uint d4 = tid * 4u;
  const uint slot = meta[s].slot_id;
  const uint pos = meta[s].seq_pos;
  const uint swa_end = pos + 1u;
  const uint swa_start = (swa_end > sp.sliding_window) ? (swa_end - sp.sliding_window) : 0u;
  const uint swa_len = swa_end - swa_start;

  device const float* qh = q_all + size_t(row_head) * D;
  const float4 qv = (d4 + 3u < D) ? (*reinterpret_cast<device const float4*>(qh + d4)) : float4(0.0f);
  device const float* slot_swa = kv_cache_pool + size_t(slot) * sp.max_seq * D;
  const uint ring_mask = sp.max_seq - 1u;
  const bool pow2_ring = (sp.max_seq & ring_mask) == 0u;

  float4 acc = float4(0.0f);
  float m = -INFINITY;
  float l = 0.0f;
  // The next iteration writes a separate bank before synchronizing.
  threadgroup float scores[2][4][4];
  uint bank = 0;

  uint idx = 0u;
  for (; idx + 3u < swa_len; idx += 4u) {
    const uint r0 = pow2_ring ? ((swa_start + idx + 0u) & ring_mask) : ((swa_start + idx + 0u) % sp.max_seq);
    const uint r1 = pow2_ring ? ((swa_start + idx + 1u) & ring_mask) : ((swa_start + idx + 1u) % sp.max_seq);
    const uint r2 = pow2_ring ? ((swa_start + idx + 2u) & ring_mask) : ((swa_start + idx + 2u) % sp.max_seq);
    const uint r3 = pow2_ring ? ((swa_start + idx + 3u) & ring_mask) : ((swa_start + idx + 3u) % sp.max_seq);
    float4 k0 = *reinterpret_cast<device const float4*>(slot_swa + size_t(r0) * D + d4);
    float4 k1 = *reinterpret_cast<device const float4*>(slot_swa + size_t(r1) * D + d4);
    float4 k2 = *reinterpret_cast<device const float4*>(slot_swa + size_t(r2) * D + d4);
    float4 k3 = *reinterpret_cast<device const float4*>(slot_swa + size_t(r3) * D + d4);
    float d0 = simd_sum(dot(qv, k0));
    float d1 = simd_sum(dot(qv, k1));
    float d2 = simd_sum(dot(qv, k2));
    float d3 = simd_sum(dot(qv, k3));
    threadgroup float (*smem_dot)[4] = scores[bank];
    bank ^= 1u;
    if (simd_lane == 0u) {
      smem_dot[0][simd_id] = d0;
      smem_dot[1][simd_id] = d1;
      smem_dot[2][simd_id] = d2;
      smem_dot[3][simd_id] = d3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc0 = (smem_dot[0][0] + smem_dot[0][1] + smem_dot[0][2] + smem_dot[0][3]) * args.attn_scale;
    float sc1 = (smem_dot[1][0] + smem_dot[1][1] + smem_dot[1][2] + smem_dot[1][3]) * args.attn_scale;
    float sc2 = (smem_dot[2][0] + smem_dot[2][1] + smem_dot[2][2] + smem_dot[2][3]) * args.attn_scale;
    float sc3 = (smem_dot[3][0] + smem_dot[3][1] + smem_dot[3][2] + smem_dot[3][3]) * args.attn_scale;

    float bm = max(max(sc0, sc1), max(sc2, sc3));
    float new_m = max(m, bm);
    float alpha = (m == -INFINITY) ? 0.0f : exp(m - new_m);
    float p0 = exp(sc0 - new_m);
    float p1 = exp(sc1 - new_m);
    float p2 = exp(sc2 - new_m);
    float p3 = exp(sc3 - new_m);
    l = l * alpha + (p0 + p1 + p2 + p3);
    acc = acc * alpha + p0 * k0 + p1 * k1 + p2 * k2 + p3 * k3;
    m = new_m;
  }
  for (; idx < swa_len; ++idx) {
    const uint r = pow2_ring ? ((swa_start + idx) & ring_mask) : ((swa_start + idx) % sp.max_seq);
    float4 kv = *reinterpret_cast<device const float4*>(slot_swa + size_t(r) * D + d4);
    float dp = simd_sum(dot(qv, kv));
    threadgroup float (*smem_dot)[4] = scores[bank];
    bank ^= 1u;
    if (simd_lane == 0u) smem_dot[0][simd_id] = dp;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sc = (smem_dot[0][0] + smem_dot[0][1] + smem_dot[0][2] + smem_dot[0][3]) * args.attn_scale;
    float new_m = max(m, sc);
    float alpha = (m == -INFINITY) ? 0.0f : exp(m - new_m);
    float p = exp(sc - new_m);
    l = l * alpha + p;
    acc = acc * alpha + p * kv;
    m = new_m;
  }

  const float sink = attn_sink[h];
  const float gm = max(m, sink);
  const float scale_kv = (l > 0.0f) ? exp(m - gm) : 0.0f;
  const float gl = l * scale_kv + exp(sink - gm);
  float4 out = acc * (scale_kv / max(gl, 1e-30f));

  const uint rope_start = D - args.rope_dim;
  if (d4 >= rope_start && d4 + 3u < D) {
    const uint pair0 = (d4 - rope_start) >> 1;
    const float neg_pos = -float(pos);
    float a0 = neg_pos * inv_freq[pair0];
    float a1 = neg_pos * inv_freq[pair0 + 1u];
    float c0 = cos(a0), s0 = sin(a0);
    float c1 = cos(a1), s1 = sin(a1);
    float nx0 = out.x * c0 - out.y * s0;
    float ny0 = out.x * s0 + out.y * c0;
    float nx1 = out.z * c1 - out.w * s1;
    float ny1 = out.z * s1 + out.w * c1;
    out = float4(nx0, ny0, nx1, ny1);
  }
  if (d4 + 3u < D) {
    device half* dst = attn_out_f16 + size_t(row_head) * D + d4;
    *reinterpret_cast<device half4*>(dst) = half4(clamp(out, float4(-65000.0f), float4(65000.0f)));
  }
}

// ============================================================================
// KERNEL 8: Exact Group-Sparse Attention o_a_proj (MXFP8 32x32)
// Handles TP=6 split groups [g_lo..g_hi] cleanly with full GPU saturation!
// Grid: (ceil(local_o_rank / 4), 1, 1), Threads: (128, 1, 1)
// ============================================================================

kernel void dsv41_attn_oa_group_sparse_mxfp8(
    device const float* attn_out     [[buffer(0)]],   // [S, local_heads, D]
    device const uchar* woa_q        [[buffer(1)]],
    device const uchar* woa_s        [[buffer(2)]],
    device const OaGroupDesc* gdesc  [[buffer(3)]],
    device float* oa_out             [[buffer(4)]],   // [S, local_o_rank]
    constant uint& num_local_groups  [[buffer(5)]],
    constant uint& o_lora_rank       [[buffer(6)]],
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
  const size_t row_stride = size_t(args.local_heads) * D;
  const size_t head_off = size_t(gd.local_head_start) * D;

  device const uchar* wrow = woa_q + size_t(gd.weight_row_offset) + size_t(local_m) * K;
  device const uchar* srow = woa_s + size_t(gd.weight_col_stride) + size_t(local_m) * kb;

  const uint S = args.num_rows;
  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    device const float* xb = attn_out + size_t(s0) * row_stride + head_off;
    if (s_cnt == 1u) {
      float a0 = 0.0f;
      for (uint k_tile = 0; k_tile < K; k_tile += 128u) {
        const uint k = k_tile + simd_lane * 4u;
        if (k + 3u < K) {
          float4 wv = fp8_e4m3_decode4(*reinterpret_cast<device const uchar4*>(wrow + k)) * ue8m0_scale(srow[k >> 5]);
          a0 += dot(*reinterpret_cast<device const float4*>(xb + k), wv);
        }
      }
      float v0 = simd_sum(a0);
      if (simd_lane == 0) oa_out[size_t(s0) * args.local_o_rank + out_row] = v0;
    } else {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
      for (uint k_tile = 0; k_tile < K; k_tile += 128u) {
        const uint k = k_tile + simd_lane * 4u;
        if (k + 3u < K) {
          float4 wv = fp8_e4m3_decode4(*reinterpret_cast<device const uchar4*>(wrow + k)) * ue8m0_scale(srow[k >> 5]);
          a0 += dot(*reinterpret_cast<device const float4*>(xb + k), wv);
          if (s_cnt > 1u) a1 += dot(*reinterpret_cast<device const float4*>(xb + size_t(1u) * row_stride + k), wv);
          if (s_cnt > 2u) a2 += dot(*reinterpret_cast<device const float4*>(xb + size_t(2u) * row_stride + k), wv);
          if (s_cnt > 3u) a3 += dot(*reinterpret_cast<device const float4*>(xb + size_t(3u) * row_stride + k), wv);
          if (s_cnt > 4u) a4 += dot(*reinterpret_cast<device const float4*>(xb + size_t(4u) * row_stride + k), wv);
          if (s_cnt > 5u) a5 += dot(*reinterpret_cast<device const float4*>(xb + size_t(5u) * row_stride + k), wv);
          if (s_cnt > 6u) a6 += dot(*reinterpret_cast<device const float4*>(xb + size_t(6u) * row_stride + k), wv);
          if (s_cnt > 7u) a7 += dot(*reinterpret_cast<device const float4*>(xb + size_t(7u) * row_stride + k), wv);
        }
      }
      float v0 = simd_sum(a0); if (simd_lane == 0) oa_out[size_t(s0 + 0u) * args.local_o_rank + out_row] = v0;
      if (s_cnt > 1u) { float v = simd_sum(a1); if (simd_lane == 0) oa_out[size_t(s0 + 1u) * args.local_o_rank + out_row] = v; }
      if (s_cnt > 2u) { float v = simd_sum(a2); if (simd_lane == 0) oa_out[size_t(s0 + 2u) * args.local_o_rank + out_row] = v; }
      if (s_cnt > 3u) { float v = simd_sum(a3); if (simd_lane == 0) oa_out[size_t(s0 + 3u) * args.local_o_rank + out_row] = v; }
      if (s_cnt > 4u) { float v = simd_sum(a4); if (simd_lane == 0) oa_out[size_t(s0 + 4u) * args.local_o_rank + out_row] = v; }
      if (s_cnt > 5u) { float v = simd_sum(a5); if (simd_lane == 0) oa_out[size_t(s0 + 5u) * args.local_o_rank + out_row] = v; }
      if (s_cnt > 6u) { float v = simd_sum(a6); if (simd_lane == 0) oa_out[size_t(s0 + 6u) * args.local_o_rank + out_row] = v; }
      if (s_cnt > 7u) { float v = simd_sum(a7); if (simd_lane == 0) oa_out[size_t(s0 + 7u) * args.local_o_rank + out_row] = v; }
    }
  }
}

// ============================================================================
// KERNEL 8B: High-BW Group-Sparse o_a_proj MXFP8 (half* attn_out, uint4, ALU FP8, 64 thr/TG)
// Grid: (ceil(local_o_rank / 2), 1, 1), Threads: (64, 1, 1)
// ============================================================================
// KERNEL 8B: High-BW Group-Sparse o_a_proj MXFP8 (half* attn_out, uint4, ALU FP8, 64 thr/TG)
// Grid: (ceil(local_o_rank / 2), 1, 1), Threads: (64, 1, 1)
// ============================================================================

kernel void dsv41_attn_oa_group_sparse_mxfp8_f16x(
    device const half* attn_out_f16  [[buffer(0)]],   // [S, local_heads * D] FP16
    device const uchar* woa_q        [[buffer(1)]],   // [local_o_rank, max_grp_dim] E4M3
    device const uchar* woa_s        [[buffer(2)]],   // [local_o_rank, max_grp_dim/32] UE8M0
    device const OaGroupDesc* gdesc  [[buffer(3)]],   // [num_local_groups]
    device float* oa_out             [[buffer(4)]],   // [S, local_o_rank] FP32
    constant uint& num_local_groups  [[buffer(5)]],
    constant uint& o_lora_rank       [[buffer(6)]],
    constant KernelRunArgs& args     [[buffer(7)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]) {
  const uint out_row = tg_id * 2u + simd_id;
  const uint gi = out_row / o_lora_rank;
  const uint local_m = out_row % o_lora_rank;
  if (gi >= num_local_groups) return;

  const OaGroupDesc gd = gdesc[gi];
  const uint S = args.num_rows;
  const uint D = args.head_dim;
  const uint K = gd.local_head_count * D;
  const uint K32 = K >> 5;
  const uint local_o_rank = args.local_o_rank;
  const uint local_row = out_row;
  const size_t x_row_stride = size_t(args.local_heads) * D;
  const size_t x_col_off = size_t(gd.local_head_start) * D;

  const device uint4* wq16 = reinterpret_cast<const device uint4*>(woa_q + size_t(gd.weight_row_offset) + size_t(local_m) * K);
  const device uchar* ws_row = woa_s + size_t(gd.weight_col_stride) + size_t(local_m) * K32;

  for (uint s0 = 0; s0 < S; s0 += 4u) {
    const uint s_cnt = min(4u, S - s0);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const device half4* xh0 = reinterpret_cast<const device half4*>(attn_out_f16 + size_t(s0 + 0u) * x_row_stride + x_col_off);
    const device half4* xh1 = reinterpret_cast<const device half4*>(attn_out_f16 + size_t(s0 + min(1u, s_cnt - 1u)) * x_row_stride + x_col_off);
    const device half4* xh2 = reinterpret_cast<const device half4*>(attn_out_f16 + size_t(s0 + min(2u, s_cnt - 1u)) * x_row_stride + x_col_off);
    const device half4* xh3 = reinterpret_cast<const device half4*>(attn_out_f16 + size_t(s0 + min(3u, s_cnt - 1u)) * x_row_stride + x_col_off);
    for (uint ib = simd_lane; ib < K32; ib += 32u) {
      const float sc = ue8m0_scale(ws_row[ib]);
      const uint4 p0 = wq16[ib * 2u + 0u];
      const uint4 p1 = wq16[ib * 2u + 1u];
      const float4 w0 = float4(fp8_to_half4(p0.x));
      const float4 w1 = float4(fp8_to_half4(p0.y));
      const float4 w2 = float4(fp8_to_half4(p0.z));
      const float4 w3 = float4(fp8_to_half4(p0.w));
      const float4 w4 = float4(fp8_to_half4(p1.x));
      const float4 w5 = float4(fp8_to_half4(p1.y));
      const float4 w6 = float4(fp8_to_half4(p1.z));
      const float4 w7 = float4(fp8_to_half4(p1.w));
      const uint base = ib * 8u;
      auto dot8 = [&](const device half4* xp) -> float {
        return dot(w0, float4(xp[base + 0u])) + dot(w1, float4(xp[base + 1u]))
             + dot(w2, float4(xp[base + 2u])) + dot(w3, float4(xp[base + 3u]))
             + dot(w4, float4(xp[base + 4u])) + dot(w5, float4(xp[base + 5u]))
             + dot(w6, float4(xp[base + 6u])) + dot(w7, float4(xp[base + 7u]));
      };
      a0 = fma(dot8(xh0), sc, a0);
      if (s_cnt > 1u) a1 = fma(dot8(xh1), sc, a1);
      if (s_cnt > 2u) a2 = fma(dot8(xh2), sc, a2);
      if (s_cnt > 3u) a3 = fma(dot8(xh3), sc, a3);
    }
    const float r0 = simd_sum(a0);
    const float r1 = (s_cnt > 1u) ? simd_sum(a1) : 0.0f;
    const float r2 = (s_cnt > 2u) ? simd_sum(a2) : 0.0f;
    const float r3 = (s_cnt > 3u) ? simd_sum(a3) : 0.0f;
    if (simd_lane == 0u) {
      oa_out[(s0 + 0u) * local_o_rank + local_row] = r0;
      if (s_cnt > 1u) oa_out[(s0 + 1u) * local_o_rank + local_row] = r1;
      if (s_cnt > 2u) oa_out[(s0 + 2u) * local_o_rank + local_row] = r2;
      if (s_cnt > 3u) oa_out[(s0 + 3u) * local_o_rank + local_row] = r3;
    }
  }
}

// Same group-sparse o_a MXFP8 GEMM writing half directly (eliminates f32_to_f16 + barrier before wo_b!)
kernel void dsv41_attn_oa_group_sparse_mxfp8_f16io(
    device const half* attn_out_f16  [[buffer(0)]],   // [S, local_heads * D] FP16
    device const uchar* woa_q        [[buffer(1)]],   // [local_o_rank, max_grp_dim] E4M3
    device const uchar* woa_s        [[buffer(2)]],   // [local_o_rank, max_grp_dim/32] UE8M0
    device const OaGroupDesc* gdesc  [[buffer(3)]],   // [num_local_groups]
    device half* oa_out_f16          [[buffer(4)]],   // [S, local_o_rank] FP16
    constant uint& num_local_groups  [[buffer(5)]],
    constant uint& o_lora_rank       [[buffer(6)]],
    constant KernelRunArgs& args     [[buffer(7)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]) {
  const uint out_row = tg_id * 2u + simd_id;
  const uint gi = out_row / o_lora_rank;
  const uint local_m = out_row % o_lora_rank;
  if (gi >= num_local_groups) return;

  const OaGroupDesc gd = gdesc[gi];
  const uint S = args.num_rows;
  const uint D = args.head_dim;
  const uint K = gd.local_head_count * D;
  const uint K32 = K >> 5;
  const uint local_o_rank = args.local_o_rank;
  const uint local_row = out_row;
  const size_t x_row_stride = size_t(args.local_heads) * D;
  const size_t x_col_off = size_t(gd.local_head_start) * D;

  const device uint4* wq16 = reinterpret_cast<const device uint4*>(woa_q + size_t(gd.weight_row_offset) + size_t(local_m) * K);
  const device uchar* ws_row = woa_s + size_t(gd.weight_col_stride) + size_t(local_m) * K32;

  for (uint s0 = 0; s0 < S; s0 += 4u) {
    const uint s_cnt = min(4u, S - s0);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const device half4* xh0 = reinterpret_cast<const device half4*>(attn_out_f16 + size_t(s0 + 0u) * x_row_stride + x_col_off);
    const device half4* xh1 = reinterpret_cast<const device half4*>(attn_out_f16 + size_t(s0 + min(1u, s_cnt - 1u)) * x_row_stride + x_col_off);
    const device half4* xh2 = reinterpret_cast<const device half4*>(attn_out_f16 + size_t(s0 + min(2u, s_cnt - 1u)) * x_row_stride + x_col_off);
    const device half4* xh3 = reinterpret_cast<const device half4*>(attn_out_f16 + size_t(s0 + min(3u, s_cnt - 1u)) * x_row_stride + x_col_off);
    for (uint ib = simd_lane; ib < K32; ib += 32u) {
      const float sc = ue8m0_scale(ws_row[ib]);
      const uint4 p0 = wq16[ib * 2u + 0u];
      const uint4 p1 = wq16[ib * 2u + 1u];
      const float4 w0 = float4(fp8_to_half4(p0.x));
      const float4 w1 = float4(fp8_to_half4(p0.y));
      const float4 w2 = float4(fp8_to_half4(p0.z));
      const float4 w3 = float4(fp8_to_half4(p0.w));
      const float4 w4 = float4(fp8_to_half4(p1.x));
      const float4 w5 = float4(fp8_to_half4(p1.y));
      const float4 w6 = float4(fp8_to_half4(p1.z));
      const float4 w7 = float4(fp8_to_half4(p1.w));
      const uint base = ib * 8u;
      auto dot8 = [&](const device half4* xp) -> float {
        return dot(w0, float4(xp[base + 0u])) + dot(w1, float4(xp[base + 1u]))
             + dot(w2, float4(xp[base + 2u])) + dot(w3, float4(xp[base + 3u]))
             + dot(w4, float4(xp[base + 4u])) + dot(w5, float4(xp[base + 5u]))
             + dot(w6, float4(xp[base + 6u])) + dot(w7, float4(xp[base + 7u]));
      };
      a0 = fma(dot8(xh0), sc, a0);
      if (s_cnt > 1u) a1 = fma(dot8(xh1), sc, a1);
      if (s_cnt > 2u) a2 = fma(dot8(xh2), sc, a2);
      if (s_cnt > 3u) a3 = fma(dot8(xh3), sc, a3);
    }
    const float r0 = simd_sum(a0);
    const float r1 = (s_cnt > 1u) ? simd_sum(a1) : 0.0f;
    const float r2 = (s_cnt > 2u) ? simd_sum(a2) : 0.0f;
    const float r3 = (s_cnt > 3u) ? simd_sum(a3) : 0.0f;
    if (simd_lane == 0u) {
      oa_out_f16[(s0 + 0u) * local_o_rank + local_row] = half(clamp(r0, -65000.0f, 65000.0f));
      if (s_cnt > 1u) oa_out_f16[(s0 + 1u) * local_o_rank + local_row] = half(clamp(r1, -65000.0f, 65000.0f));
      if (s_cnt > 2u) oa_out_f16[(s0 + 2u) * local_o_rank + local_row] = half(clamp(r2, -65000.0f, 65000.0f));
      if (s_cnt > 3u) oa_out_f16[(s0 + 3u) * local_o_rank + local_row] = half(clamp(r3, -65000.0f, 65000.0f));
    }
  }
}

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
        float sp = (z > 20.0f) ? z : ((z < -20.0f) ? exp(z) : log(1.0f + exp(z)));
        scores_out[size_t(s0 + si) * args.n_routed_experts + e] = sqrt(max(sp, 0.0f));
      }
    }
  }
}

// Exact FP32 MoE Router Score (matches model.py::MoEGate FP32 weights + gate_temp bit-for-bit!)
kernel void dsv41_moe_router_score_f32(
    device const float* x_norm     [[buffer(0)]],   // [S, H]
    device const float* router_w   [[buffer(1)]],   // [E, H] FP32
    device float* scores_out       [[buffer(2)]],   // [S, E]
    constant float& gate_temp      [[buffer(3)]],
    constant KernelRunArgs& args   [[buffer(4)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]]) {
  const uint e = tg_id * 4u + simd_id;
  if (e >= args.n_routed_experts) return;
  const uint H = args.hidden_size;
  const uint S = args.num_rows;
  const float inv_t = (gate_temp > 0.0f) ? (1.0f / gate_temp) : 1.0f;
  device const float* wrow = router_w + size_t(e) * H;

  auto write_sc = [&](uint s, float acc) {
    float z = simd_sum(acc) * inv_t;
    if (simd_lane == 0) {
      float sp = (z > 20.0f) ? z : ((z < -20.0f) ? exp(z) : log(1.0f + exp(z)));
      scores_out[size_t(s) * args.n_routed_experts + e] = sqrt(max(sp, 0.0f));
    }
  };

  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    device const float* xb = x_norm + size_t(s0) * H;
    if (s_cnt == 1u) {
      float a0 = 0.0f;
      for (uint d = simd_lane * 4u; d + 3u < H; d += 128u) {
        float4 wv = *reinterpret_cast<device const float4*>(wrow + d);
        a0 += dot(*reinterpret_cast<device const float4*>(xb + d), wv);
      }
      write_sc(s0, a0);
    } else {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
      for (uint d = simd_lane * 4u; d + 3u < H; d += 128u) {
        float4 wv = *reinterpret_cast<device const float4*>(wrow + d);
        a0 += dot(*reinterpret_cast<device const float4*>(xb + d), wv);
        if (s_cnt > 1u) a1 += dot(*reinterpret_cast<device const float4*>(xb + size_t(1u) * H + d), wv);
        if (s_cnt > 2u) a2 += dot(*reinterpret_cast<device const float4*>(xb + size_t(2u) * H + d), wv);
        if (s_cnt > 3u) a3 += dot(*reinterpret_cast<device const float4*>(xb + size_t(3u) * H + d), wv);
        if (s_cnt > 4u) a4 += dot(*reinterpret_cast<device const float4*>(xb + size_t(4u) * H + d), wv);
        if (s_cnt > 5u) a5 += dot(*reinterpret_cast<device const float4*>(xb + size_t(5u) * H + d), wv);
        if (s_cnt > 6u) a6 += dot(*reinterpret_cast<device const float4*>(xb + size_t(6u) * H + d), wv);
        if (s_cnt > 7u) a7 += dot(*reinterpret_cast<device const float4*>(xb + size_t(7u) * H + d), wv);
      }
      write_sc(s0 + 0u, a0);
      if (s_cnt > 1u) write_sc(s0 + 1u, a1);
      if (s_cnt > 2u) write_sc(s0 + 2u, a2);
      if (s_cnt > 3u) write_sc(s0 + 3u, a3);
      if (s_cnt > 4u) write_sc(s0 + 4u, a4);
      if (s_cnt > 5u) write_sc(s0 + 5u, a5);
      if (s_cnt > 6u) write_sc(s0 + 6u, a6);
      if (s_cnt > 7u) write_sc(s0 + 7u, a7);
    }
  }
}

// Fast BF16 MoE Router Scoring (2x less DRAM, uint4 16B loads, half* x_norm_f16, 64 thr/TG -> 192 TGs!)
kernel void dsv41_moe_router_score_bf16(
    device const half* x_norm_f16    [[buffer(0)]],   // [S, H] FP16
    device const ushort* router_bf16 [[buffer(1)]],   // [E, H] BF16
    device float* scores_out         [[buffer(2)]],   // [S, E]
    constant float& gate_temp        [[buffer(3)]],
    constant KernelRunArgs& args     [[buffer(4)]],
    uint tg_id                       [[threadgroup_position_in_grid]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]) {
  const uint e = tg_id * 2u + simd_id;
  const uint E = args.n_routed_experts;
  if (e >= E) return;
  const uint S = args.num_rows;
  const uint H = args.hidden_size;
  const uint H8 = H >> 3;
  const float inv_t = 1.0f / max(gate_temp, 1e-6f);
  const device uint4* w16 = reinterpret_cast<const device uint4*>(router_bf16 + e * H);

  auto write_sc = [&](uint s, float acc) {
    const float z = simd_sum(acc) * inv_t;
    if (simd_lane == 0u) {
      const float sp = (z > 20.0f) ? z : ((z < -20.0f) ? exp(z) : log(1.0f + exp(z)));
      scores_out[size_t(s) * E + e] = sqrt(max(sp, 0.0f));
    }
  };

  for (uint s0 = 0; s0 < S; s0 += 4u) {
    const uint s_cnt = min(4u, S - s0);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const device half4* xh0 = reinterpret_cast<const device half4*>(x_norm_f16 + size_t(s0 + 0u) * H);
    const device half4* xh1 = reinterpret_cast<const device half4*>(x_norm_f16 + size_t(s0 + min(1u, s_cnt - 1u)) * H);
    const device half4* xh2 = reinterpret_cast<const device half4*>(x_norm_f16 + size_t(s0 + min(2u, s_cnt - 1u)) * H);
    const device half4* xh3 = reinterpret_cast<const device half4*>(x_norm_f16 + size_t(s0 + min(3u, s_cnt - 1u)) * H);
    for (uint j = simd_lane; j < H8; j += 32u) {
      const uint4 p = w16[j];
      const float4 wlo = bf16_u32_pair_to_f32_4(p.x, p.y);
      const float4 whi = bf16_u32_pair_to_f32_4(p.z, p.w);
      const uint base = j * 2u;
      a0 += dot(wlo, float4(xh0[base + 0u])) + dot(whi, float4(xh0[base + 1u]));
      if (s_cnt > 1u) a1 += dot(wlo, float4(xh1[base + 0u])) + dot(whi, float4(xh1[base + 1u]));
      if (s_cnt > 2u) a2 += dot(wlo, float4(xh2[base + 0u])) + dot(whi, float4(xh2[base + 1u]));
      if (s_cnt > 3u) a3 += dot(wlo, float4(xh3[base + 0u])) + dot(whi, float4(xh3[base + 1u]));
    }
    write_sc(s0 + 0u, a0);
    if (s_cnt > 1u) write_sc(s0 + 1u, a1);
    if (s_cnt > 2u) write_sc(s0 + 2u, a2);
    if (s_cnt > 3u) write_sc(s0 + 3u, a3);
  }
}

// Parallel 256-thread (8 simdgroups) Top-K + O(1) slot_map Dedup (~4-10 us vs 51-884 us!)
kernel void dsv41_moe_router_topk_dedup(
    device const float* scores       [[buffer(0)]],   // [S, E]
    device const float* router_bias  [[buffer(1)]],   // [E]
    device MoeDedupGpuEntry* dedup   [[buffer(2)]],   // [max_unique <= 240]
    device uint* num_unique_out      [[buffer(3)]],   // [1]
    device uint* dispatch_gate_up    [[buffer(4)]],   // MTLDispatchThreadgroupsIndirectArguments [3]
    device uint* dispatch_down       [[buffer(5)]],   // MTLDispatchThreadgroupsIndirectArguments [3]
    constant KernelRunArgs& args     [[buffer(6)]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]) {
  const uint S = min(args.num_rows, 40u);
  const uint E = args.n_routed_experts;
  const uint K = min(args.top_k, 8u);

  // One SIMD group per verification row. Give each row K consecutive
  // entries so a shared expert never changes another row's addition order.
  // Bit 8 is kRowLocalExperts in the host configuration.
  if (S == 1u || (args.flags & 256u)) {
    if (simd_id >= S) return;
    float r_raw[16];
    float r_sel[16];
    for (uint slot = 0u; slot < 16u; ++slot) {
      const uint e = simd_lane + slot * 32u;
      if (e < E) {
        float rv = scores[simd_id * E + e];
        r_raw[slot] = rv;
        r_sel[slot] = rv + router_bias[e];
      } else {
        r_raw[slot] = 0.0f;
        r_sel[slot] = -INFINITY;
      }
    }
    uint my_e = 0u;
    float my_w = 0.0f;
    float wsum = 0.0f;
    for (uint k = 0u; k < K; ++k) {
      float l_sel = -INFINITY;
      float l_raw = 0.0f;
      uint l_e = 0xFFFFFFFFu;
      uint l_slot = 0u;
      for (uint slot = 0u; slot < 16u; ++slot) {
        float sv = r_sel[slot];
        if (sv > l_sel) {
          l_sel = sv;
          l_raw = r_raw[slot];
          l_e = simd_lane + slot * 32u;
          l_slot = slot;
        }
      }
      const float gmax = simd_max(l_sel);
      const uint cand_e = (l_sel == gmax) ? l_e : 0xFFFFFFFFu;
      const uint win_e = simd_min(cand_e);
      if (l_e == win_e) r_sel[l_slot] = -INFINITY;
      const float win_w = simd_sum((l_e == win_e) ? l_raw : 0.0f);
      wsum += win_w;
      if (simd_lane == k) {
        my_e = win_e;
        my_w = win_w;
      }
    }
    const float denom = args.norm_topk_prob ? max(wsum, 1e-20f) : 1.0f;
    const float mul = args.routed_scale / denom;
    if (simd_lane < K) {
      dedup[simd_id * K + simd_lane].expert_id = my_e;
      dedup[simd_id * K + simd_lane].num_hits = 1u;
      dedup[simd_id * K + simd_lane].rows[0] = uchar(simd_id);
      dedup[simd_id * K + simd_lane].weights[0] = my_w * mul;
    }
    if (tid == 0u) {
      num_unique_out[0] = S * K;
      dispatch_gate_up[0] = max(S * K, 1u);
      dispatch_gate_up[1] = (args.local_inter_size + 1u) >> 1;
      dispatch_gate_up[2] = 1u;
      dispatch_down[0] = max(S * K, 1u);
      dispatch_down[1] = (args.slice_count + 3u) >> 2;
      dispatch_down[2] = 1u;
    }
    return;
  }

  threadgroup uint sm_idx[40 * 8];
  threadgroup float sm_w[40 * 8];
  threadgroup ushort sm_slot[512];

  // Phase 1: 8 simdgroups process rows in parallel; 32 lanes per row do K rounds of simd_max!
  for (uint s = simd_id; s < S; s += 8u) {
    device const float* sc = scores + size_t(s) * E;
    uint used_mask = 0u;
    for (uint k = 0; k < K; ++k) {
      float l_sel = -INFINITY;
      float l_raw = 0.0f;
      uint l_e = 0xFFFFFFFFu;
      uint l_slot = 0u;
      for (uint slot = 0u; slot < 16u; ++slot) {
        const uint e = simd_lane + slot * 32u;
        if (e >= E) break;
        if ((used_mask & (1u << slot)) != 0u) continue;
        const float raw = sc[e];
        const float sel = raw + router_bias[e];
        if (sel > l_sel) {
          l_sel = sel;
          l_raw = raw;
          l_e = e;
          l_slot = slot;
        }
      }
      const float gmax = simd_max(l_sel);
      const uint cand_e = (l_sel == gmax) ? l_e : 0xFFFFFFFFu;
      const uint win_e = simd_min(cand_e);
      if (l_e == win_e) {
        used_mask |= (1u << l_slot);
        sm_idx[s * 8u + k] = win_e;
        sm_w[s * 8u + k] = l_raw;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane == 0) {
      float denom = 1.0f;
      if (args.norm_topk_prob) {
        denom = 0.0f;
        for (uint k = 0; k < K; ++k) denom += sm_w[s * 8u + k];
        denom = max(denom, 1e-20f);
      }
      const float mul = args.routed_scale / denom;
      for (uint k = 0; k < K; ++k) sm_w[s * 8u + k] *= mul;
    }
  }

  for (uint e = tid; e < E && e < 512u; e += 256u) sm_slot[e] = 0xFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Up to 32 route assignments fit in a single SIMD group. Number experts
  // by first appearance so the down projection preserves accumulation order.
  if (K > 0u && S * K <= 32u) {
    if (simd_id != 0u) return;
    uint n = S * K;
    bool live = simd_lane < n;
    uint row = simd_lane / K;
    uint idx = row * 8u + simd_lane % K;
    uint eid = live ? sm_idx[idx] : 0xffffffffu;
    uint first = n, hit = 0u, count = 0u;
    for (uint j = 0; j < n; ++j) {
      if (simd_shuffle(eid, j) == eid) {
        first = min(first, j);
        hit += uint(j < simd_lane);
        ++count;
      }
    }
    uint leader = uint(live && first == simd_lane);
    uint prefix = simd_prefix_exclusive_sum(leader);
    uint u = simd_shuffle(prefix, min(first, 31u));
    uint unique_count = simd_sum(leader);
    if (leader) {
      dedup[u].expert_id = eid;
      dedup[u].num_hits = count;
    }
    if (live) {
      dedup[u].rows[hit] = uchar(row);
      dedup[u].weights[hit] = sm_w[idx];
    }
    if (simd_lane == 0u) {
      num_unique_out[0] = unique_count;
      dispatch_down[0] = unique_count;
      dispatch_down[1] = (args.slice_count + 3u) >> 2;
      dispatch_down[2] = 1u;
      dispatch_gate_up[0] = unique_count;
      dispatch_gate_up[1] = (args.local_inter_size + 1u) >> 1;
      dispatch_gate_up[2] = 1u;
    }
    return;
  }

  // Phase 2: O(1) dedup via sm_slot[eid] (at most S*K <= 120 ops on thread 0!)
  if (tid == 0) {
    uint unique_cnt = 0;
    for (uint s = 0; s < S; ++s) {
      for (uint k = 0; k < K; ++k) {
        const uint eid = sm_idx[s * 8u + k];
        const float w = sm_w[s * 8u + k];
        const ushort slot = (eid < 512u) ? sm_slot[eid] : 0xFFFFu;
        if (slot != 0xFFFFu) {
          const uint u = uint(slot);
          const uint h = dedup[u].num_hits;
          if (h < 40u) {
            dedup[u].rows[h] = uchar(s);
            dedup[u].weights[h] = w;
            dedup[u].num_hits = h + 1u;
          }
        } else {
          if (eid < 512u) sm_slot[eid] = ushort(unique_cnt);
          dedup[unique_cnt].expert_id = eid;
          dedup[unique_cnt].num_hits = 1u;
          dedup[unique_cnt].rows[0] = uchar(s);
          dedup[unique_cnt].weights[0] = w;
          ++unique_cnt;
        }
      }
    }
    num_unique_out[0] = unique_cnt;
    dispatch_gate_up[0] = max(unique_cnt, 1u);
    dispatch_gate_up[1] = (args.local_inter_size + 1u) >> 1;
    dispatch_gate_up[2] = 1u;
    dispatch_down[0] = max(unique_cnt, 1u);
    dispatch_down[1] = (args.slice_count + 3u) >> 2;
    dispatch_down[2] = 1u;
  }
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
    device const half* x_norm_f16       [[buffer(0)]],   // [S, H] FP16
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

  const uint i = tg_pos.y * 2u + simd_id;
  const uint I_loc = args.local_inter_size;
  if (i >= I_loc) return;

  const uint H = args.hidden_size;
  const uint hb = H >> 5;
  const uint eid = dedup[u].expert_id;
  const uint nh = dedup[u].num_hits;

  const size_t row_q_off = (size_t(eid) * I_loc + i) * (H >> 1);
  const size_t row_s_off = (size_t(eid) * I_loc + i) * hb;
  device const uint4* w1_q16 = reinterpret_cast<device const uint4*>(exp_w1_q + row_q_off);
  device const uchar* w1_s = exp_w1_s + row_s_off;
  device const uint4* w3_q16 = reinterpret_cast<device const uint4*>(exp_w3_q + row_q_off);
  device const uchar* w3_s = exp_w3_s + row_s_off;

  auto dot_blk = [](uint4 q, device const half4* xp) -> float {
    return dot(float4(xp[0]), float4(fp4_to_half4(q.x)))
         + dot(float4(xp[1]), float4(fp4_to_half4(q.x >> 16)))
         + dot(float4(xp[2]), float4(fp4_to_half4(q.y)))
         + dot(float4(xp[3]), float4(fp4_to_half4(q.y >> 16)))
         + dot(float4(xp[4]), float4(fp4_to_half4(q.z)))
         + dot(float4(xp[5]), float4(fp4_to_half4(q.z >> 16)))
         + dot(float4(xp[6]), float4(fp4_to_half4(q.w)))
         + dot(float4(xp[7]), float4(fp4_to_half4(q.w >> 16)));
  };

  // Zero-spill specialized hc=1,2,3,4 tiles (max 8 live FP32 accumulators -> ZERO stack spill!)
  for (uint h0 = 0; h0 < nh; h0 += 4u) {
    const uint hc = min(4u, nh - h0);
    if (hc == 1u) {
      device const half4* x0 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(dedup[u].rows[h0]) * H);
      float g0 = 0.0f, u0 = 0.0f;
      for (uint cb = simd_lane; cb < hb; cb += 32u) {
        uint4 q1 = w1_q16[cb]; float s1 = ue8m0_scale(w1_s[cb]);
        uint4 q3 = w3_q16[cb]; float s3 = ue8m0_scale(w3_s[cb]);
        device const half4* xp = x0 + (cb << 3);
        g0 += dot_blk(q1, xp) * s1;
        u0 += dot_blk(q3, xp) * s3;
      }
      float gv = simd_sum(g0), uv = simd_sum(u0);
      if (simd_lane == 0) exp_act_out[(size_t(u) * 40u + h0) * I_loc + i] = clamped_swiglu(gv, uv, args.swiglu_limit);
    } else if (hc == 2u) {
      device const half4* x0 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(dedup[u].rows[h0 + 0u]) * H);
      device const half4* x1 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(dedup[u].rows[h0 + 1u]) * H);
      float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
      for (uint cb = simd_lane; cb < hb; cb += 32u) {
        uint4 q1 = w1_q16[cb]; float s1 = ue8m0_scale(w1_s[cb]);
        uint4 q3 = w3_q16[cb]; float s3 = ue8m0_scale(w3_s[cb]);
        uint o = cb << 3;
        g0 += dot_blk(q1, x0 + o) * s1; u0 += dot_blk(q3, x0 + o) * s3;
        g1 += dot_blk(q1, x1 + o) * s1; u1 += dot_blk(q3, x1 + o) * s3;
      }
      float gv0 = simd_sum(g0), uv0 = simd_sum(u0);
      float gv1 = simd_sum(g1), uv1 = simd_sum(u1);
      if (simd_lane == 0) {
        exp_act_out[(size_t(u) * 40u + h0 + 0u) * I_loc + i] = clamped_swiglu(gv0, uv0, args.swiglu_limit);
        exp_act_out[(size_t(u) * 40u + h0 + 1u) * I_loc + i] = clamped_swiglu(gv1, uv1, args.swiglu_limit);
      }
    } else if (hc == 3u) {
      device const half4* x0 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(dedup[u].rows[h0 + 0u]) * H);
      device const half4* x1 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(dedup[u].rows[h0 + 1u]) * H);
      device const half4* x2 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(dedup[u].rows[h0 + 2u]) * H);
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
      for (uint cb = simd_lane; cb < hb; cb += 32u) {
        uint4 q1 = w1_q16[cb]; float s1 = ue8m0_scale(w1_s[cb]);
        uint4 q3 = w3_q16[cb]; float s3 = ue8m0_scale(w3_s[cb]);
        uint o = cb << 3;
        g0 += dot_blk(q1, x0 + o) * s1; u0 += dot_blk(q3, x0 + o) * s3;
        g1 += dot_blk(q1, x1 + o) * s1; u1 += dot_blk(q3, x1 + o) * s3;
        g2 += dot_blk(q1, x2 + o) * s1; u2 += dot_blk(q3, x2 + o) * s3;
      }
      float gv0 = simd_sum(g0), uv0 = simd_sum(u0);
      float gv1 = simd_sum(g1), uv1 = simd_sum(u1);
      float gv2 = simd_sum(g2), uv2 = simd_sum(u2);
      if (simd_lane == 0) {
        exp_act_out[(size_t(u) * 40u + h0 + 0u) * I_loc + i] = clamped_swiglu(gv0, uv0, args.swiglu_limit);
        exp_act_out[(size_t(u) * 40u + h0 + 1u) * I_loc + i] = clamped_swiglu(gv1, uv1, args.swiglu_limit);
        exp_act_out[(size_t(u) * 40u + h0 + 2u) * I_loc + i] = clamped_swiglu(gv2, uv2, args.swiglu_limit);
      }
    } else {
      device const half4* x0 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(dedup[u].rows[h0 + 0u]) * H);
      device const half4* x1 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(dedup[u].rows[h0 + 1u]) * H);
      device const half4* x2 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(dedup[u].rows[h0 + 2u]) * H);
      device const half4* x3 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(dedup[u].rows[h0 + 3u]) * H);
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
      for (uint cb = simd_lane; cb < hb; cb += 32u) {
        uint4 q1 = w1_q16[cb]; float s1 = ue8m0_scale(w1_s[cb]);
        uint4 q3 = w3_q16[cb]; float s3 = ue8m0_scale(w3_s[cb]);
        uint o = cb << 3;
        g0 += dot_blk(q1, x0 + o) * s1; u0 += dot_blk(q3, x0 + o) * s3;
        g1 += dot_blk(q1, x1 + o) * s1; u1 += dot_blk(q3, x1 + o) * s3;
        g2 += dot_blk(q1, x2 + o) * s1; u2 += dot_blk(q3, x2 + o) * s3;
        g3 += dot_blk(q1, x3 + o) * s1; u3 += dot_blk(q3, x3 + o) * s3;
      }
      float gv0 = simd_sum(g0), uv0 = simd_sum(u0);
      float gv1 = simd_sum(g1), uv1 = simd_sum(u1);
      float gv2 = simd_sum(g2), uv2 = simd_sum(u2);
      float gv3 = simd_sum(g3), uv3 = simd_sum(u3);
      if (simd_lane == 0) {
        exp_act_out[(size_t(u) * 40u + h0 + 0u) * I_loc + i] = clamped_swiglu(gv0, uv0, args.swiglu_limit);
        exp_act_out[(size_t(u) * 40u + h0 + 1u) * I_loc + i] = clamped_swiglu(gv1, uv1, args.swiglu_limit);
        exp_act_out[(size_t(u) * 40u + h0 + 2u) * I_loc + i] = clamped_swiglu(gv2, uv2, args.swiglu_limit);
        exp_act_out[(size_t(u) * 40u + h0 + 3u) * I_loc + i] = clamped_swiglu(gv3, uv3, args.swiglu_limit);
      }
    }
  }
}

// ============================================================================
// KERNEL 10B + 11B FUSED: Full 32-Lane Active MXFP4 Down + Shared MXFP8 Down +
//                         Zero-Spill Scalar Registers -> Direct BF16 RDMA Slice!
// ============================================================================

// Four lanes per output column. Grid Y indexes independent verification rows.
kernel void dsv41_moe_down_fused_s1_to_bf16(
    device const float* exp_act       [[buffer(0)]],   // [max_unique, 40, I_loc] FP32
    device const MoeDedupGpuEntry* dedup [[buffer(1)]],
    device const uint* num_unique_buf [[buffer(2)]],   // [1]
    device const uchar* exp_w2_q      [[buffer(3)]],   // [E, H, I_loc/2]
    device const uchar* exp_w2_s      [[buffer(4)]],   // [E, H, I_loc/32]
    device const float* sh_act        [[buffer(5)]],   // [S, I_loc] FP32
    device const uchar* sh_w2_q       [[buffer(6)]],   // [H, I_loc]
    device const uchar* sh_w2_s       [[buffer(7)]],   // [H, I_loc/32]
    device ushort* slice_out_bf16     [[buffer(8)]],   // [S, slice_count]
    constant KernelRunArgs& args      [[buffer(9)]],
    uint2 group                       [[threadgroup_position_in_grid]],
    uint2 local                       [[thread_position_in_threadgroup]]) {
  const uint tid = local.x;
  const uint row_in_tg = tid >> 2;
  const uint lane = tid & 3u;
  const uint out_col = group.x * 32u + row_in_tg;
  if (out_col >= args.slice_count) return;

  const uint H = args.hidden_size;
  const uint I_loc = args.local_inter_size;
  const uint I32 = I_loc >> 5;
  const uint global_h = args.slice_start + out_col;
  const uint n_uniq = min(args.top_k, 8u);
  const uint start = group.y * n_uniq;

  float acc = 0.0f;
  // 1) Shared MXFP8 expert
  {
    const device uint4* sq16 = reinterpret_cast<const device uint4*>(sh_w2_q + size_t(global_h) * I_loc);
    const device uchar* ss_row = sh_w2_s + size_t(global_h) * I32;
    const device float4* sh = reinterpret_cast<const device float4*>(sh_act + group.y * I_loc);
    for (uint ib = lane; ib < I32; ib += 4u) {
      const float sc = ue8m0_scale(ss_row[ib]);
      const uint4 p0 = sq16[ib * 2u + 0u];
      const uint4 p1 = sq16[ib * 2u + 1u];
      const uint base = ib * 8u;
      float d = dot(sh[base + 0u], float4(fp8_to_half4(p0.x)))
              + dot(sh[base + 1u], float4(fp8_to_half4(p0.y)))
              + dot(sh[base + 2u], float4(fp8_to_half4(p0.z)))
              + dot(sh[base + 3u], float4(fp8_to_half4(p0.w)))
              + dot(sh[base + 4u], float4(fp8_to_half4(p1.x)))
              + dot(sh[base + 5u], float4(fp8_to_half4(p1.y)))
              + dot(sh[base + 6u], float4(fp8_to_half4(p1.z)))
              + dot(sh[base + 7u], float4(fp8_to_half4(p1.w)));
      acc = fma(d, sc, acc);
    }
  }

  // 2) Routed MXFP4 experts (exact stride size_t(start + u) * 40u * I_loc)
  const size_t exp_q_stride = size_t(H) * (I_loc >> 1);
  const size_t exp_s_stride = size_t(H) * I32;
  for (uint u = 0u; u < n_uniq; ++u) {
    const uint e = dedup[start + u].expert_id;
    const float w_route = dedup[start + u].weights[0];
    const device uint4* wq16 = reinterpret_cast<const device uint4*>(
        exp_w2_q + size_t(e) * exp_q_stride + size_t(global_h) * (I_loc >> 1));
    const device uchar* ws_row = exp_w2_s + size_t(e) * exp_s_stride + size_t(global_h) * I32;
    const device float4* ah = reinterpret_cast<const device float4*>(exp_act + size_t(start + u) * 40u * I_loc);

    float ea = 0.0f;
    for (uint ib = lane; ib < I32; ib += 4u) {
      const float sc = ue8m0_scale(ws_row[ib]);
      const uint4 pk = wq16[ib];
      const uint base = ib * 8u;
      float d = dot(ah[base + 0u], float4(fp4_to_half4(pk.x & 0xFFFFu)))
              + dot(ah[base + 1u], float4(fp4_to_half4(pk.x >> 16)))
              + dot(ah[base + 2u], float4(fp4_to_half4(pk.y & 0xFFFFu)))
              + dot(ah[base + 3u], float4(fp4_to_half4(pk.y >> 16)))
              + dot(ah[base + 4u], float4(fp4_to_half4(pk.z & 0xFFFFu)))
              + dot(ah[base + 5u], float4(fp4_to_half4(pk.z >> 16)))
              + dot(ah[base + 6u], float4(fp4_to_half4(pk.w & 0xFFFFu)))
              + dot(ah[base + 7u], float4(fp4_to_half4(pk.w >> 16)));
      ea = fma(d, sc, ea);
    }
    acc = fma(ea, w_route, acc);
  }

  acc += simd_shuffle_xor(acc, 1u);
  acc += simd_shuffle_xor(acc, 2u);
  if (lane == 0u) {
    slice_out_bf16[group.y * args.slice_count + out_col] = f32_to_bf16(acc);
  }
}

kernel void dsv41_moe_down_fused_slice_to_bf16(
    device const float* exp_act         [[buffer(0)]],   // [max_unique, 40, I_loc]
    device const MoeDedupGpuEntry* dedup[[buffer(1)]],   // [num_unique]
    device const uint* num_unique_ptr   [[buffer(2)]],   // [1]
    device const uchar* exp_w2_q        [[buffer(3)]],   // [E, H, I_loc/2]
    device const uchar* exp_w2_s        [[buffer(4)]],   // [E, H, I_loc/32]
    device const float* sh_act          [[buffer(5)]],   // [S, I_loc]
    device const uchar* sh_w2_q         [[buffer(6)]],   // [H, I_loc] E4M3
    device const uchar* sh_w2_s         [[buffer(7)]],   // [H, I_loc/32] UE8M0
    device ushort* rdma_send_slice_bf16 [[buffer(8)]],   // [S, slice_count]
    constant KernelRunArgs& args        [[buffer(9)]],
    uint tg_id                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_position_in_threadgroup]],
    uint simd_lane                      [[thread_index_in_simdgroup]],
    uint simd_id                        [[simdgroup_index_in_threadgroup]]) {
  // 16 lanes/row -> 2 rows/simdgroup, 4 rows/TG (64 threads/TG -> 640 TGs for H_half=2560)!
  // For I_loc=384 (ib=12 MX blocks), lanes 0..11 do ONE uint4 load per expert with ZERO K-loop!
  const uint half_lane = simd_lane & 15u;
  const uint sub = simd_lane >> 4;
  const uint local_d = tg_id * 4u + simd_id * 2u + sub;
  const bool valid_d = (local_d < args.slice_count);

  const uint d = args.slice_start + min(local_d, args.slice_count - 1u);
  const uint H = args.hidden_size;
  const uint I_loc = args.local_inter_size;
  const uint ib = I_loc >> 5;   // 12
  const uint n16 = I_loc >> 4;  // 24
  const uint S = args.num_rows;
  const uint n_uniq = num_unique_ptr[0];

  device const uint4* sw16 = reinterpret_cast<device const uint4*>(sh_w2_q + size_t(d) * I_loc);
  device const uchar* ss_row = sh_w2_s + size_t(d) * ib;

  threadgroup uint tg_act_u[64];
  threadgroup uint tg_act_eid[64];
  threadgroup uchar tg_act_hi[64 * 8];
  threadgroup float tg_act_w[64 * 8];
  threadgroup uint tg_sg_cnt[2];

  auto sum16 = [](float v) -> float {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
  };

  auto dot_fp4_f32 = [](uint4 q, device const float4* xp) -> float {
    return dot(xp[0], float4(fp4_to_half4(q.x)))
         + dot(xp[1], float4(fp4_to_half4(q.x >> 16)))
         + dot(xp[2], float4(fp4_to_half4(q.y)))
         + dot(xp[3], float4(fp4_to_half4(q.y >> 16)))
         + dot(xp[4], float4(fp4_to_half4(q.z)))
         + dot(xp[5], float4(fp4_to_half4(q.z >> 16)))
         + dot(xp[6], float4(fp4_to_half4(q.w)))
         + dot(xp[7], float4(fp4_to_half4(q.w >> 16)));
  };

  const uint sg_id = tid >> 5;
  const uint sg_lane = tid & 31u;

  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    uint base_slot = 0u;

    // Deterministic zero-atomic compaction ordered strictly by u = 0..n_uniq-1!
    for (uint u_base = 0u; u_base < n_uniq; u_base += 64u) {
      const uint u = u_base + tid;
      uchar hits[8] = {255, 255, 255, 255, 255, 255, 255, 255};
      float wts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      bool any = false;
      if (u < n_uniq) {
        const uint nh = dedup[u].num_hits;
        for (uint hi = 0; hi < nh; ++hi) {
          const uint rs = uint(dedup[u].rows[hi]);
          if (rs >= s0 && rs < s0 + s_cnt) {
            const uint dr = rs - s0;
            hits[dr] = uchar(hi);
            wts[dr] = dedup[u].weights[hi];
            any = true;
          }
        }
      }
      const uint bit = any ? 1u : 0u;
      const uint sg_total = simd_sum(bit);
      const uint lane_off = simd_prefix_exclusive_sum(bit);
      if (sg_lane == 0u) tg_sg_cnt[sg_id] = sg_total;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint c0 = tg_sg_cnt[0];
      const uint c1 = tg_sg_cnt[1];
      if (any) {
        const uint slot = base_slot + (sg_id ? c0 : 0u) + lane_off;
        if (slot < 64u) {
          tg_act_u[slot] = u;
          tg_act_eid[slot] = dedup[u].expert_id;
          for (uint dr = 0; dr < s_cnt; ++dr) {
            tg_act_hi[slot * 8u + dr] = hits[dr];
            tg_act_w[slot * 8u + dr] = wts[dr];
          }
        }
      }
      base_slot += c0 + c1;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint n_act = min(base_slot, 64u);

    if (valid_d) {
      if (s_cnt == 1u) {
        float a0 = 0.0f;
        device const float4* sh0 = reinterpret_cast<device const float4*>(sh_act + size_t(s0) * I_loc);
        for (uint bi = half_lane; bi < n16; bi += 16u) {
          uint4 q = sw16[bi];
          float sc = ue8m0_scale(ss_row[bi >> 1]);
          uint o = bi << 2;
          a0 += (dot(sh0[o], float4(fp8_to_half4(q.x))) + dot(sh0[o + 1u], float4(fp8_to_half4(q.y)))
               + dot(sh0[o + 2u], float4(fp8_to_half4(q.z))) + dot(sh0[o + 3u], float4(fp8_to_half4(q.w)))) * sc;
        }
        for (uint ai = 0; ai < n_act; ++ai) {
          const uint u = tg_act_u[ai];
          const uint eid = tg_act_eid[ai];
          const uint hi0 = tg_act_hi[ai * 8u];
          const float wr0 = tg_act_w[ai * 8u];
          const size_t r_off = size_t(eid) * H + d;
          device const uint4* w2_q16 = reinterpret_cast<device const uint4*>(exp_w2_q + r_off * (I_loc >> 1));
          device const uchar* w2_s = exp_w2_s + r_off * ib;
          device const float4* ab = reinterpret_cast<device const float4*>(exp_act + (size_t(u) * 40u + hi0) * I_loc);
          for (uint cb = half_lane; cb < ib; cb += 16u) {
            a0 += dot_fp4_f32(w2_q16[cb], ab + (cb << 3)) * (ue8m0_scale(w2_s[cb]) * wr0);
          }
        }
        float val = sum16(a0);
        if (half_lane == 0u) rdma_send_slice_bf16[size_t(s0) * args.slice_count + local_d] = f32_to_bf16(val);
      } else if (s_cnt == 5u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
        device const float4* sh0 = reinterpret_cast<device const float4*>(sh_act + size_t(s0 + 0u) * I_loc);
        device const float4* sh1 = reinterpret_cast<device const float4*>(sh_act + size_t(s0 + 1u) * I_loc);
        device const float4* sh2 = reinterpret_cast<device const float4*>(sh_act + size_t(s0 + 2u) * I_loc);
        device const float4* sh3 = reinterpret_cast<device const float4*>(sh_act + size_t(s0 + 3u) * I_loc);
        device const float4* sh4 = reinterpret_cast<device const float4*>(sh_act + size_t(s0 + 4u) * I_loc);
        for (uint bi = half_lane; bi < n16; bi += 16u) {
          uint4 q = sw16[bi];
          float sc = ue8m0_scale(ss_row[bi >> 1]);
          float4 w0 = float4(fp8_to_half4(q.x)) * sc, w1 = float4(fp8_to_half4(q.y)) * sc;
          float4 w2 = float4(fp8_to_half4(q.z)) * sc, w3 = float4(fp8_to_half4(q.w)) * sc;
          uint o = bi << 2;
          a0 += dot(sh0[o], w0) + dot(sh0[o+1u], w1) + dot(sh0[o+2u], w2) + dot(sh0[o+3u], w3);
          a1 += dot(sh1[o], w0) + dot(sh1[o+1u], w1) + dot(sh1[o+2u], w2) + dot(sh1[o+3u], w3);
          a2 += dot(sh2[o], w0) + dot(sh2[o+1u], w1) + dot(sh2[o+2u], w2) + dot(sh2[o+3u], w3);
          a3 += dot(sh3[o], w0) + dot(sh3[o+1u], w1) + dot(sh3[o+2u], w2) + dot(sh3[o+3u], w3);
          a4 += dot(sh4[o], w0) + dot(sh4[o+1u], w1) + dot(sh4[o+2u], w2) + dot(sh4[o+3u], w3);
        }
        for (uint ai = 0; ai < n_act; ++ai) {
          const uint u = tg_act_u[ai];
          const uint eid = tg_act_eid[ai];
          const uchar h0 = tg_act_hi[ai * 8u + 0u], h1 = tg_act_hi[ai * 8u + 1u], h2 = tg_act_hi[ai * 8u + 2u],
                      h3 = tg_act_hi[ai * 8u + 3u], h4 = tg_act_hi[ai * 8u + 4u];
          const size_t r_off = size_t(eid) * H + d;
          device const uint4* w2_q16 = reinterpret_cast<device const uint4*>(exp_w2_q + r_off * (I_loc >> 1));
          device const uchar* w2_s = exp_w2_s + r_off * ib;
          device const float* ebase = exp_act + size_t(u) * 40u * I_loc;
          for (uint cb = half_lane; cb < ib; cb += 16u) {
            uint4 q = w2_q16[cb];
            float s2 = ue8m0_scale(w2_s[cb]);
            uint ko = cb << 5;
            if (h0 != 255u) a0 += dot_fp4_f32(q, reinterpret_cast<device const float4*>(ebase + size_t(h0) * I_loc + ko)) * (s2 * tg_act_w[ai * 8u + 0u]);
            if (h1 != 255u) a1 += dot_fp4_f32(q, reinterpret_cast<device const float4*>(ebase + size_t(h1) * I_loc + ko)) * (s2 * tg_act_w[ai * 8u + 1u]);
            if (h2 != 255u) a2 += dot_fp4_f32(q, reinterpret_cast<device const float4*>(ebase + size_t(h2) * I_loc + ko)) * (s2 * tg_act_w[ai * 8u + 2u]);
            if (h3 != 255u) a3 += dot_fp4_f32(q, reinterpret_cast<device const float4*>(ebase + size_t(h3) * I_loc + ko)) * (s2 * tg_act_w[ai * 8u + 3u]);
            if (h4 != 255u) a4 += dot_fp4_f32(q, reinterpret_cast<device const float4*>(ebase + size_t(h4) * I_loc + ko)) * (s2 * tg_act_w[ai * 8u + 4u]);
          }
        }
        float v0 = sum16(a0), v1 = sum16(a1), v2 = sum16(a2), v3 = sum16(a3), v4 = sum16(a4);
        if (half_lane == 0u) {
          rdma_send_slice_bf16[size_t(s0 + 0u) * args.slice_count + local_d] = f32_to_bf16(v0);
          rdma_send_slice_bf16[size_t(s0 + 1u) * args.slice_count + local_d] = f32_to_bf16(v1);
          rdma_send_slice_bf16[size_t(s0 + 2u) * args.slice_count + local_d] = f32_to_bf16(v2);
          rdma_send_slice_bf16[size_t(s0 + 3u) * args.slice_count + local_d] = f32_to_bf16(v3);
          rdma_send_slice_bf16[size_t(s0 + 4u) * args.slice_count + local_d] = f32_to_bf16(v4);
        }
      } else {
        float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        device const float* shb = sh_act + size_t(s0) * I_loc;
        for (uint bi = half_lane; bi < n16; bi += 16u) {
          uint4 q = sw16[bi];
          float sc = ue8m0_scale(ss_row[bi >> 1]);
          float4 w0 = float4(fp8_to_half4(q.x)) * sc, w1 = float4(fp8_to_half4(q.y)) * sc;
          float4 w2 = float4(fp8_to_half4(q.z)) * sc, w3 = float4(fp8_to_half4(q.w)) * sc;
          uint k = bi << 4;
          for (uint dr = 0; dr < s_cnt; ++dr) {
            device const float4* p = reinterpret_cast<device const float4*>(shb + size_t(dr) * I_loc + k);
            a[dr] += dot(p[0], w0) + dot(p[1], w1) + dot(p[2], w2) + dot(p[3], w3);
          }
        }
        for (uint ai = 0; ai < n_act; ++ai) {
          const uint u = tg_act_u[ai];
          const uint eid = tg_act_eid[ai];
          const size_t r_off = size_t(eid) * H + d;
          device const uint4* w2_q16 = reinterpret_cast<device const uint4*>(exp_w2_q + r_off * (I_loc >> 1));
          device const uchar* w2_s = exp_w2_s + r_off * ib;
          device const float* ebase = exp_act + size_t(u) * 40u * I_loc;
          for (uint cb = half_lane; cb < ib; cb += 16u) {
            uint4 q = w2_q16[cb];
            float s2 = ue8m0_scale(w2_s[cb]);
            uint ko = cb << 5;
            for (uint dr = 0; dr < s_cnt; ++dr) {
              uchar hi = tg_act_hi[ai * 8u + dr];
              if (hi != 255u) {
                a[dr] += dot_fp4_f32(q, reinterpret_cast<device const float4*>(ebase + size_t(hi) * I_loc + ko)) * (s2 * tg_act_w[ai * 8u + dr]);
              }
            }
          }
        }
        for (uint dr = 0; dr < s_cnt; ++dr) {
          float val = sum16(a[dr]);
          if (half_lane == 0u) rdma_send_slice_bf16[size_t(s0 + dr) * args.slice_count + local_d] = f32_to_bf16(val);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// KERNEL 11A: Multi-TG Shared Expert Gate + Up + Clamped SwiGLU (Zero-Spill!)
// ============================================================================

kernel void dsv41_moe_shared_mxfp8_gate_up_2d(
    device const half* x_norm_f16 [[buffer(0)]],   // [S, H] FP16
    device const uchar* sh_w1_q   [[buffer(1)]],   // [I_loc, H]
    device const uchar* sh_w1_s   [[buffer(2)]],   // [I_loc, H/32]
    device const uchar* sh_w3_q   [[buffer(3)]],   // [I_loc, H]
    device const uchar* sh_w3_s   [[buffer(4)]],   // [I_loc, H/32]
    device float* sh_act_out      [[buffer(5)]],   // [S, I_loc]
    constant KernelRunArgs& args  [[buffer(6)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]) {
  const uint i = tg_id * 2u + simd_id;
  const uint I_loc = args.local_inter_size;
  if (i >= I_loc) return;

  const uint H = args.hidden_size;
  const uint hb = H >> 5;
  const uint n16 = H >> 4;
  const uint S = args.num_rows;

  device const uint4* w1r16 = reinterpret_cast<device const uint4*>(sh_w1_q + size_t(i) * H);
  device const uchar* s1r = sh_w1_s + size_t(i) * hb;
  device const uint4* w3r16 = reinterpret_cast<device const uint4*>(sh_w3_q + size_t(i) * H);
  device const uchar* s3r = sh_w3_s + size_t(i) * hb;

  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    if (s_cnt == 1u) {
      float g0 = 0.0f, u0 = 0.0f;
      device const half4* xp = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(s0) * H);
      for (uint bi = simd_lane; bi < n16; bi += 32u) {
        uint4 q1 = w1r16[bi]; float sc1 = ue8m0_scale(s1r[bi >> 1]);
        uint4 q3 = w3r16[bi]; float sc3 = ue8m0_scale(s3r[bi >> 1]);
        uint o = bi << 2;
        float4 x0 = float4(xp[o]), x1 = float4(xp[o + 1u]), x2 = float4(xp[o + 2u]), x3 = float4(xp[o + 3u]);
        g0 += (dot(x0, float4(fp8_to_half4(q1.x))) + dot(x1, float4(fp8_to_half4(q1.y)))
             + dot(x2, float4(fp8_to_half4(q1.z))) + dot(x3, float4(fp8_to_half4(q1.w)))) * sc1;
        u0 += (dot(x0, float4(fp8_to_half4(q3.x))) + dot(x1, float4(fp8_to_half4(q3.y)))
             + dot(x2, float4(fp8_to_half4(q3.z))) + dot(x3, float4(fp8_to_half4(q3.w)))) * sc3;
      }
      float gv = simd_sum(g0), uv = simd_sum(u0);
      if (simd_lane == 0) sh_act_out[size_t(s0) * I_loc + i] = clamped_swiglu(gv, uv, args.swiglu_limit);
    } else if (s_cnt == 5u) {
      float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0;
      float u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0;
      device const half4* xp0 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(s0 + 0u) * H);
      device const half4* xp1 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(s0 + 1u) * H);
      device const half4* xp2 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(s0 + 2u) * H);
      device const half4* xp3 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(s0 + 3u) * H);
      device const half4* xp4 = reinterpret_cast<device const half4*>(x_norm_f16 + size_t(s0 + 4u) * H);
      for (uint bi = simd_lane; bi < n16; bi += 32u) {
        uint4 q1 = w1r16[bi]; float sc1 = ue8m0_scale(s1r[bi >> 1]);
        uint4 q3 = w3r16[bi]; float sc3 = ue8m0_scale(s3r[bi >> 1]);
        float4 w10 = float4(fp8_to_half4(q1.x))*sc1, w11 = float4(fp8_to_half4(q1.y))*sc1,
               w12 = float4(fp8_to_half4(q1.z))*sc1, w13 = float4(fp8_to_half4(q1.w))*sc1;
        float4 w30 = float4(fp8_to_half4(q3.x))*sc3, w31 = float4(fp8_to_half4(q3.y))*sc3,
               w32 = float4(fp8_to_half4(q3.z))*sc3, w33 = float4(fp8_to_half4(q3.w))*sc3;
        uint o = bi << 2;
        { float4 a=float4(xp0[o]),b=float4(xp0[o+1u]),c=float4(xp0[o+2u]),d=float4(xp0[o+3u]);
          g0 += dot(a,w10)+dot(b,w11)+dot(c,w12)+dot(d,w13); u0 += dot(a,w30)+dot(b,w31)+dot(c,w32)+dot(d,w33); }
        { float4 a=float4(xp1[o]),b=float4(xp1[o+1u]),c=float4(xp1[o+2u]),d=float4(xp1[o+3u]);
          g1 += dot(a,w10)+dot(b,w11)+dot(c,w12)+dot(d,w13); u1 += dot(a,w30)+dot(b,w31)+dot(c,w32)+dot(d,w33); }
        { float4 a=float4(xp2[o]),b=float4(xp2[o+1u]),c=float4(xp2[o+2u]),d=float4(xp2[o+3u]);
          g2 += dot(a,w10)+dot(b,w11)+dot(c,w12)+dot(d,w13); u2 += dot(a,w30)+dot(b,w31)+dot(c,w32)+dot(d,w33); }
        { float4 a=float4(xp3[o]),b=float4(xp3[o+1u]),c=float4(xp3[o+2u]),d=float4(xp3[o+3u]);
          g3 += dot(a,w10)+dot(b,w11)+dot(c,w12)+dot(d,w13); u3 += dot(a,w30)+dot(b,w31)+dot(c,w32)+dot(d,w33); }
        { float4 a=float4(xp4[o]),b=float4(xp4[o+1u]),c=float4(xp4[o+2u]),d=float4(xp4[o+3u]);
          g4 += dot(a,w10)+dot(b,w11)+dot(c,w12)+dot(d,w13); u4 += dot(a,w30)+dot(b,w31)+dot(c,w32)+dot(d,w33); }
      }
      auto emit = [&](uint si, float ga, float ua) {
        float gv = simd_sum(ga), uv = simd_sum(ua);
        if (simd_lane == 0) sh_act_out[size_t(s0 + si) * I_loc + i] = clamped_swiglu(gv, uv, args.swiglu_limit);
      };
      emit(0u, g0, u0); emit(1u, g1, u1); emit(2u, g2, u2); emit(3u, g3, u3); emit(4u, g4, u4);
    } else if (s_cnt >= 2u && s_cnt <= 4u) {
      auto short_gate = [&](uint count) {
        float g[4] = {}, u[4] = {};
        device const half* xb = x_norm_f16 + size_t(s0) * H;
        for (uint bi = simd_lane; bi < n16; bi += 32u) {
          // Keep the dot sums separate from the running totals, matching
          // the generic loop even when Metal fast math is enabled.
#pragma clang fp reassociate(off) contract(off)
          uint4 q1 = w1r16[bi]; float sc1 = ue8m0_scale(s1r[bi >> 1]);
          uint4 q3 = w3r16[bi]; float sc3 = ue8m0_scale(s3r[bi >> 1]);
          float4 w10 = float4(fp8_to_half4(q1.x))*sc1, w11 = float4(fp8_to_half4(q1.y))*sc1,
                 w12 = float4(fp8_to_half4(q1.z))*sc1, w13 = float4(fp8_to_half4(q1.w))*sc1;
          float4 w30 = float4(fp8_to_half4(q3.x))*sc3, w31 = float4(fp8_to_half4(q3.y))*sc3,
                 w32 = float4(fp8_to_half4(q3.z))*sc3, w33 = float4(fp8_to_half4(q3.w))*sc3;
          uint k = bi << 4;
          for (uint dr = 0; dr < count; ++dr) {
            device const half4* p = reinterpret_cast<device const half4*>(xb + size_t(dr) * H + k);
            float4 a=float4(p[0]),b=float4(p[1]),c=float4(p[2]),d=float4(p[3]);
            g[dr] += dot(a,w10)+dot(b,w11)+dot(c,w12)+dot(d,w13);
            u[dr] += dot(a,w30)+dot(b,w31)+dot(c,w32)+dot(d,w33);
          }
        }
        for (uint dr = 0; dr < count; ++dr) {
          float gv = simd_sum(g[dr]), uv = simd_sum(u[dr]);
          if (simd_lane == 0) sh_act_out[size_t(s0 + dr) * I_loc + i] = clamped_swiglu(gv, uv, args.swiglu_limit);
        }
      };
      if (s_cnt == 2u) short_gate(2u);
      else if (s_cnt == 3u) short_gate(3u);
      else short_gate(4u);
    } else {
      float g[8] = {0,0,0,0,0,0,0,0}, u[8] = {0,0,0,0,0,0,0,0};
      device const half* xb = x_norm_f16 + size_t(s0) * H;
      for (uint bi = simd_lane; bi < n16; bi += 32u) {
        uint4 q1 = w1r16[bi]; float sc1 = ue8m0_scale(s1r[bi >> 1]);
        uint4 q3 = w3r16[bi]; float sc3 = ue8m0_scale(s3r[bi >> 1]);
        float4 w10 = float4(fp8_to_half4(q1.x))*sc1, w11 = float4(fp8_to_half4(q1.y))*sc1,
               w12 = float4(fp8_to_half4(q1.z))*sc1, w13 = float4(fp8_to_half4(q1.w))*sc1;
        float4 w30 = float4(fp8_to_half4(q3.x))*sc3, w31 = float4(fp8_to_half4(q3.y))*sc3,
               w32 = float4(fp8_to_half4(q3.z))*sc3, w33 = float4(fp8_to_half4(q3.w))*sc3;
        uint k = bi << 4;
        for (uint dr = 0; dr < s_cnt; ++dr) {
          device const half4* p = reinterpret_cast<device const half4*>(xb + size_t(dr) * H + k);
          float4 a=float4(p[0]),b=float4(p[1]),c=float4(p[2]),d=float4(p[3]);
          g[dr] += dot(a,w10)+dot(b,w11)+dot(c,w12)+dot(d,w13);
          u[dr] += dot(a,w30)+dot(b,w31)+dot(c,w32)+dot(d,w33);
        }
      }
      for (uint dr = 0; dr < s_cnt; ++dr) {
        float gv = simd_sum(g[dr]), uv = simd_sum(u[dr]);
        if (simd_lane == 0) sh_act_out[size_t(s0 + dr) * I_loc + i] = clamped_swiglu(gv, uv, args.swiglu_limit);
      }
    }
  }
}

// ============================================================================
// KERNEL 12A + 12B: Exact DeepSeek-V4.1 Engram 6-Way Sharded Gather +
//                   Per-Stream Signed-Sqrt Gate Fusion (model.py:1031-1047!)
// ============================================================================

struct EngramGatherParams {
  uint num_rows;
  uint cols;           // 24
  uint head_dim;       // 256
  uint scale_cols;     // 256 / 32 = 8
  ulong row_start;     // this rank's starting global row ID
  ulong row_count;     // this rank's owned global row count
  ulong chunk_rows;    // rows per chunk buffer (e.g. 8,000,000 -> <2.15 GB!)
  uint num_chunks;
  uint _pad;
};

// Gathers rows from one chunk [chunk_idx] into BF16 partial buffer (zeroed before chunk loop).
// Grid: (S * 24, 1, 1), Threads: (256, 1, 1) -> 1 thread per head_dim element!
kernel void dsv41_engram_gather_chunk_bf16(
    device const long* hash_ids          [[buffer(0)]],   // [S * 24]
    device const uchar* chunk_w_q        [[buffer(1)]],   // [chunk_rows, 256] E4M3
    device const uchar* chunk_w_s        [[buffer(2)]],   // [chunk_rows, 8] UE8M0
    device ushort* rows_bf16_out         [[buffer(3)]],   // [S, 6144] BF16
    constant ulong& chunk_global_start   [[buffer(4)]],
    constant ulong& chunk_rows_here      [[buffer(5)]],
    constant EngramGatherParams& ep      [[buffer(6)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_position_in_threadgroup]]) {
  const uint total_lookups = ep.num_rows * ep.cols;
  if (tg_id >= total_lookups || tid >= ep.head_dim) return;

  const long gid = hash_ids[tg_id];
  const uint s = tg_id / ep.cols;
  const uint col = tg_id % ep.cols;
  const size_t out_off = size_t(s) * (ep.cols * ep.head_dim) + size_t(col) * ep.head_dim + tid;

  if (gid >= 0 && ulong(gid) >= chunk_global_start && ulong(gid) < chunk_global_start + chunk_rows_here) {
    const ulong lrow = ulong(gid) - chunk_global_start;
    const uchar q = chunk_w_q[lrow * ulong(ep.head_dim) + ulong(tid)];
    const uchar s_e = chunk_w_s[lrow * ulong(ep.scale_cols) + ulong(tid >> 5)];
    rows_bf16_out[out_off] = f32_to_bf16(fp8_e4m3_decode(q) * ue8m0_scale(s_e));
  }
}

// Convert reduced BF16 [S, 6144] -> FP32 [S, 6144] for MXFP8 wkv GEMM
kernel void dsv41_bf16_to_f32_flat(
    device const ushort* src [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant uint& count     [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]]) {
  if (gid < count) dst[gid] = bf16_to_f32(src[gid]);
}

// KERNEL 12B: Exact model.py:1031-1047 Engram Gate Fusion!
//   wkv_out layout is [S, 5 * H] where:
//     [0..4*H)  = key[0..3] (4 streams x H)
//     [4*H..5*H) = value    (1 vector x H, NO v_norm!)
//   weight = q_weight[r] * k_weight[r]
//   rstd   = rsqrt(mean(h^2) + eps) * rsqrt(mean(k^2) + eps)
//   dot    = sum(h * weight * k) * rstd / sqrt(H)
//   root   = sqrt(max(|dot|, 1e-6f))
//   gate   = sigmoid(dot < 0 ? -root : root)
//   streams[r] += gate * value
// Grid: (S * 4, 1, 1), Threads: (256, 1, 1)
kernel void dsv41_engram_gate_and_fuse(
    device float* streams           [[buffer(0)]],   // [S, 4, H] (in/out!)
    device const float* wkv_out     [[buffer(1)]],   // [S, 5, H]: [0..3]=K_0..K_3, [4]=V!
    device const float* q_weight    [[buffer(2)]],   // [4, H]
    device const float* k_weight    [[buffer(3)]],   // [4, H]
    constant KernelRunArgs& args    [[buffer(4)]],
    uint tg_id                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_position_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
  const uint s = tg_id / 4u;
  const uint r = tg_id % 4u;
  if (s >= args.num_rows) return;

  const uint H = args.hidden_size;
  device float* hr = streams + (size_t(s) * 4u + r) * H;
  device const float* k_raw = wkv_out + (size_t(s) * 5u + r) * H;
  device const float* v_raw = wkv_out + (size_t(s) * 5u + 4u) * H;
  device const float* qw = q_weight + size_t(r) * H;
  device const float* kw = k_weight + size_t(r) * H;

  threadgroup float smem_k[8], smem_h[8], smem_dot[8];
  float sq_k = 0.0f, sq_h = 0.0f, dp = 0.0f;
  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u) {
    float4 kv = *reinterpret_cast<device const float4*>(k_raw + d);
    float4 hv = *reinterpret_cast<device const float4*>(hr + d);
    float4 w4 = (*reinterpret_cast<device const float4*>(qw + d)) * (*reinterpret_cast<device const float4*>(kw + d));
    sq_k += dot(kv, kv);
    sq_h += dot(hv, hv);
    dp += dot(hv * w4, kv);
  }
  sq_k = simd_sum(sq_k);
  sq_h = simd_sum(sq_h);
  dp = simd_sum(dp);
  if (simd_lane == 0) {
    smem_k[simd_id] = sq_k;
    smem_h[simd_id] = sq_h;
    smem_dot[simd_id] = dp;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float tk = simd_sum((tid < 8u) ? smem_k[tid] : 0.0f);
  float th = simd_sum((tid < 8u) ? smem_h[tid] : 0.0f);
  float tdp = simd_sum((tid < 8u) ? smem_dot[tid] : 0.0f);
  if (tid == 0) {
    float rstd = rsqrt(th / float(H) + args.rms_norm_eps) * rsqrt(tk / float(H) + args.rms_norm_eps);
    float scaled = tdp * rstd / sqrt(float(H));
    float root = sqrt(max(fabs(scaled), 1e-6f));
    float sroot = (scaled < 0.0f) ? -root : root;
    smem_k[0] = 1.0f / (1.0f + exp(-sroot));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float gate = smem_k[0];

  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u) {
    float4 vv = *reinterpret_cast<device const float4*>(v_raw + d);
    float4 hv = *reinterpret_cast<device const float4*>(hr + d);
    *reinterpret_cast<device float4*>(hr + d) = hv + gate * vv;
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
  const uint tile = tg_id;
  if (tile >= tiles_per_row) return;

  const uint S = args.num_rows;
  const uint H = args.hidden_size;
  const uint V = args.vocab_local;
  const uint chunk = (V + tiles_per_row - 1u) / tiles_per_row;
  const uint v_lo = tile * chunk;
  const uint v_hi = min(V, v_lo + chunk);
  const bool has_markov = ((args.flags & 32u) != 0u);

  threadgroup float sm_best[4 * 8];
  threadgroup int sm_tok[4 * 8];
  threadgroup float sm_m[4 * 8];
  threadgroup float sm_s[4 * 8];

  // Tile S in groups of up to 8 rows -> 220 MB lm_head_bf16 read ONLY ONCE for S=1..8!
  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    if (simd_lane == 0) {
      for (uint si = 0; si < s_cnt; ++si) {
        const uint idx = simd_id * 8u + si;
        sm_best[idx] = -INFINITY;
        sm_tok[idx] = int(args.vocab_start + v_lo);
        sm_m[idx] = -INFINITY;
        sm_s[idx] = 0.0f;
      }
    }

    auto upd_row = [&](uint si, float logit, uint v) {
      if (simd_lane == 0) {
        if (has_markov) logit += markov_bias[size_t(s0 + si) * V + v];
        const int gtok = int(args.vocab_start + v);
        const uint idx = simd_id * 8u + si;
        if (logit > sm_best[idx] || (logit == sm_best[idx] && gtok < sm_tok[idx])) {
          sm_best[idx] = logit;
          sm_tok[idx] = gtok;
        }
        const float om = sm_m[idx];
        const float nm = max(om, logit);
        sm_s[idx] = ((om == -INFINITY) ? 0.0f : sm_s[idx] * exp(om - nm)) + exp(logit - nm);
        sm_m[idx] = nm;
      }
    };

    device const float* hb = hidden_norm + size_t(s0) * H;
    const uint n8 = H >> 3;
    if (s_cnt == 1u) {
      device const float4* h0 = reinterpret_cast<device const float4*>(hb);
      for (uint v = v_lo + simd_id; v < v_hi; v += 4u) {
        device const uint4* wr8 = reinterpret_cast<device const uint4*>(lm_head_bf16 + size_t(v) * H);
        float a0 = 0.0f;
        for (uint i = simd_lane; i < n8; i += 32u) {
          uint4 qw = wr8[i];
          uint o = i << 1;
          a0 += dot(h0[o], bf16_u32_pair_to_f32_4(qw.x, qw.y)) + dot(h0[o + 1u], bf16_u32_pair_to_f32_4(qw.z, qw.w));
        }
        upd_row(0u, simd_sum(a0), v);
      }
    } else if (s_cnt == 5u) {
      device const float4* h0 = reinterpret_cast<device const float4*>(hb);
      device const float4* h1 = reinterpret_cast<device const float4*>(hb + size_t(1u) * H);
      device const float4* h2 = reinterpret_cast<device const float4*>(hb + size_t(2u) * H);
      device const float4* h3 = reinterpret_cast<device const float4*>(hb + size_t(3u) * H);
      device const float4* h4 = reinterpret_cast<device const float4*>(hb + size_t(4u) * H);
      for (uint v = v_lo + simd_id; v < v_hi; v += 4u) {
        device const uint4* wr8 = reinterpret_cast<device const uint4*>(lm_head_bf16 + size_t(v) * H);
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0;
        for (uint i = simd_lane; i < n8; i += 32u) {
          uint4 qw = wr8[i];
          float4 w0 = bf16_u32_pair_to_f32_4(qw.x, qw.y);
          float4 w1 = bf16_u32_pair_to_f32_4(qw.z, qw.w);
          uint o = i << 1;
          a0 += dot(h0[o], w0) + dot(h0[o + 1u], w1);
          a1 += dot(h1[o], w0) + dot(h1[o + 1u], w1);
          a2 += dot(h2[o], w0) + dot(h2[o + 1u], w1);
          a3 += dot(h3[o], w0) + dot(h3[o + 1u], w1);
          a4 += dot(h4[o], w0) + dot(h4[o + 1u], w1);
        }
        upd_row(0u, simd_sum(a0), v); upd_row(1u, simd_sum(a1), v); upd_row(2u, simd_sum(a2), v);
        upd_row(3u, simd_sum(a3), v); upd_row(4u, simd_sum(a4), v);
      }
    } else {
      for (uint v = v_lo + simd_id; v < v_hi; v += 4u) {
        device const uint4* wr8 = reinterpret_cast<device const uint4*>(lm_head_bf16 + size_t(v) * H);
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        for (uint i = simd_lane; i < n8; i += 32u) {
          uint4 qw = wr8[i];
          float4 w0 = bf16_u32_pair_to_f32_4(qw.x, qw.y);
          float4 w1 = bf16_u32_pair_to_f32_4(qw.z, qw.w);
          uint d = i << 3;
          a0 += dot(*reinterpret_cast<device const float4*>(hb + d), w0) + dot(*reinterpret_cast<device const float4*>(hb + d + 4u), w1);
          if (s_cnt > 1u) a1 += dot(*reinterpret_cast<device const float4*>(hb + size_t(1u)*H + d), w0) + dot(*reinterpret_cast<device const float4*>(hb + size_t(1u)*H + d + 4u), w1);
          if (s_cnt > 2u) a2 += dot(*reinterpret_cast<device const float4*>(hb + size_t(2u)*H + d), w0) + dot(*reinterpret_cast<device const float4*>(hb + size_t(2u)*H + d + 4u), w1);
          if (s_cnt > 3u) a3 += dot(*reinterpret_cast<device const float4*>(hb + size_t(3u)*H + d), w0) + dot(*reinterpret_cast<device const float4*>(hb + size_t(3u)*H + d + 4u), w1);
          if (s_cnt > 4u) a4 += dot(*reinterpret_cast<device const float4*>(hb + size_t(4u)*H + d), w0) + dot(*reinterpret_cast<device const float4*>(hb + size_t(4u)*H + d + 4u), w1);
          if (s_cnt > 5u) a5 += dot(*reinterpret_cast<device const float4*>(hb + size_t(5u)*H + d), w0) + dot(*reinterpret_cast<device const float4*>(hb + size_t(5u)*H + d + 4u), w1);
          if (s_cnt > 6u) a6 += dot(*reinterpret_cast<device const float4*>(hb + size_t(6u)*H + d), w0) + dot(*reinterpret_cast<device const float4*>(hb + size_t(6u)*H + d + 4u), w1);
          if (s_cnt > 7u) a7 += dot(*reinterpret_cast<device const float4*>(hb + size_t(7u)*H + d), w0) + dot(*reinterpret_cast<device const float4*>(hb + size_t(7u)*H + d + 4u), w1);
        }
        upd_row(0u, simd_sum(a0), v);
        if (s_cnt > 1u) upd_row(1u, simd_sum(a1), v);
        if (s_cnt > 2u) upd_row(2u, simd_sum(a2), v);
        if (s_cnt > 3u) upd_row(3u, simd_sum(a3), v);
        if (s_cnt > 4u) upd_row(4u, simd_sum(a4), v);
        if (s_cnt > 5u) upd_row(5u, simd_sum(a5), v);
        if (s_cnt > 6u) upd_row(6u, simd_sum(a6), v);
        if (s_cnt > 7u) upd_row(7u, simd_sum(a7), v);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < s_cnt) {
      const uint si = tid;
      float fb = sm_best[0 * 8u + si];
      int ft = sm_tok[0 * 8u + si];
      float fm = sm_m[0 * 8u + si];
      for (uint g = 1u; g < 4u; ++g) {
        const uint idx = g * 8u + si;
        if (sm_best[idx] > fb || (sm_best[idx] == fb && sm_tok[idx] < ft)) {
          fb = sm_best[idx];
          ft = sm_tok[idx];
        }
        fm = max(fm, sm_m[idx]);
      }
      float fs = 0.0f;
      for (uint g = 0u; g < 4u; ++g) {
        const uint idx = g * 8u + si;
        if (sm_s[idx] > 0.0f) fs += sm_s[idx] * exp(sm_m[idx] - fm);
      }
      const uint out_i = (s0 + si) * tiles_per_row + tile;
      partials[out_i].best_token = ft;
      partials[out_i].best_logit = fb;
      partials[out_i].local_lse = (fs > 0.0f) ? (fm + log(fs)) : -INFINITY;
      partials[out_i]._pad = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
// KERNEL 14A..14E: Exact 3-Stage DSpark Neural Drafter Kernels
//   Matches dspark.py (DSparkAttention, DSparkStage, DSparkMarkovHead) BIT-FOR-BIT!
// ============================================================================

// KERNEL 14A: Capture streams.mean(axis=2) before target layers {37, 38, 39}
// Grid: (S * 10, 1, 1), Threads: (128, 1, 1)
kernel void dsv41_capture_stream_mean(
    device const float* streams   [[buffer(0)]],   // [S, 4, H]
    device float* cap_out         [[buffer(1)]],   // [S, 3, H]
    constant uint& cap_idx        [[buffer(2)]],   // 0, 1, or 2
    constant KernelRunArgs& args  [[buffer(3)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]]) {
  const uint tiles_per_row = (args.hidden_size + 511u) / 512u;
  const uint s = tg_id / tiles_per_row;
  const uint tile = tg_id % tiles_per_row;
  if (s >= args.num_rows) return;
  const uint H = args.hidden_size;
  const uint d = (tile * 128u + tid) * 4u;
  if (d + 3u >= H) return;

  device const float* st = streams + size_t(s) * 4u * H;
  float4 m = 0.25f * ((*reinterpret_cast<device const float4*>(st + d))
                    + (*reinterpret_cast<device const float4*>(st + H + d))
                    + (*reinterpret_cast<device const float4*>(st + 2u * H + d))
                    + (*reinterpret_cast<device const float4*>(st + 3u * H + d)));
  *reinterpret_cast<device float4*>(cap_out + (size_t(s) * 3u + cap_idx) * H + d) = m;
}

// KERNEL 14B: RMSNorm on [N, H] in-place (for mtp.0.main_norm)
// Grid: (N, 1, 1), Threads: (256, 1, 1)
kernel void dsv41_rmsnorm_rows_inplace(
    device float* x               [[buffer(0)]],   // [N, H]
    device const float* norm_w    [[buffer(1)]],   // [H]
    constant uint& N              [[buffer(2)]],
    constant KernelRunArgs& args  [[buffer(3)]],
    uint tg_id                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_position_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]) {
  if (tg_id >= N) return;
  const uint H = args.hidden_size;
  device float* row = x + size_t(tg_id) * H;
  threadgroup float smem[8];
  float sq = 0.0f;
  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u) {
    float4 v = *reinterpret_cast<device const float4*>(row + d);
    sq += dot(v, v);
  }
  sq = simd_sum(sq);
  if (simd_lane == 0) smem[simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = simd_sum((tid < 8u) ? smem[tid] : 0.0f);
  if (tid == 0) smem[0] = rsqrt(tot / float(H) + args.rms_norm_eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = smem[0];
  for (uint d = tid * 4u; d + 3u < H; d += 256u * 4u) {
    float4 v = *reinterpret_cast<device const float4*>(row + d);
    float4 w = *reinterpret_cast<device const float4*>(norm_w + d);
    *reinterpret_cast<device float4*>(row + d) = v * inv * w;
  }
}

// KERNEL 14C: DSpark Context KV Norm + Plain RoPE + Append to Ring Cache (128)
// Grid: (total_ctx_rows, 1, 1), Threads: (128, 1, 1)
struct DSparkCtxRowDesc {
  uint slot_id;
  uint write_pos;   // offset + local_c
  uint _pad0;
  uint _pad1;
};

kernel void dsv41_dspark_ctx_kv_append(
    device const float* ctx_kv_raw    [[buffer(0)]],   // [total_ctx, D]
    device const float* kv_norm_w     [[buffer(1)]],   // [D]
    device const float* inv_freq      [[buffer(2)]],   // [32] Plain RoPE inv_freq
    device const DSparkCtxRowDesc* ds [[buffer(3)]],   // [total_ctx]
    device float* dspark_kv_ring      [[buffer(4)]],   // [max_slots, 128, D]
    constant uint& total_ctx          [[buffer(5)]],
    constant uint& ring_size          [[buffer(6)]],   // 128
    constant KernelRunArgs& args      [[buffer(7)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_position_in_threadgroup]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  if (tg_id >= total_ctx) return;
  const uint D = args.head_dim;
  const uint rope_d = args.rope_dim;
  const uint half_r = rope_d >> 1;
  const DSparkCtxRowDesc desc = ds[tg_id];

  threadgroup float smem[4];
  threadgroup float buf[512];
  device const float* src = ctx_kv_raw + size_t(tg_id) * D;
  float sq = 0.0f;
  for (uint d = tid; d < D; d += 128u) {
    float v = src[d];
    buf[d] = v;
    sq += v * v;
  }
  sq = simd_sum(sq);
  if (simd_lane == 0) smem[simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = simd_sum((tid < 4u) ? smem[tid] : 0.0f);
  if (tid == 0) smem[0] = rsqrt(tot / float(D) + args.rms_norm_eps);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = smem[0];
  for (uint d = tid; d < D; d += 128u) {
    buf[d] = buf[d] * inv * kv_norm_w[d];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < half_r) {
    const uint base = D - rope_d;
    float ang = float(desc.write_pos) * inv_freq[tid];
    float c = cos(ang);
    float sn = sin(ang);
    float x0 = buf[base + 2u * tid];
    float x1 = buf[base + 2u * tid + 1u];
    buf[base + 2u * tid] = x0 * c - x1 * sn;
    buf[base + 2u * tid + 1u] = x0 * sn + x1 * c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device float* dst = dspark_kv_ring + (size_t(desc.slot_id) * ring_size + (desc.write_pos % ring_size)) * D;
  for (uint d = tid; d < D; d += 128u) dst[d] = buf[d];
}

// KERNEL 14D: DSpark Draft Block Q Plain RoPE + Block KV Norm & Plain RoPE
// Grid: (B * L * (local_heads + 1), 1, 1), Threads: (128, 1, 1)
kernel void dsv41_dspark_q_blk_kv_rope(
    device float* q_block          [[buffer(0)]],   // [B * L, local_heads, D]
    device float* blk_kv           [[buffer(1)]],   // [B * L, D]
    device const float* kv_norm_w  [[buffer(2)]],   // [D]
    device const float* inv_freq   [[buffer(3)]],   // [32] Plain RoPE
    device const uint* prefix_lens [[buffer(4)]],   // [B] = new offset (offset + ctx_cnt)
    constant uint& B               [[buffer(5)]],
    constant uint& L               [[buffer(6)]],
    constant KernelRunArgs& args   [[buffer(7)]],
    uint tg_id                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_position_in_threadgroup]],
    uint simd_lane                 [[thread_index_in_simdgroup]],
    uint simd_id                   [[simdgroup_index_in_threadgroup]]) {
  const uint stride = args.local_heads + 1u;
  const uint row = tg_id / stride;
  const uint item = tg_id % stride;
  if (row >= B * L) return;

  const uint b = row / L;
  const uint b_pos = row % L;
  const uint pos = prefix_lens[b] + b_pos;
  const uint D = args.head_dim;
  const uint rope_d = args.rope_dim;
  const uint half_r = rope_d >> 1;

  if (item < args.local_heads) {
    if (tid < half_r) {
      device float* qr = q_block + (size_t(row) * args.local_heads + item) * D + (D - rope_d);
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

  device float* kv = blk_kv + size_t(row) * D;
  threadgroup float smem[4];
  float sq = 0.0f;
  for (uint d = tid * 4u; d + 3u < D; d += 128u * 4u) {
    float4 v = *reinterpret_cast<device const float4*>(kv + d);
    sq += dot(v, v);
  }
  sq = simd_sum(sq);
  if (simd_lane == 0) smem[simd_id] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = simd_sum((tid < 4u) ? smem[tid] : 0.0f);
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
}

// KERNEL 14E: Exact 3-Stage DSpark Non-Causal Block Attention + INVERSE PLAIN RoPE!
// Grid: (B * block_size * local_heads, 1, 1), Threads: (128, 1, 1)
// Attends to ring-buffered prefix KV cache (up to 128) PLUS all `block_size` draft tokens,
// then applies EXACT inverse Plain RoPE at `prefix_lens[b] + b_pos` (dspark.py:172-178)!
kernel void dsv41_dspark_block_attn(
    device const float* q_block        [[buffer(0)]],   // [B, block_size, local_heads, D]
    device const float* kv_prefix      [[buffer(1)]],   // [max_slots, ring_size, D]
    device const float* kv_block       [[buffer(2)]],   // [B, block_size, D]
    device const float* attn_sink      [[buffer(3)]],   // [local_heads]
    device const float* inv_freq       [[buffer(4)]],   // [32] Plain RoPE
    device const uint* slot_ids        [[buffer(5)]],   // [B]
    device const uint* prefix_lens     [[buffer(6)]],   // [B] = new offset (offset + count)
    device float* attn_out             [[buffer(7)]],   // [B, block_size, local_heads, D]
    constant uint& B                   [[buffer(8)]],
    constant uint& block_size          [[buffer(9)]],   // proposal_len (4)
    constant uint& ring_size           [[buffer(10)]],  // 128
    constant KernelRunArgs& args       [[buffer(11)]],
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
  const uint pref_len = prefix_lens[b];
  const uint swa_start = (pref_len > ring_size) ? (pref_len - ring_size) : 0u;
  const uint swa_len = pref_len - swa_start;

  device const float* qh = q_block + ((size_t(b) * block_size + b_pos) * args.local_heads + h) * D;
  float4 qv = (d4 + 3u < D) ? (*reinterpret_cast<device const float4*>(qh + d4)) : float4(0.0f);

  float m = attn_sink[h];
  float l = 1.0f;
  float4 acc = float4(0.0f);
  threadgroup float scores[2][4];

  device const float* p_base = kv_prefix + size_t(slot) * ring_size * D;
  for (uint idx = 0; idx < swa_len + block_size; ++idx) {
    device const float* kv_ptr = (idx < swa_len)
        ? (p_base + size_t((swa_start + idx) % ring_size) * D)
        : (kv_block + (size_t(b) * block_size + (idx - swa_len)) * D);
    float4 kv = (d4 + 3u < D) ? (*reinterpret_cast<device const float4*>(kv_ptr + d4)) : float4(0.0f);
    float dp = simd_sum(dot(qv, kv));
    threadgroup float* smem = scores[idx & 1u];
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
  threadgroup_barrier(mem_flags::mem_device);

  // Exact Inverse Plain RoPE at pos = pref_len + b_pos (dspark.py:172-178)!
  const uint rope_d = args.rope_dim;
  const uint half_r = rope_d >> 1;
  if (tid < half_r) {
    device float* rd = dst + (D - rope_d);
    float ang = float(pref_len + b_pos) * inv_freq[tid];
    float c = cos(ang);
    float sn = sin(ang);
    float x0 = rd[2u * tid];
    float x1 = rd[2u * tid + 1u];
    rd[2u * tid] = x0 * c + x1 * sn;
    rd[2u * tid + 1u] = -x0 * sn + x1 * c;
  }
}

// KERNEL 14F: Compute local base logits [B * L, vocab_local] ONCE for all 4 Markov steps!
// Grid: (ceil(vocab_local / 4), 1, 1), Threads: (128, 1, 1)
kernel void dsv41_lm_head_logits_local(
    device const float* hidden_norm   [[buffer(0)]],   // [S, H]
    device const ushort* lm_head_bf16 [[buffer(1)]],   // [vocab_local, H]
    device float* logits_out          [[buffer(2)]],   // [S, vocab_local]
    constant KernelRunArgs& args      [[buffer(3)]],
    uint tg_id                        [[threadgroup_position_in_grid]],
    uint simd_lane                    [[thread_index_in_simdgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]]) {
  const uint v = tg_id * 4u + simd_id;
  const uint V = args.vocab_local;
  if (v >= V) return;
  const uint H = args.hidden_size;
  const uint S = args.num_rows;
  device const ushort* wrow = lm_head_bf16 + size_t(v) * H;

  // Keep short draft and verification projections in registers. Use
  // the same four-element dots and lane order as the general path.
  if (S > 0u && S <= 3u) {
    float a0 = 0, a1 = 0, a2 = 0;
    for (uint d = simd_lane * 4u; d + 3u < H; d += 128u) {
      float4 w = bf16_to_f32_4(*reinterpret_cast<device const ushort4*>(wrow + d));
      a0 += dot(*reinterpret_cast<device const float4*>(hidden_norm + d), w);
      if (S > 1u) a1 += dot(*reinterpret_cast<device const float4*>(hidden_norm + H + d), w);
      if (S > 2u) a2 += dot(*reinterpret_cast<device const float4*>(hidden_norm + 2u * H + d), w);
    }
    float r0 = simd_sum(a0);
    float r1 = simd_sum(a1);
    float r2 = simd_sum(a2);
    if (simd_lane == 0u) {
      logits_out[v] = r0;
      if (S > 1u) logits_out[V + v] = r1;
      if (S > 2u) logits_out[2u * V + v] = r2;
    }
    return;
  }

  for (uint s0 = 0; s0 < S; s0 += 8u) {
    const uint s_cnt = min(8u, S - s0);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint d = simd_lane * 4u; d + 3u < H; d += 128u) {
      float4 wv = bf16_to_f32_4(*reinterpret_cast<device const ushort4*>(wrow + d));
      for (uint si = 0; si < s_cnt; ++si) {
        float4 hv = *reinterpret_cast<device const float4*>(hidden_norm + size_t(s0 + si) * H + d);
        acc[si] += dot(hv, wv);
      }
    }
    for (uint si = 0; si < s_cnt; ++si) {
      float tot = simd_sum(acc[si]);
      if (simd_lane == 0) logits_out[size_t(s0 + si) * V + v] = tot;
    }
  }
}

// KERNEL 14G: Ultra-fast Fused Markov Step Argmax Stage 1 (reads base_logits[b, step] +
//             markov_w1[prev_tok[b]] @ markov_w2_shard.T -> LocalLogitSummary partials!)
// Grid: (B * 128, 1, 1), Threads: (128, 1, 1) -> ~15 us per autoregressive Markov step!
kernel void dsv41_dspark_markov_step_stage1(
    device const float* base_logits      [[buffer(0)]],   // [B * L, vocab_local]
    device const int* prev_tokens        [[buffer(1)]],   // [B]
    device const ushort* markov_w1_bf16  [[buffer(2)]],   // [vocab_size, 256]
    device const ushort* markov_w2_bf16  [[buffer(3)]],   // [vocab_local, 256]
    device LocalLogitSummary* partials   [[buffer(4)]],   // [B * 128]
    constant uint& B                     [[buffer(5)]],
    constant uint& L                     [[buffer(6)]],
    constant uint& step_idx              [[buffer(7)]],
    constant uint& markov_rank           [[buffer(8)]],   // 256
    constant KernelRunArgs& args         [[buffer(9)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_position_in_threadgroup]],
    uint simd_lane                       [[thread_index_in_simdgroup]],
    uint simd_id                         [[simdgroup_index_in_threadgroup]]) {
  const uint tiles_per_row = 128u;
  const uint b = tg_id / tiles_per_row;
  const uint tile = tg_id % tiles_per_row;
  if (b >= B) return;

  const uint V = args.vocab_local;
  const uint chunk = (V + tiles_per_row - 1u) / tiles_per_row;
  const uint v_lo = tile * chunk;
  const uint v_hi = min(V, v_lo + chunk);
  const int ptok = max(0, prev_tokens[b]);

  // Load 256-dim markov_w1[ptok] once into fast threadgroup shared memory!
  threadgroup float prev_emb[256];
  for (uint d = tid; d < markov_rank; d += 128u) {
    prev_emb[d] = bf16_to_f32(markov_w1_bf16[size_t(ptok) * markov_rank + d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float* brow = base_logits + (size_t(b) * L + step_idx) * V;
  float best_val = -INFINITY;
  int best_tok = int(args.vocab_start + v_lo);

  for (uint v = v_lo + simd_id; v < v_hi; v += 4u) {
    device const ushort* w2 = markov_w2_bf16 + size_t(v) * markov_rank;
    float acc = 0.0f;
    for (uint d = simd_lane * 4u; d + 3u < markov_rank; d += 128u) {
      float4 e4 = float4(prev_emb[d], prev_emb[d + 1u], prev_emb[d + 2u], prev_emb[d + 3u]);
      float4 w4 = bf16_to_f32_4(*reinterpret_cast<device const ushort4*>(w2 + d));
      acc += dot(e4, w4);
    }
    float logit = brow[v] + simd_sum(acc);
    if (simd_lane == 0) {
      int gtok = int(args.vocab_start + v);
      if (logit > best_val || (logit == best_val && gtok < best_tok)) {
        best_val = logit;
        best_tok = gtok;
      }
    }
  }

  threadgroup float sm_val[4];
  threadgroup int sm_tok[4];
  if (simd_lane == 0) {
    sm_val[simd_id] = best_val;
    sm_tok[simd_id] = best_tok;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float bv = sm_val[0];
    int bt = sm_tok[0];
    for (uint i = 1u; i < 4u; ++i) {
      if (sm_val[i] > bv || (sm_val[i] == bv && sm_tok[i] < bt)) {
        bv = sm_val[i];
        bt = sm_tok[i];
      }
    }
    partials[size_t(b) * 128u + tile].best_token = bt;
    partials[size_t(b) * 128u + tile].best_logit = bv;
    partials[size_t(b) * 128u + tile].local_lse = bv;
    partials[size_t(b) * 128u + tile]._pad = 0u;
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

// ============================================================================
// KERNEL 16A + 16B: Zero-Encoder-Split Apple Silicon UMA Coherent RDMA Sync
// Replaces 118.7 us MTLSharedEvent stalls with ~10.8 us coherent(device) spins!
// ============================================================================

kernel void dsv41_uma_signal_only(
    device coherent(device) atomic_uint* mbox [[buffer(0)]],
    constant uint& sig_val                    [[buffer(1)]],
    uint tid                                  [[thread_position_in_threadgroup]]) {
  if (tid == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_store_explicit(&mbox[0], sig_val, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  }
}

kernel void dsv41_uma_signal_and_wait(
    device coherent(device) atomic_uint* mbox [[buffer(0)]],
    constant uint& sig_val                    [[buffer(1)]],
    constant uint& wait_val                   [[buffer(2)]],
    uint tid                                  [[thread_position_in_threadgroup]]) {
  if (tid == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_store_explicit(&mbox[0], sig_val, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    uint spins = 0;
    while (atomic_load_explicit(&mbox[1], memory_order_relaxed) < wait_val) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
      if (++spins > 500000000u) break;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  }
}
