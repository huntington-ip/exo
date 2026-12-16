#pragma once

#if defined(__APPLE__) && defined(__OBJC__)
#import <Metal/Metal.h>
#endif

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "dsv41_config.hpp"
#include "dsv41_safetensors.hpp"

namespace dsv41 {

struct OaGroupDescHost {
  uint32_t group_id = 0;
  uint32_t local_head_start = 0;
  uint32_t local_head_count = 0;
  uint32_t weight_row_offset = 0;
  uint32_t weight_col_stride = 0;
  uint32_t _pad[3]{};
};

#if defined(__APPLE__) && defined(__OBJC__)

struct MetalLayerWeights {
  // mHC Attention & FFN (FP32)
  id<MTLBuffer> hc_attn_fn = nil;
  id<MTLBuffer> hc_attn_base = nil;
  id<MTLBuffer> hc_attn_scale = nil;
  id<MTLBuffer> hc_ffn_fn = nil;
  id<MTLBuffer> hc_ffn_base = nil;
  id<MTLBuffer> hc_ffn_scale = nil;
  id<MTLBuffer> attn_norm = nil;
  id<MTLBuffer> ffn_norm = nil;

  // Attention MXFP8 weights (32x32 UE8M0) + norms + sinks
  id<MTLBuffer> wq_a_q = nil, wq_a_s = nil;
  id<MTLBuffer> q_norm = nil;
  id<MTLBuffer> wq_b_q = nil, wq_b_s = nil;   // [local_heads * D, q_lora_rank]
  id<MTLBuffer> wkv_q = nil, wkv_s = nil;     // [D, H]
  id<MTLBuffer> kv_norm = nil;
  id<MTLBuffer> attn_sink = nil;              // [local_heads] FP32
  id<MTLBuffer> woa_q = nil, woa_s = nil;     // packed per-group active head slices
  id<MTLBuffer> oa_gdesc = nil;               // [num_local_groups] OaGroupDescHost
  id<MTLBuffer> wob_q = nil, wob_s = nil;     // [H, local_o_rank]

  // Router (exact FP32 matching model.py::MoEGate) + bias (FP32)
  id<MTLBuffer> router_f32 = nil;             // [E, H] FP32
  id<MTLBuffer> router_bf16 = nil;            // [E, H] BF16 (kept for compat)
  id<MTLBuffer> router_bias = nil;            // [E] FP32

  // Routed Experts MXFP4 (1x32 UE8M0), contiguous across all E experts
  id<MTLBuffer> exp_w1_q = nil, exp_w1_s = nil;  // [E, I_loc, H/2] & [E, I_loc, H/32]
  id<MTLBuffer> exp_w3_q = nil, exp_w3_s = nil;  // [E, I_loc, H/2] & [E, I_loc, H/32]
  id<MTLBuffer> exp_w2_q = nil, exp_w2_s = nil;  // [E, H, I_loc/2] & [E, H, I_loc/32]

  // Shared Expert MXFP8 (32x32 UE8M0), sharded along I_loc
  id<MTLBuffer> sh_w1_q = nil, sh_w1_s = nil;
  id<MTLBuffer> sh_w3_q = nil, sh_w3_s = nil;
  id<MTLBuffer> sh_w2_q = nil, sh_w2_s = nil;

  // KV Compressor (only on layers 2, 8, 14, 20)
  bool has_compressor = false;
  uint32_t compress_ratio = 0;
  id<MTLBuffer> comp_wkv_f32 = nil;           // [D=512, H=5120] FP32
  id<MTLBuffer> comp_wgate_f32 = nil;         // [D=512, H=5120] FP32 (ratio == 2 only)
  id<MTLBuffer> comp_norm = nil;              // [D=512] FP32

  // Lightning Indexer (only on layers 2, 8, 14, 20, 24, 28, 32, 36)
  bool has_indexer = false;
  id<MTLBuffer> idx_wqb_q = nil, idx_wqb_s = nil;  // [32*128=4096, 1280] MXFP8
  id<MTLBuffer> idx_weights_f32 = nil;             // [32, H=5120] FP32
  id<MTLBuffer> idx_wk_f32 = nil;                  // [128, D=512] FP32 (KV source layers only)
  id<MTLBuffer> idx_k_norm = nil;                  // [128] FP32 (KV source layers only)
};

// Engram layer weights (layers 1 and 14)
struct MetalEngramChunk {
  uint64_t global_row_start = 0;
  uint64_t row_count = 0;
  id<MTLBuffer> w_q = nil;   // [row_count, 256] E4M3 (<2.15 GB!)
  id<MTLBuffer> w_s = nil;   // [row_count, 8] UE8M0
};

struct MetalEngramWeights {
  bool present = false;
  bool gpu_sharded = false;  // true only if DSV41_ENGRAM_GPU=1
  bool cpu_sharded = false;  // default on world_size >= 2: plain CPU RAM shard (0 GPU wired bytes!)
  uint32_t layer_idx = 0;
  uint64_t total_rows = 0;
  uint64_t local_row_start = 0;
  uint64_t local_row_count = 0;
  std::vector<MetalEngramChunk> chunks;
  std::vector<uint8_t> cpu_w_q;  // [local_row_count * 256] E4M3 in plain CPU RAM
  std::vector<uint8_t> cpu_w_s;  // [local_row_count * 8] UE8M0 in plain CPU RAM

  // Host pread fallback (used on world_size == 1 or DSV41_ENGRAM_HOST=1)
  int host_w_fd = -1;
  uint64_t host_w_off = 0;
  int host_s_fd = -1;
  uint64_t host_s_off = 0;
  weights::TensorDType host_s_dtype = weights::TensorDType::U8;

  // Always resident in GPU memory (~157 MB per Engram layer)
  id<MTLBuffer> wkv_q = nil, wkv_s = nil;  // [5*H=25600, 6144] MXFP8
  id<MTLBuffer> q_weight = nil;            // [4, H] FP32
  id<MTLBuffer> k_weight = nil;            // [4, H] FP32
};

// 3-Stage DSpark Neural Drafter weights (mtp.0..2 + markov_head)
struct MetalDsparkWeights {
  bool present = false;
  uint32_t num_stages = 0;
  uint32_t n_experts = 128;
  uint32_t top_k = 3;
  uint32_t markov_rank = 256;

  id<MTLBuffer> main_proj_q = nil, main_proj_s = nil;  // [H=5120, 3*H=15360] MXFP8
  id<MTLBuffer> main_norm = nil;                        // [H] FP32
  id<MTLBuffer> final_norm = nil;                       // [H] FP32 (mtp.2.norm)
  id<MTLBuffer> markov_w1_bf16 = nil;                   // [vocab_size, 256] BF16
  id<MTLBuffer> markov_w2_shard_bf16 = nil;             // [vocab_local, 256] BF16
  std::vector<MetalLayerWeights> stages;                // 3 stages (E=128)
};

struct MetalModelWeights {
  bool loaded = false;
  std::vector<id<MTLBuffer>> all_buffers;
  uint64_t total_gpu_bytes = 0;
  double load_seconds = 0.0;
  std::string detected_version;

  id<MTLBuffer> embed_bf16 = nil;       // [vocab_size, H] BF16
  id<MTLBuffer> final_norm = nil;       // [H] FP32
  id<MTLBuffer> lm_head_bf16 = nil;     // [vocab_local, H] BF16
  id<MTLBuffer> inv_freq_plain = nil;   // [32] FP32 (layers 0-1 + DSpark, theta=10000)
  id<MTLBuffer> inv_freq_yarn = nil;    // [32] FP32 (layers 2-39, theta=160000 YaRN)

  std::vector<MetalLayerWeights> layers;
  MetalEngramWeights engrams[2];        // [0]=layer 1, [1]=layer 14
  MetalDsparkWeights dspark;
  weights::CheckpointManifest manifest;
};

// Parallel multi-threaded loader: streams exact TP-sharded weights directly from
// mmap'd .safetensors files into MTLStorageModeShared unified-memory GPU buffers!
bool load_sharded_metal_weights(
    id<MTLDevice> device,
    const std::string& model_dir,
    const ModelConfig& cfg,
    const TpPlan& plan,
    MetalModelWeights& out_weights,
    std::string& err_out);

#endif

}  // namespace dsv41
