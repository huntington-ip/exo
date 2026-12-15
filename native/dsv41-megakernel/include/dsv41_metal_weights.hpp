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

  // Router (BF16) + bias (FP32)
  id<MTLBuffer> router_bf16 = nil;            // [384, H]
  id<MTLBuffer> router_bias = nil;            // [384]

  // Routed Experts MXFP4 (1x32 UE8M0), contiguous across all E=384 experts
  id<MTLBuffer> exp_w1_q = nil, exp_w1_s = nil;  // [E, I_loc, H/2] & [E, I_loc, H/32]
  id<MTLBuffer> exp_w3_q = nil, exp_w3_s = nil;  // [E, I_loc, H/2] & [E, I_loc, H/32]
  id<MTLBuffer> exp_w2_q = nil, exp_w2_s = nil;  // [E, H, I_loc/2] & [E, H, I_loc/32]

  // Shared Expert MXFP8 (32x32 UE8M0), sharded along I_loc
  id<MTLBuffer> sh_w1_q = nil, sh_w1_s = nil;
  id<MTLBuffer> sh_w3_q = nil, sh_w3_s = nil;
  id<MTLBuffer> sh_w2_q = nil, sh_w2_s = nil;
};

struct MetalModelWeights {
  bool loaded = false;
  uint64_t total_gpu_bytes = 0;
  double load_seconds = 0.0;
  std::string detected_version;

  id<MTLBuffer> embed_bf16 = nil;       // [vocab_size, H] BF16
  id<MTLBuffer> final_norm = nil;       // [H] FP32
  id<MTLBuffer> lm_head_bf16 = nil;     // [vocab_local, H] BF16
  id<MTLBuffer> inv_freq_plain = nil;   // [32] FP32 (layers 0-1, theta=10000)
  id<MTLBuffer> inv_freq_yarn = nil;    // [32] FP32 (layers 2-39, theta=160000 YaRN)

  std::vector<MetalLayerWeights> layers;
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
