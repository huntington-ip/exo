#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "dsv41_metal_weights.hpp"
#include "dsv41_quant.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace dsv41 {

namespace {

using weights::CheckpointManifest;
using weights::TensorDType;
using weights::TensorEntry;

struct MmapFile {
  int fd = -1;
  void* addr = nullptr;
  size_t len = 0;

  MmapFile() = default;
  ~MmapFile() {
    if (addr && addr != MAP_FAILED) munmap(addr, len);
    if (fd >= 0) close(fd);
  }
  MmapFile(const MmapFile&) = delete;
  MmapFile& operator=(const MmapFile&) = delete;
  MmapFile(MmapFile&& o) noexcept : fd(o.fd), addr(o.addr), len(o.len) {
    o.fd = -1;
    o.addr = nullptr;
    o.len = 0;
  }
};

struct MappedShards {
  std::unordered_map<std::string, MmapFile> files;

  bool open_all(const std::vector<std::string>& paths, std::string& err) {
    for (const auto& p : paths) {
      if (files.count(p)) continue;
      MmapFile mf;
      mf.fd = open(p.c_str(), O_RDONLY);
      if (mf.fd < 0) {
        err = "Failed to open shard: " + p;
        return false;
      }
      struct stat st{};
      if (fstat(mf.fd, &st) != 0 || st.st_size <= 0) {
        err = "Failed to fstat shard: " + p;
        return false;
      }
      mf.len = static_cast<size_t>(st.st_size);
      mf.addr = mmap(nullptr, mf.len, PROT_READ, MAP_PRIVATE, mf.fd, 0);
      if (mf.addr == MAP_FAILED) {
        mf.addr = nullptr;
        err = "Failed to mmap shard: " + p;
        return false;
      }
      madvise(mf.addr, mf.len, MADV_SEQUENTIAL);
      files.emplace(p, std::move(mf));
    }
    return true;
  }

  const uint8_t* ptr_for(const TensorEntry& te) const noexcept {
    auto it = files.find(te.shard_file);
    if (it == files.end() || !it->second.addr) return nullptr;
    const uint64_t off = te.abs_file_offset();
    if (off + te.num_bytes() > it->second.len) return nullptr;
    return static_cast<const uint8_t*>(it->second.addr) + off;
  }
};

inline id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes, uint64_t& counter) {
  const size_t sz = std::max<size_t>(bytes, 64u);
  id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
  if (b) {
    std::memset([b contents], 0, sz);
    counter += sz;
  }
  return b;
}

inline size_t elem_count_of(const TensorEntry& te) noexcept {
  size_t n = 1;
  for (uint64_t d : te.shape) n *= static_cast<size_t>(d);
  return te.shape.empty() ? 0 : n;
}

inline void copy_to_f32(const uint8_t* data, TensorDType dt, size_t elem_offset, size_t elem_count, float* dst) {
  if (!data || elem_count == 0) return;
  if (dt == TensorDType::F32) {
    std::memcpy(dst, reinterpret_cast<const float*>(data) + elem_offset, elem_count * sizeof(float));
  } else if (dt == TensorDType::BF16) {
    const auto* src = reinterpret_cast<const uint16_t*>(data) + elem_offset;
    for (size_t i = 0; i < elem_count; ++i) dst[i] = quant::bf16_to_f32(src[i]);
  } else if (dt == TensorDType::F16) {
    const auto* src = reinterpret_cast<const __fp16*>(data) + elem_offset;
    for (size_t i = 0; i < elem_count; ++i) dst[i] = static_cast<float>(src[i]);
  }
}

inline void copy_to_bf16(const uint8_t* data, TensorDType dt, size_t elem_offset, size_t elem_count, uint16_t* dst) {
  if (!data || elem_count == 0) return;
  if (dt == TensorDType::BF16) {
    std::memcpy(dst, reinterpret_cast<const uint16_t*>(data) + elem_offset, elem_count * sizeof(uint16_t));
  } else if (dt == TensorDType::F32) {
    const auto* src = reinterpret_cast<const float*>(data) + elem_offset;
    for (size_t i = 0; i < elem_count; ++i) dst[i] = quant::f32_to_bf16(src[i]);
  } else if (dt == TensorDType::F16) {
    const auto* src = reinterpret_cast<const __fp16*>(data) + elem_offset;
    for (size_t i = 0; i < elem_count; ++i) dst[i] = quant::f32_to_bf16(static_cast<float>(src[i]));
  }
}

inline uint8_t scale_elem_to_ue8m0(const uint8_t* data, TensorDType dt, size_t idx) {
  if (dt == TensorDType::U8 || dt == TensorDType::I8 || dt == TensorDType::F8_E4M3) return data[idx];
  float f = 1.0f;
  if (dt == TensorDType::F32) f = reinterpret_cast<const float*>(data)[idx];
  else if (dt == TensorDType::BF16) f = quant::bf16_to_f32(reinterpret_cast<const uint16_t*>(data)[idx]);
  else if (dt == TensorDType::F16) f = static_cast<float>(reinterpret_cast<const __fp16*>(data)[idx]);
  if (f <= 0.0f || !std::isfinite(f)) return 127u;
  int e = static_cast<int>(std::lround(std::log2(f))) + 127;
  if (e < 1) e = 1;
  if (e > 254) e = 254;
  return static_cast<uint8_t>(e);
}

inline const TensorEntry* find_any(
    const CheckpointManifest& m,
    const std::string& raw_key,
    const std::string& alt_key = "") {
  auto it = m.tensors.find(raw_key);
  if (it != m.tensors.end()) return &it->second;
  if (!alt_key.empty()) {
    auto it2 = m.tensors.find(alt_key);
    if (it2 != m.tensors.end()) return &it2->second;
  }
  return nullptr;
}

bool load_mxfp8_sliced(
    id<MTLDevice> dev,
    const CheckpointManifest& m,
    const MappedShards& shards,
    const std::string& raw_prefix,
    const std::string& alt_prefix,
    uint32_t M_full,
    uint32_t K_full,
    uint32_t r0,
    uint32_t r_cnt,
    uint32_t c0,
    uint32_t c_cnt,
    id<MTLBuffer> __strong& out_q,
    id<MTLBuffer> __strong& out_s,
    uint64_t& gpu_bytes) {
  const TensorEntry* w = find_any(m, raw_prefix + ".weight", alt_prefix + ".weight");
  const TensorEntry* s = find_any(m, raw_prefix + ".scale", alt_prefix + ".scales");
  if (!s) s = find_any(m, alt_prefix + ".scale");
  if (!w) return false;
  const uint8_t* w_data = shards.ptr_for(*w);
  if (!w_data) return false;

  const uint32_t rb_cnt = (r_cnt + 31u) / 32u;
  const uint32_t cb_cnt = (c_cnt + 31u) / 32u;
  const uint32_t kb_full = (K_full + 31u) / 32u;
  out_q = alloc_shared(dev, size_t(r_cnt) * c_cnt, gpu_bytes);
  // Store exact per-row UE8M0 scales [r_cnt, cb_cnt] (matches MLX _repack for both 1x32 and 32x32!)
  out_s = alloc_shared(dev, size_t(r_cnt) * cb_cnt, gpu_bytes);
  auto* dst_q = static_cast<uint8_t*>([out_q contents]);
  auto* dst_s = static_cast<uint8_t*>([out_s contents]);

  if (w->dtype == TensorDType::U8 || w->dtype == TensorDType::I8 || w->dtype == TensorDType::F8_E4M3) {
    for (uint32_t r = 0; r < r_cnt; ++r) {
      std::memcpy(dst_q + size_t(r) * c_cnt, w_data + size_t(r0 + r) * K_full + c0, c_cnt);
    }
    const uint8_t* s_data = s ? shards.ptr_for(*s) : nullptr;
    if (s && s_data) {
      const bool per_row_scale = (!s->shape.empty() && s->shape[0] == M_full);
      const uint32_t cb0 = c0 / 32u;
      for (uint32_t r = 0; r < r_cnt; ++r) {
        const size_t src_row = per_row_scale ? size_t(r0 + r) : size_t((r0 + r) / 32u);
        for (uint32_t cb = 0; cb < cb_cnt; ++cb) {
          dst_s[size_t(r) * cb_cnt + cb] =
              scale_elem_to_ue8m0(s_data, s->dtype, src_row * kb_full + cb0 + cb);
        }
      }
    } else {
      std::memset(dst_s, 127, size_t(r_cnt) * cb_cnt);
    }
    return true;
  }

  std::vector<float> slice_f32(size_t(r_cnt) * c_cnt);
  for (uint32_t r = 0; r < r_cnt; ++r) {
    copy_to_f32(w_data, w->dtype, size_t(r0 + r) * K_full + c0, c_cnt, slice_f32.data() + size_t(r) * c_cnt);
  }
  std::vector<uint8_t> tile_s(size_t(rb_cnt) * cb_cnt);
  quant::quantize_mxfp8_32x32(slice_f32.data(), r_cnt, c_cnt, dst_q, tile_s.data());
  for (uint32_t r = 0; r < r_cnt; ++r) {
    std::memcpy(dst_s + size_t(r) * cb_cnt, tile_s.data() + size_t(r / 32u) * cb_cnt, cb_cnt);
  }
  return true;
}

// Loads a small matrix [M, K] into exact FP32 MTLBuffer whether checkpoint stores it as
// F32, BF16, F16, or FP8 E4M3 + UE8M0 scale!
bool load_f32_matrix_any(
    id<MTLDevice> dev,
    const CheckpointManifest& m,
    const MappedShards& shards,
    const std::string& raw_prefix,
    const std::string& alt_prefix,
    uint32_t M,
    uint32_t K,
    id<MTLBuffer> __strong& out_buf,
    uint64_t& gpu_bytes) {
  const TensorEntry* w = find_any(m, raw_prefix + ".weight", alt_prefix + ".weight");
  if (!w) return false;
  const uint8_t* w_data = shards.ptr_for(*w);
  if (!w_data) return false;

  out_buf = alloc_shared(dev, size_t(M) * K * sizeof(float), gpu_bytes);
  auto* dst = static_cast<float*>([out_buf contents]);

  if (w->dtype == TensorDType::U8 || w->dtype == TensorDType::I8 || w->dtype == TensorDType::F8_E4M3) {
    const TensorEntry* s = find_any(m, raw_prefix + ".scale", alt_prefix + ".scales");
    if (!s) s = find_any(m, alt_prefix + ".scale");
    const uint8_t* s_data = s ? shards.ptr_for(*s) : nullptr;
    const uint32_t kb = (K + 31u) / 32u;
    const bool per_row = (s && !s->shape.empty() && s->shape[0] == M);
    for (uint32_t r = 0; r < M; ++r) {
      const size_t s_row = per_row ? size_t(r) : size_t(r / 32u);
      for (uint32_t c = 0; c < K; ++c) {
        const float qv = quant::fp8_e4m3_to_f32(w_data[size_t(r) * K + c]);
        float sc = 1.0f;
        if (s && s_data) {
          sc = quant::ue8m0_to_f32(scale_elem_to_ue8m0(s_data, s->dtype, s_row * kb + (c / 32u)));
        }
        dst[size_t(r) * K + c] = qv * sc;
      }
    }
    return true;
  }

  copy_to_f32(w_data, w->dtype, 0, std::min(size_t(M) * K, elem_count_of(*w)), dst);
  return true;
}

// Shared helper that loads one transformer layer (target layer 0..39 OR DSpark stage 0..2!)
bool load_one_transformer_layer(
    id<MTLDevice> device,
    const CheckpointManifest& m,
    const MappedShards& shards,
    const ModelConfig& cfg,
    const TpPlan& plan,
    const std::string& rp,
    const std::string& ap,
    uint32_t num_experts,
    int32_t target_layer_idx,
    MetalLayerWeights& lw,
    uint64_t& local_bytes,
    std::string& err_out) {
  const uint32_t H = cfg.hidden_size;
  const uint32_t D = cfg.head_dim;
  const uint32_t I_full = cfg.moe_intermediate_size;
  const uint32_t I_loc = plan.moe_inter_count;
  const uint32_t I_off = plan.moe_inter_start;
  const uint32_t heads_per_group = cfg.num_attention_heads / cfg.o_groups;

  auto load_f32_buf = [&](const std::string& rk, const std::string& ak, size_t elems, id<MTLBuffer> __strong& dst) {
    dst = alloc_shared(device, elems * sizeof(float), local_bytes);
    if (const auto* tv = find_any(m, rk, ak)) {
      copy_to_f32(shards.ptr_for(*tv), tv->dtype, 0, std::min(elems, elem_count_of(*tv)),
                  static_cast<float*>([dst contents]));
    }
  };

  const size_t hc_out = 2u * cfg.hc_mult + cfg.hc_mult * cfg.hc_mult;
  load_f32_buf(rp + ".hc_attn_fn", ap + ".attn_hc.fn", hc_out * cfg.hc_mult * H, lw.hc_attn_fn);
  load_f32_buf(rp + ".hc_attn_base", ap + ".attn_hc.base", hc_out, lw.hc_attn_base);
  load_f32_buf(rp + ".hc_attn_scale", ap + ".attn_hc.scale", 3, lw.hc_attn_scale);
  load_f32_buf(rp + ".hc_ffn_fn", ap + ".ffn_hc.fn", hc_out * cfg.hc_mult * H, lw.hc_ffn_fn);
  load_f32_buf(rp + ".hc_ffn_base", ap + ".ffn_hc.base", hc_out, lw.hc_ffn_base);
  load_f32_buf(rp + ".hc_ffn_scale", ap + ".ffn_hc.scale", 3, lw.hc_ffn_scale);
  load_f32_buf(rp + ".attn_norm.weight", ap + ".input_layernorm.weight", H, lw.attn_norm);
  load_f32_buf(rp + ".ffn_norm.weight", ap + ".post_attention_layernorm.weight", H, lw.ffn_norm);
  load_f32_buf(rp + ".attn.q_norm.weight", ap + ".self_attn.q_a_norm.weight", cfg.q_lora_rank, lw.q_norm);
  load_f32_buf(rp + ".attn.kv_norm.weight", ap + ".self_attn.kv_norm.weight", D, lw.kv_norm);

  lw.attn_sink = alloc_shared(device, plan.head_count * sizeof(float), local_bytes);
  if (const auto* tv = find_any(m, rp + ".attn.attn_sink", ap + ".self_attn.sinks")) {
    copy_to_f32(shards.ptr_for(*tv), tv->dtype, plan.head_start, plan.head_count,
                static_cast<float*>([lw.attn_sink contents]));
  }

  if (!load_mxfp8_sliced(device, m, shards, rp + ".attn.wq_a", ap + ".self_attn.q_a_proj",
                         cfg.q_lora_rank, H, 0, cfg.q_lora_rank, 0, H, lw.wq_a_q, lw.wq_a_s, local_bytes) ||
      !load_mxfp8_sliced(device, m, shards, rp + ".attn.wq_b", ap + ".self_attn.q_b_proj",
                         cfg.num_attention_heads * D, cfg.q_lora_rank,
                         plan.head_start * D, plan.head_count * D, 0, cfg.q_lora_rank,
                         lw.wq_b_q, lw.wq_b_s, local_bytes) ||
      !load_mxfp8_sliced(device, m, shards, rp + ".attn.wkv", ap + ".self_attn.kv_proj",
                         D, H, 0, D, 0, H, lw.wkv_q, lw.wkv_s, local_bytes)) {
    err_out = "Missing attention MXFP8 weights in " + rp;
    return false;
  }

  // Group-sparse o_a_proj packed cleanly for active groups [g_lo..g_hi]
  std::vector<OaGroupDescHost> gdescs;
  size_t total_oa_q_bytes = 0;
  size_t total_oa_s_bytes = 0;
  for (uint32_t g = plan.g_lo; g <= plan.g_hi; ++g) {
    OaGroupDescHost gd{};
    gd.group_id = g;
    gd.local_head_start = plan.group_local_head_start[g];
    gd.local_head_count = plan.group_local_head_count[g];
    gd.weight_row_offset = static_cast<uint32_t>(total_oa_q_bytes);
    gd.weight_col_stride = static_cast<uint32_t>(total_oa_s_bytes);
    const uint32_t k_g = gd.local_head_count * D;
    total_oa_q_bytes += size_t(cfg.o_lora_rank) * k_g;
    total_oa_s_bytes += size_t(cfg.o_lora_rank) * ((k_g + 31u) / 32u);
    gdescs.push_back(gd);
  }
  lw.oa_gdesc = alloc_shared(device, gdescs.size() * sizeof(OaGroupDescHost), local_bytes);
  std::memcpy([lw.oa_gdesc contents], gdescs.data(), gdescs.size() * sizeof(OaGroupDescHost));
  lw.woa_q = alloc_shared(device, total_oa_q_bytes, local_bytes);
  lw.woa_s = alloc_shared(device, total_oa_s_bytes, local_bytes);
  if (const auto* tv_oa_w = find_any(m, rp + ".attn.wo_a.weight", ap + ".self_attn.o_a_proj.weight")) {
    const auto* tv_oa_s = find_any(m, rp + ".attn.wo_a.scale", ap + ".self_attn.o_a_proj.scales");
    const uint8_t* w_ptr = shards.ptr_for(*tv_oa_w);
    const uint8_t* s_ptr = tv_oa_s ? shards.ptr_for(*tv_oa_s) : nullptr;
    const uint32_t full_k_g = heads_per_group * D;
    const uint32_t full_kb_g = full_k_g / 32u;
    const uint32_t rb_o = (cfg.o_lora_rank + 31u) / 32u;
    auto* dst_q = static_cast<uint8_t*>([lw.woa_q contents]);
    auto* dst_s = static_cast<uint8_t*>([lw.woa_s contents]);
    for (const auto& gd : gdescs) {
      const uint32_t g = gd.group_id;
      const uint32_t slot_start = plan.group_global_head_start[g] - g * heads_per_group;
      const uint32_t c0_g = slot_start * D;
      const uint32_t k_g = gd.local_head_count * D;
      const uint32_t kb_g = k_g / 32u;
      if (w_ptr) {
        if (tv_oa_w->dtype == TensorDType::U8 || tv_oa_w->dtype == TensorDType::I8 || tv_oa_w->dtype == TensorDType::F8_E4M3) {
          for (uint32_t r = 0; r < cfg.o_lora_rank; ++r) {
            const size_t src_row = size_t(g) * cfg.o_lora_rank + r;
            std::memcpy(dst_q + gd.weight_row_offset + size_t(r) * k_g,
                        w_ptr + src_row * full_k_g + c0_g, k_g);
          }
          if (tv_oa_s && s_ptr) {
            const bool per_row = (tv_oa_s->shape.size() == 3)
                ? (tv_oa_s->shape[1] == cfg.o_lora_rank)
                : (!tv_oa_s->shape.empty() && tv_oa_s->shape[0] == cfg.o_groups * cfg.o_lora_rank);
            for (uint32_t r = 0; r < cfg.o_lora_rank; ++r) {
              const size_t src_r = per_row
                  ? (size_t(g) * cfg.o_lora_rank + r)
                  : (size_t(g) * rb_o + (r / 32u));
              for (uint32_t cb = 0; cb < kb_g; ++cb) {
                dst_s[gd.weight_col_stride + size_t(r) * kb_g + cb] =
                    scale_elem_to_ue8m0(s_ptr, tv_oa_s->dtype, src_r * full_kb_g + (c0_g / 32u) + cb);
              }
            }
          } else {
            std::memset(dst_s + gd.weight_col_stride, 127, size_t(cfg.o_lora_rank) * kb_g);
          }
        } else {
          std::vector<float> tmp(size_t(cfg.o_lora_rank) * k_g);
          for (uint32_t r = 0; r < cfg.o_lora_rank; ++r) {
            const size_t src_row = size_t(g) * cfg.o_lora_rank + r;
            copy_to_f32(w_ptr, tv_oa_w->dtype, src_row * full_k_g + c0_g, k_g, tmp.data() + size_t(r) * k_g);
          }
          std::vector<uint8_t> tile_s(size_t(rb_o) * kb_g);
          quant::quantize_mxfp8_32x32(tmp.data(), cfg.o_lora_rank, k_g,
                                      dst_q + gd.weight_row_offset, tile_s.data());
          for (uint32_t r = 0; r < cfg.o_lora_rank; ++r) {
            std::memcpy(dst_s + gd.weight_col_stride + size_t(r) * kb_g,
                        tile_s.data() + size_t(r / 32u) * kb_g, kb_g);
          }
        }
      }
    }
  }

  // o_b_proj col-sliced to active groups [g_lo*1024 .. (g_hi+1)*1024)
  load_mxfp8_sliced(device, m, shards, rp + ".attn.wo_b", ap + ".self_attn.o_b_proj",
                    H, cfg.o_groups * cfg.o_lora_rank,
                    0, H, plan.g_lo * cfg.o_lora_rank, plan.local_o_rank,
                    lw.wob_q, lw.wob_s, local_bytes);

  // Router: exact FP32 (matching model.py::MoEGate) + BF16 + bias
  lw.router_f32 = alloc_shared(device, size_t(num_experts) * H * sizeof(float), local_bytes);
  lw.router_bf16 = alloc_shared(device, size_t(num_experts) * H * sizeof(uint16_t), local_bytes);
  if (const auto* tv_r = find_any(m, rp + ".ffn.gate.weight", ap + ".mlp.gate.weight")) {
    copy_to_f32(shards.ptr_for(*tv_r), tv_r->dtype, 0, size_t(num_experts) * H,
                static_cast<float*>([lw.router_f32 contents]));
    copy_to_bf16(shards.ptr_for(*tv_r), tv_r->dtype, 0, size_t(num_experts) * H,
                 static_cast<uint16_t*>([lw.router_bf16 contents]));
  }
  load_f32_buf(rp + ".ffn.gate.bias", ap + ".mlp.gate.e_score_correction_bias", num_experts, lw.router_bias);

  // Shared expert MXFP8 (sharded along I_loc)
  load_mxfp8_sliced(device, m, shards, rp + ".ffn.shared_experts.w1", ap + ".mlp.shared_experts.gate_proj",
                    I_full, H, I_off, I_loc, 0, H, lw.sh_w1_q, lw.sh_w1_s, local_bytes);
  load_mxfp8_sliced(device, m, shards, rp + ".ffn.shared_experts.w3", ap + ".mlp.shared_experts.up_proj",
                    I_full, H, I_off, I_loc, 0, H, lw.sh_w3_q, lw.sh_w3_s, local_bytes);
  load_mxfp8_sliced(device, m, shards, rp + ".ffn.shared_experts.w2", ap + ".mlp.shared_experts.down_proj",
                    H, I_full, 0, H, I_off, I_loc, lw.sh_w2_q, lw.sh_w2_s, local_bytes);

  // Routed Experts MXFP4 (num_experts -> contiguous GPU slabs)
  const size_t w1_q_row_b = H / 2u;
  const size_t w1_s_row_b = H / 32u;
  const size_t w2_q_row_b = I_loc / 2u;
  const size_t w2_s_row_b = I_loc / 32u;
  lw.exp_w1_q = alloc_shared(device, size_t(num_experts) * I_loc * w1_q_row_b, local_bytes);
  lw.exp_w1_s = alloc_shared(device, size_t(num_experts) * I_loc * w1_s_row_b, local_bytes);
  lw.exp_w3_q = alloc_shared(device, size_t(num_experts) * I_loc * w1_q_row_b, local_bytes);
  lw.exp_w3_s = alloc_shared(device, size_t(num_experts) * I_loc * w1_s_row_b, local_bytes);
  lw.exp_w2_q = alloc_shared(device, size_t(num_experts) * H * w2_q_row_b, local_bytes);
  lw.exp_w2_s = alloc_shared(device, size_t(num_experts) * H * w2_s_row_b, local_bytes);

  auto* e1q = static_cast<uint8_t*>([lw.exp_w1_q contents]);
  auto* e1s = static_cast<uint8_t*>([lw.exp_w1_s contents]);
  auto* e3q = static_cast<uint8_t*>([lw.exp_w3_q contents]);
  auto* e3s = static_cast<uint8_t*>([lw.exp_w3_s contents]);
  auto* e2q = static_cast<uint8_t*>([lw.exp_w2_q contents]);
  auto* e2s = static_cast<uint8_t*>([lw.exp_w2_s contents]);

  for (uint32_t e = 0; e < num_experts; ++e) {
    const std::string ep = rp + ".ffn.experts." + std::to_string(e);
    if (const auto* tv = find_any(m, ep + ".w1.weight")) {
      if (const uint8_t* p = shards.ptr_for(*tv)) {
        std::memcpy(e1q + size_t(e) * I_loc * w1_q_row_b,
                    p + size_t(I_off) * w1_q_row_b, size_t(I_loc) * w1_q_row_b);
      }
    }
    if (const auto* tv = find_any(m, ep + ".w1.scale")) {
      if (const uint8_t* p = shards.ptr_for(*tv)) {
        for (uint32_t i = 0; i < I_loc * w1_s_row_b; ++i) {
          e1s[size_t(e) * I_loc * w1_s_row_b + i] =
              scale_elem_to_ue8m0(p, tv->dtype, size_t(I_off) * w1_s_row_b + i);
        }
      }
    }
    if (const auto* tv = find_any(m, ep + ".w3.weight")) {
      if (const uint8_t* p = shards.ptr_for(*tv)) {
        std::memcpy(e3q + size_t(e) * I_loc * w1_q_row_b,
                    p + size_t(I_off) * w1_q_row_b, size_t(I_loc) * w1_q_row_b);
      }
    }
    if (const auto* tv = find_any(m, ep + ".w3.scale")) {
      if (const uint8_t* p = shards.ptr_for(*tv)) {
        for (uint32_t i = 0; i < I_loc * w1_s_row_b; ++i) {
          e3s[size_t(e) * I_loc * w1_s_row_b + i] =
              scale_elem_to_ue8m0(p, tv->dtype, size_t(I_off) * w1_s_row_b + i);
        }
      }
    }
    if (const auto* tv = find_any(m, ep + ".w2.weight")) {
      if (const uint8_t* p = shards.ptr_for(*tv)) {
        const size_t full_w2_row_b = I_full / 2u;
        for (uint32_t h = 0; h < H; ++h) {
          std::memcpy(e2q + (size_t(e) * H + h) * w2_q_row_b,
                      p + size_t(h) * full_w2_row_b + (I_off / 2u), w2_q_row_b);
        }
      }
    }
    if (const auto* tv = find_any(m, ep + ".w2.scale")) {
      if (const uint8_t* p = shards.ptr_for(*tv)) {
        const size_t full_w2_s_b = I_full / 32u;
        for (uint32_t h = 0; h < H; ++h) {
          for (uint32_t cb = 0; cb < w2_s_row_b; ++cb) {
            e2s[(size_t(e) * H + h) * w2_s_row_b + cb] =
                scale_elem_to_ue8m0(p, tv->dtype, size_t(h) * full_w2_s_b + (I_off / 32u) + cb);
          }
        }
      }
    }
  }

  // Target-layer-only: KV Compressor (layers 2, 8, 14, 20) & Lightning Indexer (layers 2,8,14,20,24,28,32,36)
  if (target_layer_idx >= 0) {
    const uint32_t l = static_cast<uint32_t>(target_layer_idx);
    lw.compress_ratio = compress_ratio_for_layer(l);
    if (is_kv_source_layer(l)) {
      lw.has_compressor = load_f32_matrix_any(
          device, m, shards, rp + ".attn.compressor.wkv", ap + ".self_attn.compressor.kv_proj",
          D, H, lw.comp_wkv_f32, local_bytes);
      if (lw.compress_ratio > 1u) {
        load_f32_matrix_any(
            device, m, shards, rp + ".attn.compressor.wgate", ap + ".self_attn.compressor.gate_proj",
            D, H, lw.comp_wgate_f32, local_bytes);
      }
      load_f32_buf(rp + ".attn.compressor.norm.weight", ap + ".self_attn.compressor.kv_norm.weight", D, lw.comp_norm);
    }
    if (is_index_source_layer(l)) {
      const uint32_t idx_dim = cfg.index_n_heads * cfg.index_head_dim;  // 32 * 128 = 4096
      bool ok_q = load_mxfp8_sliced(
          device, m, shards, rp + ".attn.indexer.wq_b", ap + ".self_attn.indexer.q_b_proj",
          idx_dim, cfg.q_lora_rank, 0, idx_dim, 0, cfg.q_lora_rank,
          lw.idx_wqb_q, lw.idx_wqb_s, local_bytes);
      bool ok_w = load_f32_matrix_any(
          device, m, shards, rp + ".attn.indexer.weights_proj", ap + ".self_attn.indexer.weights_proj",
          cfg.index_n_heads, H, lw.idx_weights_f32, local_bytes);
      lw.has_indexer = ok_q && ok_w;
      if (is_kv_source_layer(l)) {
        load_f32_matrix_any(
            device, m, shards, rp + ".attn.indexer.wk", ap + ".self_attn.indexer.k_proj",
            cfg.index_head_dim, D, lw.idx_wk_f32, local_bytes);
        load_f32_buf(rp + ".attn.indexer.k_norm.weight", ap + ".self_attn.indexer.k_norm.weight",
                     cfg.index_head_dim, lw.idx_k_norm);
      }
    }
  }
  return true;
}

}  // namespace

bool load_sharded_metal_weights(
    id<MTLDevice> device,
    const std::string& model_dir,
    const ModelConfig& cfg,
    const TpPlan& plan,
    MetalModelWeights& out_weights,
    std::string& err_out) {
  const auto t0 = std::chrono::steady_clock::now();
  if (!weights::load_checkpoint_manifest(model_dir, out_weights.manifest)) {
    err_out = out_weights.manifest.validation_error;
    return false;
  }
  const auto& m = out_weights.manifest;
  out_weights.detected_version = m.detected_version;

  MappedShards shards;
  if (!shards.open_all(m.shard_files, err_out)) {
    return false;
  }

  const uint32_t H = cfg.hidden_size;
  const uint32_t D = cfg.head_dim;
  const uint32_t I_full = cfg.moe_intermediate_size;
  const uint32_t I_loc = plan.moe_inter_count;
  const uint32_t I_off = plan.moe_inter_start;
  const uint32_t E = cfg.n_routed_experts;
  const uint32_t heads_per_group = cfg.num_attention_heads / cfg.o_groups;

  uint64_t gpu_bytes = 0;

  // 1. Precomputed RoPE inverse frequency tables ([32] FP32 each)
  out_weights.inv_freq_plain = alloc_shared(device, (cfg.qk_rope_head_dim / 2u) * sizeof(float), gpu_bytes);
  out_weights.inv_freq_yarn = alloc_shared(device, (cfg.qk_rope_head_dim / 2u) * sizeof(float), gpu_bytes);
  compute_rope_inv_freq(cfg.qk_rope_head_dim, cfg.rope_theta, false,
                        static_cast<float*>([out_weights.inv_freq_plain contents]));
  compute_rope_inv_freq(cfg.qk_rope_head_dim, cfg.compress_rope_theta, true,
                        static_cast<float*>([out_weights.inv_freq_yarn contents]));

  // 2. Embed + Final norm + Vocab-sharded LM head
  const TensorEntry* tv_embed = find_any(m, "embed.weight", "model.embed_tokens.weight");
  const TensorEntry* tv_norm = find_any(m, "norm.weight", "model.norm.weight");
  const TensorEntry* tv_head = find_any(m, "head.weight", "lm_head.weight");
  if (!tv_embed || !tv_norm || !tv_head) {
    err_out = "Checkpoint missing embed.weight / norm.weight / head.weight";
    return false;
  }

  out_weights.embed_bf16 = alloc_shared(device, size_t(cfg.vocab_size) * H * sizeof(uint16_t), gpu_bytes);
  copy_to_bf16(shards.ptr_for(*tv_embed), tv_embed->dtype, 0, size_t(cfg.vocab_size) * H,
               static_cast<uint16_t*>([out_weights.embed_bf16 contents]));

  out_weights.final_norm = alloc_shared(device, size_t(H) * sizeof(float), gpu_bytes);
  copy_to_f32(shards.ptr_for(*tv_norm), tv_norm->dtype, 0, H,
              static_cast<float*>([out_weights.final_norm contents]));

  out_weights.lm_head_bf16 = alloc_shared(device, size_t(plan.vocab_count) * H * sizeof(uint16_t), gpu_bytes);
  copy_to_bf16(shards.ptr_for(*tv_head), tv_head->dtype,
               size_t(plan.vocab_start) * H, size_t(plan.vocab_count) * H,
               static_cast<uint16_t*>([out_weights.lm_head_bf16 contents]));

  // 3. Parallel 16-thread sharded streaming into Metal unified memory across all 40 layers!
  out_weights.layers.resize(cfg.num_hidden_layers);
  std::atomic<uint64_t> atomic_gpu_bytes{gpu_bytes};
  std::atomic<bool> failed{false};
  std::string first_err;
  std::mutex err_mtx;

  const uint32_t num_threads = std::min<uint32_t>(
      std::max<uint32_t>(1u, std::thread::hardware_concurrency()),
      std::min<uint32_t>(cfg.num_hidden_layers, 16u));

  std::atomic<uint32_t> next_layer{0};
  std::vector<std::thread> workers;
  workers.reserve(num_threads);

  for (uint32_t ti = 0; ti < num_threads; ++ti) {
    workers.emplace_back([&]() {
      uint64_t local_bytes = 0;
      while (!failed.load(std::memory_order_relaxed)) {
        const uint32_t l = next_layer.fetch_add(1u);
        if (l >= cfg.num_hidden_layers) break;

        auto& lw = out_weights.layers[l];
        const std::string rp = "layers." + std::to_string(l);
        const std::string ap = "model.layers." + std::to_string(l);
        std::string lerr;
        if (!load_one_transformer_layer(device, m, shards, cfg, plan, rp, ap, E, int32_t(l), lw, local_bytes, lerr)) {
          std::lock_guard<std::mutex> lk(err_mtx);
          if (first_err.empty()) first_err = lerr;
          failed.store(true, std::memory_order_release);
          break;
        }
      }
      atomic_gpu_bytes.fetch_add(local_bytes, std::memory_order_relaxed);
    });
  }

  for (auto& w : workers) w.join();
  if (failed.load()) {
    err_out = first_err;
    return false;
  }

  uint64_t extra_bytes = 0;

  // 4. Engram Layers 1 & 14 (6-way GPU-sharded in <2.15 GB chunks when world_size >= 2,
  //    or zero-RAM host pread fallback when world_size == 1 or DSV41_ENGRAM_HOST=1!)
  const char* env_engram_host = std::getenv("DSV41_ENGRAM_HOST");
  const bool force_host_engram = (env_engram_host && std::strcmp(env_engram_host, "1") == 0);
  const uint32_t engram_layers[2] = {kEngramLayer0, kEngramLayer1};
  for (uint32_t ei = 0; ei < 2u; ++ei) {
    const uint32_t l = engram_layers[ei];
    const std::string rp = "layers." + std::to_string(l) + ".engram";
    const std::string ap = "model.layers." + std::to_string(l) + ".engram";
    auto& ew = out_weights.engrams[ei];
    ew.layer_idx = l;

    const TensorEntry* tv_ew = find_any(m, rp + ".embed.weight", ap + ".embed.weight");
    const TensorEntry* tv_es = find_any(m, rp + ".embed.scale", ap + ".embed.scale");
    if (!tv_ew || tv_ew->shape.size() < 2) continue;

    ew.total_rows = tv_ew->shape[0];
    bool ok_wkv = load_mxfp8_sliced(
        device, m, shards, rp + ".wkv", ap + ".wkv",
        (cfg.hc_mult + 1u) * H, kEngramRowDim,
        0, (cfg.hc_mult + 1u) * H, 0, kEngramRowDim,
        ew.wkv_q, ew.wkv_s, extra_bytes);
    if (!ok_wkv) continue;

    ew.q_weight = alloc_shared(device, size_t(cfg.hc_mult) * H * sizeof(float), extra_bytes);
    ew.k_weight = alloc_shared(device, size_t(cfg.hc_mult) * H * sizeof(float), extra_bytes);
    if (const auto* tv = find_any(m, rp + ".q_weight", ap + ".q_weight")) {
      copy_to_f32(shards.ptr_for(*tv), tv->dtype, 0, std::min(size_t(cfg.hc_mult) * H, elem_count_of(*tv)),
                  static_cast<float*>([ew.q_weight contents]));
    }
    if (const auto* tv = find_any(m, rp + ".k_weight", ap + ".k_weight")) {
      copy_to_f32(shards.ptr_for(*tv), tv->dtype, 0, std::min(size_t(cfg.hc_mult) * H, elem_count_of(*tv)),
                  static_cast<float*>([ew.k_weight contents]));
    }

    const bool use_gpu_shard = (!force_host_engram && plan.world_size >= 2u);
    if (use_gpu_shard) {
      const uint64_t r_start = (ei == 0) ? plan.engram0_row_start : plan.engram1_row_start;
      const uint64_t r_count = std::min<uint64_t>(
          (ei == 0) ? plan.engram0_row_count : plan.engram1_row_count,
          (r_start < ew.total_rows) ? (ew.total_rows - r_start) : 0ULL);
      ew.local_row_start = r_start;
      ew.local_row_count = r_count;
      ew.gpu_sharded = true;

      const uint8_t* w_ptr = shards.ptr_for(*tv_ew);
      const uint8_t* s_ptr = tv_es ? shards.ptr_for(*tv_es) : nullptr;
      const uint32_t scale_cols = kEngramHeadDim / 32u;  // 8

      for (uint64_t off = 0; off < r_count; off += kEngramChunkRows) {
        const uint64_t cnt = std::min<uint64_t>(kEngramChunkRows, r_count - off);
        MetalEngramChunk ch{};
        ch.global_row_start = r_start + off;
        ch.row_count = cnt;
        ch.w_q = alloc_shared(device, size_t(cnt) * kEngramHeadDim, extra_bytes);
        ch.w_s = alloc_shared(device, size_t(cnt) * scale_cols, extra_bytes);
        if (w_ptr) {
          std::memcpy([ch.w_q contents],
                      w_ptr + (r_start + off) * size_t(kEngramHeadDim),
                      size_t(cnt) * kEngramHeadDim);
        }
        auto* ds = static_cast<uint8_t*>([ch.w_s contents]);
        if (tv_es && s_ptr) {
          if (tv_es->dtype == TensorDType::U8 || tv_es->dtype == TensorDType::I8 || tv_es->dtype == TensorDType::F8_E4M3) {
            std::memcpy(ds, s_ptr + (r_start + off) * size_t(scale_cols), size_t(cnt) * scale_cols);
          } else {
            for (uint64_t i = 0; i < cnt * scale_cols; ++i) {
              ds[i] = scale_elem_to_ue8m0(s_ptr, tv_es->dtype, (r_start + off) * scale_cols + i);
            }
          }
        } else {
          std::memset(ds, 127, size_t(cnt) * scale_cols);
        }
        ew.chunks.push_back(std::move(ch));
      }
      ew.present = true;
    } else {
      // Zero-RAM host pread fallback (for single-Mac TP=1 parity tests!)
      ew.gpu_sharded = false;
      ew.local_row_start = 0;
      ew.local_row_count = ew.total_rows;
      ew.host_w_fd = open(tv_ew->shard_file.c_str(), O_RDONLY);
      ew.host_w_off = tv_ew->abs_file_offset();
      if (tv_es) {
        ew.host_s_fd = open(tv_es->shard_file.c_str(), O_RDONLY);
        ew.host_s_off = tv_es->abs_file_offset();
        ew.host_s_dtype = tv_es->dtype;
      }
      ew.present = (ew.host_w_fd >= 0);
    }
  }

  // 5. 3-Stage DSpark Neural Drafter (mtp.0..2 + markov_head)
  const TensorEntry* tv_main_proj = find_any(m, "mtp.0.main_proj.weight");
  if (tv_main_proj && cfg.num_dspark_stages > 0) {
    auto& ds = out_weights.dspark;
    ds.num_stages = cfg.num_dspark_stages;
    ds.n_experts = cfg.dspark_n_routed_experts;
    ds.top_k = cfg.dspark_num_experts_per_tok;
    ds.markov_rank = cfg.dspark_markov_rank;

    bool ok_mp = load_mxfp8_sliced(
        device, m, shards, "mtp.0.main_proj", "mtp.0.main_proj",
        H, 3u * H, 0, H, 0, 3u * H, ds.main_proj_q, ds.main_proj_s, extra_bytes);
    ds.main_norm = alloc_shared(device, size_t(H) * sizeof(float), extra_bytes);
    if (const auto* tv = find_any(m, "mtp.0.main_norm.weight")) {
      copy_to_f32(shards.ptr_for(*tv), tv->dtype, 0, H, static_cast<float*>([ds.main_norm contents]));
    }
    const std::string last_mtp = "mtp." + std::to_string(ds.num_stages - 1u);
    ds.final_norm = alloc_shared(device, size_t(H) * sizeof(float), extra_bytes);
    if (const auto* tv = find_any(m, last_mtp + ".norm.weight")) {
      copy_to_f32(shards.ptr_for(*tv), tv->dtype, 0, H, static_cast<float*>([ds.final_norm contents]));
    }

    // Markov bigram head (search stage 2, 1, 0 just like sanitize_mtp_weights)
    const TensorEntry* tv_mw1 = nullptr;
    const TensorEntry* tv_mw2 = nullptr;
    for (int si = int(ds.num_stages) - 1; si >= 0; --si) {
      const std::string mp = "mtp." + std::to_string(si) + ".markov_head";
      if (!tv_mw1) tv_mw1 = find_any(m, mp + ".embed.weight");
      if (!tv_mw2) tv_mw2 = find_any(m, mp + ".head.weight");
    }
    if (tv_mw1 && tv_mw2) {
      ds.markov_w1_bf16 = alloc_shared(device, size_t(cfg.vocab_size) * ds.markov_rank * sizeof(uint16_t), extra_bytes);
      copy_to_bf16(shards.ptr_for(*tv_mw1), tv_mw1->dtype, 0, size_t(cfg.vocab_size) * ds.markov_rank,
                   static_cast<uint16_t*>([ds.markov_w1_bf16 contents]));
      ds.markov_w2_shard_bf16 = alloc_shared(device, size_t(plan.vocab_count) * ds.markov_rank * sizeof(uint16_t), extra_bytes);
      copy_to_bf16(shards.ptr_for(*tv_mw2), tv_mw2->dtype,
                   size_t(plan.vocab_start) * ds.markov_rank, size_t(plan.vocab_count) * ds.markov_rank,
                   static_cast<uint16_t*>([ds.markov_w2_shard_bf16 contents]));
    }

    ds.stages.resize(ds.num_stages);
    bool all_stages_ok = ok_mp && (ds.markov_w1_bf16 != nil) && (ds.markov_w2_shard_bf16 != nil);
    for (uint32_t si = 0; si < ds.num_stages && all_stages_ok; ++si) {
      const std::string rp = "mtp." + std::to_string(si);
      std::string serr;
      all_stages_ok = load_one_transformer_layer(
          device, m, shards, cfg, plan, rp, rp, ds.n_experts, -1, ds.stages[si], extra_bytes, serr);
      if (!all_stages_ok) {
        std::fprintf(stderr, "[dsv41-metal] DSpark stage %u skipped: %s\n", si, serr.c_str());
      }
    }
    ds.present = all_stages_ok;
  }

  atomic_gpu_bytes.fetch_add(extra_bytes, std::memory_order_relaxed);
  const auto t1 = std::chrono::steady_clock::now();
  out_weights.loaded = true;
  out_weights.total_gpu_bytes = atomic_gpu_bytes.load();
  out_weights.load_seconds = std::chrono::duration<double>(t1 - t0).count();

  std::fprintf(stderr,
               "[dsv41-metal] Loaded DeepSeek-V4.1-%s (%u layers, engram=%s/%s, dspark=%s, TP rank %u/%u): %.2f GiB GPU weights in %.2fs (%.1f GB/s)\n",
               out_weights.detected_version.c_str(),
               cfg.num_hidden_layers,
               out_weights.engrams[0].present ? (out_weights.engrams[0].gpu_sharded ? "gpu" : "host") : "off",
               out_weights.engrams[1].present ? (out_weights.engrams[1].gpu_sharded ? "gpu" : "host") : "off",
               out_weights.dspark.present ? "3-stage" : "off",
               plan.rank, plan.world_size,
               static_cast<double>(out_weights.total_gpu_bytes) / (1024.0 * 1024.0 * 1024.0),
               out_weights.load_seconds,
               (static_cast<double>(out_weights.total_gpu_bytes) / 1e9) / std::max(out_weights.load_seconds, 1e-6));
  return true;
}

}  // namespace dsv41
