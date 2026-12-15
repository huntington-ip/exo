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
  out_s = alloc_shared(dev, size_t(rb_cnt) * cb_cnt, gpu_bytes);
  auto* dst_q = static_cast<uint8_t*>([out_q contents]);
  auto* dst_s = static_cast<uint8_t*>([out_s contents]);

  if (w->dtype == TensorDType::U8 || w->dtype == TensorDType::I8 || w->dtype == TensorDType::F8_E4M3) {
    for (uint32_t r = 0; r < r_cnt; ++r) {
      std::memcpy(dst_q + size_t(r) * c_cnt, w_data + size_t(r0 + r) * K_full + c0, c_cnt);
    }
    const uint8_t* s_data = s ? shards.ptr_for(*s) : nullptr;
    if (s && s_data) {
      const bool per_row_scale = (!s->shape.empty() && s->shape[0] == M_full);
      const uint32_t rb0 = r0 / 32u;
      const uint32_t cb0 = c0 / 32u;
      for (uint32_t rb = 0; rb < rb_cnt; ++rb) {
        const size_t src_row = per_row_scale ? size_t(r0 + rb * 32u) : size_t(rb0 + rb);
        for (uint32_t cb = 0; cb < cb_cnt; ++cb) {
          dst_s[size_t(rb) * cb_cnt + cb] =
              scale_elem_to_ue8m0(s_data, s->dtype, src_row * kb_full + cb0 + cb);
        }
      }
    } else {
      std::memset(dst_s, 127, size_t(rb_cnt) * cb_cnt);
    }
    return true;
  }

  std::vector<float> slice_f32(size_t(r_cnt) * c_cnt);
  for (uint32_t r = 0; r < r_cnt; ++r) {
    copy_to_f32(w_data, w->dtype, size_t(r0 + r) * K_full + c0, c_cnt, slice_f32.data() + size_t(r) * c_cnt);
  }
  quant::quantize_mxfp8_32x32(slice_f32.data(), r_cnt, c_cnt, dst_q, dst_s);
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
          std::lock_guard<std::mutex> lk(err_mtx);
          if (first_err.empty()) first_err = "Missing attention MXFP8 weights in layer " + std::to_string(l);
          failed.store(true, std::memory_order_release);
          break;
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
          total_oa_s_bytes += size_t((cfg.o_lora_rank + 31u) / 32u) * ((k_g + 31u) / 32u);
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
              for (uint32_t r = 0; r < cfg.o_lora_rank; ++r) {
                const size_t src_row = size_t(g) * cfg.o_lora_rank + r;
                std::memcpy(dst_q + gd.weight_row_offset + size_t(r) * k_g,
                            w_ptr + src_row * full_k_g + c0_g, k_g);
              }
            }
            if (tv_oa_s && s_ptr) {
              const bool per_row = (!tv_oa_s->shape.empty() && tv_oa_s->shape[0] == cfg.o_groups * cfg.o_lora_rank);
              for (uint32_t rb = 0; rb < rb_o; ++rb) {
                const size_t src_rb = per_row
                    ? (size_t(g) * cfg.o_lora_rank + rb * 32u)
                    : (size_t(g) * rb_o + rb);
                for (uint32_t cb = 0; cb < kb_g; ++cb) {
                  dst_s[gd.weight_col_stride + size_t(rb) * kb_g + cb] =
                      scale_elem_to_ue8m0(s_ptr, tv_oa_s->dtype, src_rb * full_kb_g + (c0_g / 32u) + cb);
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

        // Router (BF16) + bias (FP32)
        lw.router_bf16 = alloc_shared(device, size_t(E) * H * sizeof(uint16_t), local_bytes);
        if (const auto* tv_r = find_any(m, rp + ".ffn.gate.weight", ap + ".mlp.gate.weight")) {
          copy_to_bf16(shards.ptr_for(*tv_r), tv_r->dtype, 0, size_t(E) * H,
                       static_cast<uint16_t*>([lw.router_bf16 contents]));
        }
        load_f32_buf(rp + ".ffn.gate.bias", ap + ".mlp.gate.e_score_correction_bias", E, lw.router_bias);

        // Shared expert MXFP8 (sharded along I_loc)
        load_mxfp8_sliced(device, m, shards, rp + ".ffn.shared_experts.w1", ap + ".mlp.shared_experts.gate_proj",
                          I_full, H, I_off, I_loc, 0, H, lw.sh_w1_q, lw.sh_w1_s, local_bytes);
        load_mxfp8_sliced(device, m, shards, rp + ".ffn.shared_experts.w3", ap + ".mlp.shared_experts.up_proj",
                          I_full, H, I_off, I_loc, 0, H, lw.sh_w3_q, lw.sh_w3_s, local_bytes);
        load_mxfp8_sliced(device, m, shards, rp + ".ffn.shared_experts.w2", ap + ".mlp.shared_experts.down_proj",
                          H, I_full, 0, H, I_off, I_loc, lw.sh_w2_q, lw.sh_w2_s, local_bytes);

        // Routed Experts MXFP4 (384 experts -> contiguous GPU slabs)
        const size_t w1_q_row_b = H / 2u;
        const size_t w1_s_row_b = H / 32u;
        const size_t w2_q_row_b = I_loc / 2u;
        const size_t w2_s_row_b = I_loc / 32u;
        lw.exp_w1_q = alloc_shared(device, size_t(E) * I_loc * w1_q_row_b, local_bytes);
        lw.exp_w1_s = alloc_shared(device, size_t(E) * I_loc * w1_s_row_b, local_bytes);
        lw.exp_w3_q = alloc_shared(device, size_t(E) * I_loc * w1_q_row_b, local_bytes);
        lw.exp_w3_s = alloc_shared(device, size_t(E) * I_loc * w1_s_row_b, local_bytes);
        lw.exp_w2_q = alloc_shared(device, size_t(E) * H * w2_q_row_b, local_bytes);
        lw.exp_w2_s = alloc_shared(device, size_t(E) * H * w2_s_row_b, local_bytes);

        auto* e1q = static_cast<uint8_t*>([lw.exp_w1_q contents]);
        auto* e1s = static_cast<uint8_t*>([lw.exp_w1_s contents]);
        auto* e3q = static_cast<uint8_t*>([lw.exp_w3_q contents]);
        auto* e3s = static_cast<uint8_t*>([lw.exp_w3_s contents]);
        auto* e2q = static_cast<uint8_t*>([lw.exp_w2_q contents]);
        auto* e2s = static_cast<uint8_t*>([lw.exp_w2_s contents]);

        for (uint32_t e = 0; e < E; ++e) {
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
      }
      atomic_gpu_bytes.fetch_add(local_bytes, std::memory_order_relaxed);
    });
  }

  for (auto& w : workers) w.join();
  if (failed.load()) {
    err_out = first_err;
    return false;
  }

  const auto t1 = std::chrono::steady_clock::now();
  out_weights.loaded = true;
  out_weights.total_gpu_bytes = atomic_gpu_bytes.load();
  out_weights.load_seconds = std::chrono::duration<double>(t1 - t0).count();

  std::fprintf(stderr,
               "[dsv41-metal] Loaded DeepSeek-V4.1-%s (%u layers, TP rank %u/%u): %.2f GiB GPU weights in %.2fs (%.1f GB/s)\n",
               out_weights.detected_version.c_str(),
               cfg.num_hidden_layers, plan.rank, plan.world_size,
               static_cast<double>(out_weights.total_gpu_bytes) / (1024.0 * 1024.0 * 1024.0),
               out_weights.load_seconds,
               (static_cast<double>(out_weights.total_gpu_bytes) / 1e9) / std::max(out_weights.load_seconds, 1e-6));
  return true;
}

}  // namespace dsv41
