#include "dsv41_safetensors.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>

namespace fs = std::filesystem;

namespace dsv41 {
namespace weights {

namespace {

TensorDType parse_dtype(const std::string& s) {
  if (s == "BF16") return TensorDType::BF16;
  if (s == "F16") return TensorDType::F16;
  if (s == "F32") return TensorDType::F32;
  if (s == "U8" || s == "F8_E8M0") return TensorDType::U8;
  if (s == "I8") return TensorDType::I8;
  if (s == "F8_E4M3") return TensorDType::F8_E4M3;
  if (s == "I32") return TensorDType::I32;
  if (s == "I64") return TensorDType::I64;
  return TensorDType::Unknown;
}

// Minimal, zero-dependency, strict safetensors JSON header scanner
// Format: {"tensor_name":{"dtype":"BF16","shape":[M,K],"data_offsets":[b,e]}, ...}
void skip_ws(const std::string& s, size_t& p) {
  while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
}

bool parse_json_string(const std::string& s, size_t& p, std::string& out) {
  skip_ws(s, p);
  if (p >= s.size() || s[p] != '"') return false;
  ++p;
  out.clear();
  while (p < s.size() && s[p] != '"') {
    if (s[p] == '\\' && p + 1 < s.size()) {
      ++p;
    }
    out.push_back(s[p++]);
  }
  if (p >= s.size() || s[p] != '"') return false;
  ++p;
  return true;
}

bool parse_json_uint64(const std::string& s, size_t& p, uint64_t& out) {
  skip_ws(s, p);
  if (p >= s.size() || !std::isdigit(static_cast<unsigned char>(s[p]))) return false;
  uint64_t v = 0;
  while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) {
    v = v * 10u + static_cast<uint64_t>(s[p++] - '0');
  }
  out = v;
  return true;
}

bool skip_json_value(const std::string& s, size_t& p);

bool skip_json_object(const std::string& s, size_t& p) {
  skip_ws(s, p);
  if (p >= s.size() || s[p] != '{') return false;
  ++p;
  skip_ws(s, p);
  if (p < s.size() && s[p] == '}') { ++p; return true; }
  while (p < s.size()) {
    std::string k;
    if (!parse_json_string(s, p, k)) return false;
    skip_ws(s, p);
    if (p >= s.size() || s[p] != ':') return false;
    ++p;
    if (!skip_json_value(s, p)) return false;
    skip_ws(s, p);
    if (p < s.size() && s[p] == ',') { ++p; continue; }
    if (p < s.size() && s[p] == '}') { ++p; return true; }
    return false;
  }
  return false;
}

bool skip_json_array(const std::string& s, size_t& p) {
  skip_ws(s, p);
  if (p >= s.size() || s[p] != '[') return false;
  ++p;
  skip_ws(s, p);
  if (p < s.size() && s[p] == ']') { ++p; return true; }
  while (p < s.size()) {
    if (!skip_json_value(s, p)) return false;
    skip_ws(s, p);
    if (p < s.size() && s[p] == ',') { ++p; continue; }
    if (p < s.size() && s[p] == ']') { ++p; return true; }
    return false;
  }
  return false;
}

bool skip_json_value(const std::string& s, size_t& p) {
  skip_ws(s, p);
  if (p >= s.size()) return false;
  if (s[p] == '"') { std::string tmp; return parse_json_string(s, p, tmp); }
  if (s[p] == '{') return skip_json_object(s, p);
  if (s[p] == '[') return skip_json_array(s, p);
  while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
         !std::isspace(static_cast<unsigned char>(s[p]))) {
    ++p;
  }
  return true;
}

bool parse_uint64_array(const std::string& s, size_t& p, std::vector<uint64_t>& out) {
  skip_ws(s, p);
  if (p >= s.size() || s[p] != '[') return false;
  ++p;
  out.clear();
  skip_ws(s, p);
  if (p < s.size() && s[p] == ']') { ++p; return true; }
  while (p < s.size()) {
    uint64_t v = 0;
    if (!parse_json_uint64(s, p, v)) return false;
    out.push_back(v);
    skip_ws(s, p);
    if (p < s.size() && s[p] == ',') { ++p; continue; }
    if (p < s.size() && s[p] == ']') { ++p; return true; }
    return false;
  }
  return false;
}

bool replace_once(std::string& s, const std::string& from, const std::string& to) {
  const size_t pos = s.find(from);
  if (pos == std::string::npos) return false;
  s.replace(pos, from.size(), to);
  return true;
}

}  // namespace

std::string canonicalize_v41_tensor_name(const std::string& raw_name) {
  // Matches DeepSeek-V4.1-Flash (1017 & 1214) _RENAMES + _EXPERT_KEY + _MTP_EXPERT_KEY in model.py
  if (raw_name == "embed.weight") return "model.embed_tokens.weight";
  if (raw_name == "head.weight") return "lm_head.weight";
  if (raw_name == "norm.weight") return "model.norm.weight";

  std::string k = raw_name;
  if (k.rfind("layers.", 0) == 0) {
    k = "model." + k;
  } else if (k.rfind("mtp.", 0) == 0) {
    k = "dspark." + k;
  }

  // Attention / FFN / mHC / Engram renames
  replace_once(k, ".attn.wq_a.", ".self_attn.q_a_proj.");
  replace_once(k, ".attn.q_norm.", ".self_attn.q_a_layernorm.");
  replace_once(k, ".attn.wq_b.", ".self_attn.q_b_proj.");
  replace_once(k, ".attn.wkv.", ".self_attn.kv_proj.");
  replace_once(k, ".attn.kv_norm.", ".self_attn.kv_layernorm.");
  replace_once(k, ".attn.wo_a.", ".self_attn.o_a_proj.");
  replace_once(k, ".attn.wo_b.", ".self_attn.o_b_proj.");
  replace_once(k, ".attn.attn_sink", ".self_attn.attn_sink");
  replace_once(k, ".attn.compressor.", ".self_attn.compressor.");
  replace_once(k, ".attn.indexer.", ".self_attn.indexer.");
  replace_once(k, ".attn_norm.", ".input_layernorm.");
  replace_once(k, ".ffn_norm.", ".post_attention_layernorm.");
  replace_once(k, ".ffn.shared_experts.w1.", ".mlp.shared_experts.gate_proj.");
  replace_once(k, ".ffn.shared_experts.w2.", ".mlp.shared_experts.down_proj.");
  replace_once(k, ".ffn.shared_experts.w3.", ".mlp.shared_experts.up_proj.");
  replace_once(k, ".ffn.gate.", ".mlp.gate.");
  replace_once(k, ".ffn.experts.", ".mlp.experts.");
  replace_once(k, ".w1.", ".gate_proj.");
  replace_once(k, ".w2.", ".down_proj.");
  replace_once(k, ".w3.", ".up_proj.");
  return k;
}

bool parse_safetensors_header(
    const std::string& file_path,
    std::vector<TensorEntry>& out_entries,
    std::string& err_out) {
  out_entries.clear();
  std::ifstream f(file_path, std::ios::binary);
  if (!f.is_open()) {
    err_out = "Failed to open safetensors file: " + file_path;
    return false;
  }

  uint64_t header_len = 0;
  f.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
  if (!f || header_len == 0 || header_len > 256ULL * 1024ULL * 1024ULL) {
    err_out = "Invalid safetensors header length in: " + file_path;
    return false;
  }

  std::string header(static_cast<size_t>(header_len), '\0');
  f.read(header.data(), static_cast<std::streamsize>(header_len));
  if (!f) {
    err_out = "Truncated safetensors header in: " + file_path;
    return false;
  }

  const uint64_t data_base = 8ULL + header_len;
  size_t p = 0;
  skip_ws(header, p);
  if (p >= header.size() || header[p] != '{') {
    err_out = "Malformed JSON root in safetensors header: " + file_path;
    return false;
  }
  ++p;

  while (p < header.size()) {
    skip_ws(header, p);
    if (p < header.size() && header[p] == '}') break;

    std::string tname;
    if (!parse_json_string(header, p, tname)) {
      err_out = "Failed parsing tensor key in: " + file_path;
      return false;
    }
    skip_ws(header, p);
    if (p >= header.size() || header[p] != ':') {
      err_out = "Expected ':' after tensor key in: " + file_path;
      return false;
    }
    ++p;

    if (tname == "__metadata__") {
      if (!skip_json_value(header, p)) {
        err_out = "Failed skipping __metadata__ in: " + file_path;
        return false;
      }
    } else {
      skip_ws(header, p);
      if (p >= header.size() || header[p] != '{') {
        err_out = "Expected object for tensor " + tname;
        return false;
      }
      ++p;
      TensorEntry e{};
      e.name = tname;
      e.canonical_name = canonicalize_v41_tensor_name(tname);
      e.shard_file = file_path;
      e.file_data_base = data_base;

      while (p < header.size()) {
        skip_ws(header, p);
        if (p < header.size() && header[p] == '}') { ++p; break; }
        std::string field;
        if (!parse_json_string(header, p, field)) return false;
        skip_ws(header, p);
        if (p >= header.size() || header[p] != ':') return false;
        ++p;
        if (field == "dtype") {
          std::string dt;
          if (!parse_json_string(header, p, dt)) return false;
          e.dtype = parse_dtype(dt);
        } else if (field == "shape") {
          if (!parse_uint64_array(header, p, e.shape)) return false;
        } else if (field == "data_offsets") {
          std::vector<uint64_t> offs;
          if (!parse_uint64_array(header, p, offs) || offs.size() != 2) return false;
          e.data_offset_begin = offs[0];
          e.data_offset_end = offs[1];
        } else {
          if (!skip_json_value(header, p)) return false;
        }
        skip_ws(header, p);
        if (p < header.size() && header[p] == ',') ++p;
      }
      out_entries.push_back(std::move(e));
    }

    skip_ws(header, p);
    if (p < header.size() && header[p] == ',') ++p;
  }

  return true;
}

bool load_checkpoint_manifest(
    const std::string& model_dir,
    CheckpointManifest& out_manifest) {
  out_manifest = CheckpointManifest{};
  out_manifest.model_dir = model_dir;

  if (!fs::exists(model_dir) || !fs::is_directory(model_dir)) {
    out_manifest.validation_error = "Model directory does not exist: " + model_dir;
    return false;
  }

  // Detect checkpoint lineage from directory name / config.json
  if (model_dir.find("1214") != std::string::npos) {
    out_manifest.detected_version = "1214";
  } else if (model_dir.find("1017") != std::string::npos) {
    out_manifest.detected_version = "1017";
  } else {
    out_manifest.detected_version = "custom";
  }

  // Collect all .safetensors shards in deterministic order
  for (const auto& entry : fs::directory_iterator(model_dir)) {
    if (!entry.is_regular_file()) continue;
    const auto p = entry.path();
    if (p.extension() == ".safetensors") {
      out_manifest.shard_files.push_back(p.string());
    }
  }
  std::sort(out_manifest.shard_files.begin(), out_manifest.shard_files.end());
  out_manifest.found_shard_count = static_cast<uint32_t>(out_manifest.shard_files.size());

  if (out_manifest.shard_files.empty()) {
    out_manifest.validation_error = "No .safetensors files found in: " + model_dir;
    return false;
  }

  // Detect shard-count consistency from filename pattern `*-XXXXX-of-YYYYY.safetensors`
  auto parse_shard_suffix = [](std::string_view fname, uint32_t& idx, uint32_t& tot) -> bool {
    constexpr std::string_view kExt = ".safetensors";
    if (fname.size() <= kExt.size() ||
        fname.substr(fname.size() - kExt.size()) != kExt) {
      return false;
    }
    std::string_view stem = fname.substr(0, fname.size() - kExt.size());
    const size_t of_pos = stem.rfind("-of-");
    if (of_pos == std::string_view::npos || of_pos == 0) return false;
    std::string_view tot_sv = stem.substr(of_pos + 4);
    const size_t idx_dash = stem.rfind('-', of_pos - 1);
    if (idx_dash == std::string_view::npos) return false;
    std::string_view idx_sv = stem.substr(idx_dash + 1, of_pos - (idx_dash + 1));
    if (idx_sv.empty() || tot_sv.empty()) return false;
    auto parse_u32 = [](std::string_view sv, uint32_t& out) -> bool {
      uint32_t v = 0;
      for (char c : sv) {
        if (c < '0' || c > '9') return false;
        v = v * 10u + static_cast<uint32_t>(c - '0');
      }
      out = v;
      return true;
    };
    return parse_u32(idx_sv, idx) && parse_u32(tot_sv, tot);
  };

  std::unordered_map<uint32_t, bool> seen_shard_nums;
  uint32_t expected_total = 0;

  for (const auto& sf : out_manifest.shard_files) {
    const std::string fname = fs::path(sf).filename().string();
    uint32_t idx = 0, tot = 0;
    if (parse_shard_suffix(fname, idx, tot)) {
      if (expected_total == 0) {
        expected_total = tot;
      } else if (expected_total != tot) {
        out_manifest.mixed_version_detected = true;
        out_manifest.validation_error =
            "Mixed shard totals detected (possible 1017/1214 mix): expected " +
            std::to_string(expected_total) + " vs " + std::to_string(tot);
        return false;
      }
      seen_shard_nums[idx] = true;
    }

    std::vector<TensorEntry> entries;
    std::string err;
    if (!parse_safetensors_header(sf, entries, err)) {
      out_manifest.validation_error = err;
      return false;
    }

    for (auto& e : entries) {
      out_manifest.total_weight_bytes += e.num_bytes();
      if (e.name.find("engram") != std::string::npos) {
        out_manifest.has_engram_shards = true;
      }
      if (e.name.find("mtp.") != std::string::npos || e.canonical_name.find("dspark.") != std::string::npos) {
        out_manifest.has_dspark_mtp = true;
      }
      // Duplicate tensor key across shards is a strong signal of mixed 1017/1214 files!
      if (out_manifest.tensors.count(e.canonical_name)) {
        out_manifest.mixed_version_detected = true;
        out_manifest.validation_error =
            "Duplicate tensor across shards (possible mixed 1017/1214 weights): " + e.canonical_name;
        return false;
      }
      out_manifest.tensors.emplace(e.canonical_name, std::move(e));
    }
  }

  out_manifest.expected_shard_count = expected_total > 0 ? expected_total : out_manifest.found_shard_count;
  if (expected_total > 0 && seen_shard_nums.size() != expected_total) {
    out_manifest.validation_error =
        "Incomplete checkpoint: found " + std::to_string(seen_shard_nums.size()) +
        " of " + std::to_string(expected_total) + " safetensors shards";
    return false;
  }

  return true;
}

bool read_tensor_slice(
    const TensorEntry& entry,
    uint64_t byte_offset,
    void* dst,
    uint64_t byte_len,
    std::string& err_out) {
  if (byte_offset + byte_len > entry.num_bytes()) {
    err_out = "Tensor slice out of range for " + entry.name;
    return false;
  }
  const int fd = ::open(entry.shard_file.c_str(), O_RDONLY);
  if (fd < 0) {
    err_out = "Failed to open shard file: " + entry.shard_file;
    return false;
  }
#if defined(F_NOCACHE)
  ::fcntl(fd, F_NOCACHE, 1);
#endif
  auto* out = static_cast<uint8_t*>(dst);
  uint64_t done = 0;
  const uint64_t base = entry.abs_file_offset() + byte_offset;
  while (done < byte_len) {
    const ssize_t n = ::pread(fd, out + done, static_cast<size_t>(byte_len - done),
                              static_cast<off_t>(base + done));
    if (n <= 0) {
      ::close(fd);
      err_out = "Short pread on tensor " + entry.name;
      return false;
    }
    done += static_cast<uint64_t>(n);
  }
  ::close(fd);
  return true;
}

}  // namespace weights
}  // namespace dsv41
