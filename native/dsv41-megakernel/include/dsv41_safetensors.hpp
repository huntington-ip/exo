#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {
namespace weights {

enum class TensorDType : uint8_t {
  Unknown = 0,
  BF16 = 1,
  F16 = 2,
  F32 = 3,
  U8 = 4,
  I8 = 5,
  F8_E4M3 = 6,
  I32 = 7,
  I64 = 8,
};

struct TensorEntry {
  std::string name;
  std::string canonical_name;  // Normalized name after 1017/1214 _RENAMES mapping
  std::string shard_file;
  TensorDType dtype = TensorDType::Unknown;
  std::vector<uint64_t> shape;
  uint64_t data_offset_begin = 0;  // Relative to tensor data section start
  uint64_t data_offset_end = 0;
  uint64_t file_data_base = 0;     // 8 + header_len in safetensors file

  uint64_t num_bytes() const noexcept {
    return (data_offset_end >= data_offset_begin) ? (data_offset_end - data_offset_begin) : 0;
  }
  uint64_t abs_file_offset() const noexcept {
    return file_data_base + data_offset_begin;
  }
};

struct CheckpointManifest {
  std::string model_dir;
  std::string detected_version;    // "1214", "1017", or "custom"
  uint32_t expected_shard_count = 0;
  uint32_t found_shard_count = 0;
  uint64_t total_weight_bytes = 0;
  bool has_engram_shards = false;
  bool has_dspark_mtp = false;
  bool mixed_version_detected = false;
  std::string validation_error;
  std::unordered_map<std::string, TensorEntry> tensors;
  std::vector<std::string> shard_files;
};

// Translates raw DeepSeek-V4.1 checkpoint tensor names (1017 or 1214) into canonical
// engine names matching src/exo/worker/engines/mlx/models/deepseek_v41/model.py.
std::string canonicalize_v41_tensor_name(const std::string& raw_name);

// Parses a single safetensors binary header without reading tensor payloads.
bool parse_safetensors_header(
    const std::string& file_path,
    std::vector<TensorEntry>& out_entries,
    std::string& err_out);

// Scans a DeepSeek-V4.1 checkpoint directory (index.json + all shards), verifies
// shard completeness, prevents accidental 1017/1214 mixing, and builds tensor map.
bool load_checkpoint_manifest(
    const std::string& model_dir,
    CheckpointManifest& out_manifest);

// Reads a contiguous byte slice from a safetensors tensor via pread (zero heap bounce).
bool read_tensor_slice(
    const TensorEntry& entry,
    uint64_t byte_offset,
    void* dst,
    uint64_t byte_len,
    std::string& err_out);

}  // namespace weights
}  // namespace dsv41
