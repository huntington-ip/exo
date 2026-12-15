#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsv41 {

// ============================================================================
// Pure C++20 Zero-Dependency DeepSeek-V4.1 Tokenizer & Streaming Detokenizer
// Loads HuggingFace tokenizer.json vocab directly, or runs deterministic
// byte-level fallback in synthetic benchmark/test mode.
// ============================================================================

class Tokenizer {
 public:
  Tokenizer();

  // Load vocab & special tokens from `<model_dir>/tokenizer.json` (returns false if absent -> byte fallback)
  bool load_from_model_dir(const std::string& model_dir);

  // Encode text into token IDs (clamped to vocab_limit if > 0)
  std::vector<int32_t> encode(const std::string& text, uint32_t vocab_limit = 0) const;

  // Format DeepSeek-V4.1 chat prompt from (role, content) pairs
  std::string apply_chat_template(
      const std::vector<std::pair<std::string, std::string>>& messages) const;

  // Decode a single token ID into UTF-8 piece for SSE streaming
  std::string decode_token(int32_t token_id) const;

  // Decode a sequence of token IDs
  std::string decode(const std::vector<int32_t>& token_ids) const;

  const std::vector<int32_t>& eos_tokens() const noexcept { return eos_tokens_; }
  bool is_loaded_from_json() const noexcept { return loaded_json_; }
  size_t vocab_size() const noexcept { return id_to_piece_.size(); }
  size_t merge_count() const noexcept { return merge_rank_.size(); }

 private:
  bool loaded_json_ = false;
  bool has_deepseek_specials_ = false;
  std::unordered_map<std::string, int32_t> piece_to_id_;
  std::unordered_map<std::string, int32_t> special_to_id_;
  std::unordered_map<std::string, uint32_t> merge_rank_;
  std::vector<std::string> id_to_piece_;
  std::vector<int32_t> eos_tokens_;
  size_t max_piece_len_ = 1;
};

}  // namespace dsv41
