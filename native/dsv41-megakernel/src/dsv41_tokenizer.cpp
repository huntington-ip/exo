#include "dsv41_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace fs = std::filesystem;

namespace dsv41 {

namespace {

void skip_ws(const std::string& s, size_t& p) {
  while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
}

void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0x10FFFFu) {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

uint32_t hex4(const std::string& s, size_t p) {
  uint32_t v = 0;
  for (size_t i = 0; i < 4 && p + i < s.size(); ++i) {
    char c = s[p + i];
    v <<= 4;
    if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
    else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
  }
  return v;
}

bool read_json_str(const std::string& s, size_t& p, std::string& out) {
  skip_ws(s, p);
  if (p >= s.size() || s[p] != '"') return false;
  ++p;
  out.clear();
  while (p < s.size() && s[p] != '"') {
    if (s[p] == '\\' && p + 1 < s.size()) {
      ++p;
      switch (s[p]) {
        case 'n': out.push_back('\n'); ++p; break;
        case 'r': out.push_back('\r'); ++p; break;
        case 't': out.push_back('\t'); ++p; break;
        case '"': out.push_back('"'); ++p; break;
        case '\\': out.push_back('\\'); ++p; break;
        case '/': out.push_back('/'); ++p; break;
        case 'u':
          if (p + 4 < s.size()) {
            const uint32_t cp = hex4(s, p + 1);
            append_utf8(out, cp);
            p += 5;
          } else {
            ++p;
          }
          break;
        default: out.push_back(s[p++]); break;
      }
    } else {
      out.push_back(s[p++]);
    }
  }
  if (p >= s.size() || s[p] != '"') return false;
  ++p;
  return true;
}

bool read_json_int(const std::string& s, size_t& p, int32_t& out) {
  skip_ws(s, p);
  bool neg = false;
  if (p < s.size() && s[p] == '-') { neg = true; ++p; }
  if (p >= s.size() || !std::isdigit(static_cast<unsigned char>(s[p]))) return false;
  int64_t v = 0;
  while (p < s.size() && std::isdigit(static_cast<unsigned char>(s[p]))) {
    v = v * 10 + (s[p++] - '0');
  }
  out = static_cast<int32_t>(neg ? -v : v);
  return true;
}

// Standard GPT-2 / DeepSeek byte-level BPE unicode mapping (256 bytes -> printable codepoints)
struct ByteUnicodeTable {
  std::array<std::string, 256> b2u;
  std::unordered_map<std::string, uint8_t> u2b;

  ByteUnicodeTable() {
    std::array<bool, 256> direct{};
    for (int b = 33; b <= 126; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 161; b <= 172; ++b) direct[static_cast<size_t>(b)] = true;
    for (int b = 174; b <= 255; ++b) direct[static_cast<size_t>(b)] = true;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
      const uint32_t cp = direct[static_cast<size_t>(b)] ? static_cast<uint32_t>(b) : extra++;
      std::string u;
      append_utf8(u, cp);
      b2u[static_cast<size_t>(b)] = u;
      u2b[u] = static_cast<uint8_t>(b);
    }
  }
};

const ByteUnicodeTable& byte_table() {
  static const ByteUnicodeTable tbl;
  return tbl;
}

std::string decode_bpe_piece(const std::string& raw) {
  const auto& tbl = byte_table();
  std::string out;
  out.reserve(raw.size());
  size_t i = 0;
  while (i < raw.size()) {
    const unsigned char c = static_cast<unsigned char>(raw[i]);
    size_t clen = 1;
    if ((c & 0xE0u) == 0xC0u) clen = 2;
    else if ((c & 0xF0u) == 0xE0u) clen = 3;
    else if ((c & 0xF8u) == 0xF0u) clen = 4;
    if (i + clen > raw.size()) clen = 1;
    const std::string ch = raw.substr(i, clen);
    auto it = tbl.u2b.find(ch);
    if (it != tbl.u2b.end()) {
      out.push_back(static_cast<char>(it->second));
    } else {
      out.append(ch);
    }
    i += clen;
  }
  return out;
}

}  // namespace

Tokenizer::Tokenizer() {
  id_to_piece_.resize(256);
  for (int i = 0; i < 256; ++i) {
    char c = static_cast<char>(i);
    if (i >= 32 && i < 127) {
      id_to_piece_[static_cast<size_t>(i)] = std::string(1, c);
    } else if (i == '\n') {
      id_to_piece_[static_cast<size_t>(i)] = "\n";
    } else {
      id_to_piece_[static_cast<size_t>(i)] = " ";
    }
  }
  eos_tokens_ = {1};
}

bool Tokenizer::load_from_model_dir(const std::string& model_dir) {
  const fs::path tok_path = fs::path(model_dir) / "tokenizer.json";
  if (!fs::exists(tok_path)) return false;

  std::ifstream f(tok_path, std::ios::binary);
  if (!f.is_open()) return false;
  std::ostringstream ss;
  ss << f.rdbuf();
  const std::string content = ss.str();

  // 1. Parse `"vocab": { ... }`
  size_t pos = content.find("\"vocab\"");
  if (pos == std::string::npos) return false;
  pos = content.find('{', pos);
  if (pos == std::string::npos) return false;
  ++pos;

  std::unordered_map<std::string, int32_t> raw_map;
  int32_t max_id = 0;
  size_t max_len = 1;

  while (pos < content.size()) {
    skip_ws(content, pos);
    if (pos < content.size() && content[pos] == '}') break;
    std::string raw_piece;
    if (!read_json_str(content, pos, raw_piece)) break;
    skip_ws(content, pos);
    if (pos >= content.size() || content[pos] != ':') break;
    ++pos;
    int32_t tid = 0;
    if (!read_json_int(content, pos, tid)) break;

    if (!raw_piece.empty()) {
      raw_map[raw_piece] = tid;
      if (raw_piece.size() > max_len && raw_piece.size() <= 64) max_len = raw_piece.size();
    }
    if (tid > max_id) max_id = tid;
    skip_ws(content, pos);
    if (pos < content.size() && content[pos] == ',') ++pos;
  }

  if (raw_map.empty() || max_id <= 0 || max_id > 500000) return false;

  // 2. Parse `"added_tokens": [ ... ]` for DeepSeek-V4.1 special chat/EOS tokens
  special_to_id_.clear();
  size_t at_pos = content.find("\"added_tokens\"");
  if (at_pos != std::string::npos) {
    size_t arr_start = content.find('[', at_pos);
    size_t arr_end = content.find(']', arr_start == std::string::npos ? at_pos : arr_start);
    if (arr_start != std::string::npos && arr_end != std::string::npos) {
      size_t p = arr_start + 1;
      while (p < arr_end) {
        size_t obj_s = content.find('{', p);
        if (obj_s == std::string::npos || obj_s >= arr_end) break;
        size_t obj_e = content.find('}', obj_s);
        if (obj_e == std::string::npos || obj_e > arr_end) break;
        const std::string obj = content.substr(obj_s, obj_e - obj_s + 1);
        int32_t tid = -1;
        std::string sp_content;
        size_t id_k = obj.find("\"id\"");
        if (id_k != std::string::npos) {
          size_t c = obj.find(':', id_k);
          if (c != std::string::npos) { ++c; read_json_int(obj, c, tid); }
        }
        size_t ct_k = obj.find("\"content\"");
        if (ct_k != std::string::npos) {
          size_t c = obj.find(':', ct_k);
          if (c != std::string::npos) { ++c; read_json_str(obj, c, sp_content); }
        }
        if (tid >= 0 && !sp_content.empty()) {
          special_to_id_[sp_content] = tid;
          raw_map[sp_content] = tid;
          if (tid > max_id) max_id = tid;
        }
        p = obj_e + 1;
      }
    }
  }

  // 3. Parse `"merges": [ "a b", ... ]` (or `[["a","b"], ...]`) for authentic BPE!
  merge_rank_.clear();
  size_t m_pos = content.find("\"merges\"");
  if (m_pos != std::string::npos) {
    size_t ms = content.find('[', m_pos);
    if (ms != std::string::npos) {
      size_t p = ms + 1;
      uint32_t rank = 0;
      while (p < content.size()) {
        skip_ws(content, p);
        if (p >= content.size() || content[p] == ']') break;
        if (content[p] == '"') {
          std::string pair_str;
          if (!read_json_str(content, p, pair_str)) break;
          merge_rank_[pair_str] = rank++;
        } else if (content[p] == '[') {
          ++p;
          std::string a, b;
          if (!read_json_str(content, p, a)) break;
          skip_ws(content, p);
          if (p < content.size() && content[p] == ',') ++p;
          if (!read_json_str(content, p, b)) break;
          skip_ws(content, p);
          if (p < content.size() && content[p] == ']') ++p;
          merge_rank_[a + " " + b] = rank++;
        } else {
          break;
        }
        skip_ws(content, p);
        if (p < content.size() && content[p] == ',') ++p;
      }
    }
  }

  id_to_piece_.assign(static_cast<size_t>(max_id) + 1u, "");
  for (const auto& kv : raw_map) {
    if (kv.second >= 0 && static_cast<size_t>(kv.second) < id_to_piece_.size()) {
      const bool is_special = special_to_id_.count(kv.first) > 0;
      id_to_piece_[static_cast<size_t>(kv.second)] = is_special ? kv.first : decode_bpe_piece(kv.first);
    }
  }
  piece_to_id_ = std::move(raw_map);
  max_piece_len_ = max_len;
  loaded_json_ = true;
  has_deepseek_specials_ = (special_to_id_.count("<｜User｜>") > 0 && special_to_id_.count("<｜Assistant｜>") > 0);

  eos_tokens_ = {1};
  for (const char* eos_name : {"<｜end▁of▁sentence｜>", "<|eos|>", "</s>"}) {
    auto it = piece_to_id_.find(eos_name);
    if (it != piece_to_id_.end() &&
        std::find(eos_tokens_.begin(), eos_tokens_.end(), it->second) == eos_tokens_.end()) {
      eos_tokens_.push_back(it->second);
    }
  }
  return true;
}

std::string Tokenizer::apply_chat_template(
    const std::vector<std::pair<std::string, std::string>>& messages) const {
  std::ostringstream out;
  if (has_deepseek_specials_) {
    out << "<｜begin▁of▁sentence｜>";
    for (const auto& m : messages) {
      if (m.first == "system") {
        out << m.second << "\n";
      } else if (m.first == "user") {
        out << "<｜User｜>" << m.second;
      } else if (m.first == "assistant") {
        out << "<｜Assistant｜>" << m.second << "<｜end▁of▁sentence｜>";
      }
    }
    out << "<｜Assistant｜>";
    return out.str();
  }

  for (const auto& m : messages) {
    if (m.first == "system") {
      out << m.second << "\n\n";
    } else if (m.first == "user") {
      out << "User: " << m.second << "\n";
    } else if (m.first == "assistant") {
      out << "Assistant: " << m.second << "\n";
    }
  }
  out << "Assistant:";
  return out.str();
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, uint32_t vocab_limit) const {
  std::vector<int32_t> ids;
  if (text.empty()) return {2};

  if (!loaded_json_) {
    ids.reserve(text.size());
    for (unsigned char c : text) {
      int32_t tid = static_cast<int32_t>(c);
      if (vocab_limit > 0) tid = tid % static_cast<int32_t>(vocab_limit);
      if (tid == 1) tid = 32;
      ids.push_back(tid);
    }
    return ids;
  }

  auto clamp_id = [&](int32_t tid) -> int32_t {
    return (vocab_limit > 0) ? (tid % static_cast<int32_t>(vocab_limit)) : tid;
  };

  auto encode_plain_chunk = [&](const std::string& chunk) {
    if (chunk.empty()) return;
    const auto& tbl = byte_table();

    if (!merge_rank_.empty()) {
      // Authentic byte-level BPE over mapped byte-unicode symbols!
      std::vector<std::string> syms;
      syms.reserve(chunk.size());
      for (unsigned char c : chunk) syms.push_back(tbl.b2u[c]);

      while (syms.size() > 1) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best_idx = std::string::npos;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
          auto it = merge_rank_.find(syms[i] + " " + syms[i + 1]);
          if (it != merge_rank_.end() && it->second < best_rank) {
            best_rank = it->second;
            best_idx = i;
          }
        }
        if (best_idx == std::string::npos) break;
        const std::string merged = syms[best_idx] + syms[best_idx + 1];
        std::vector<std::string> next;
        next.reserve(syms.size());
        for (size_t i = 0; i < syms.size();) {
          if (i + 1 < syms.size() && syms[i] == syms[best_idx] && syms[i + 1] == syms[best_idx + 1]) {
            next.push_back(merged);
            i += 2;
          } else {
            next.push_back(syms[i++]);
          }
        }
        syms.swap(next);
      }

      for (const auto& sym : syms) {
        auto it = piece_to_id_.find(sym);
        if (it != piece_to_id_.end()) {
          ids.push_back(clamp_id(it->second));
        } else {
          for (unsigned char c : sym) ids.push_back(clamp_id(static_cast<int32_t>(c)));
        }
      }
      return;
    }

    // Fallback when no merges exist: greedy longest-match.
    // Match against raw UTF-8 chunk if the vocab stores literal spaces, or BPE-mapped bytes if it uses Ġ.
    std::string mapped;
    mapped.reserve(chunk.size() * 2u);
    for (unsigned char c : chunk) mapped.append(tbl.b2u[c]);
    const bool vocab_has_g_space = (piece_to_id_.find("\xc4\xa0") != piece_to_id_.end());
    const std::string& target = vocab_has_g_space ? mapped : chunk;
    size_t i = 0;
    while (i < target.size()) {
      const size_t max_l = std::min<size_t>(max_piece_len_, target.size() - i);
      bool matched = false;
      for (size_t len = max_l; len >= 1; --len) {
        auto it = piece_to_id_.find(target.substr(i, len));
        if (it != piece_to_id_.end()) {
          ids.push_back(clamp_id(it->second));
          i += len;
          matched = true;
          break;
        }
      }
      if (!matched) {
        ids.push_back(clamp_id(static_cast<unsigned char>(target[i])));
        ++i;
      }
    }
  };

  // Split around special tokens first so `<｜User｜>` etc. encode atomically!
  size_t pos = 0;
  while (pos < text.size()) {
    size_t best_pos = std::string::npos;
    std::string best_sp;
    int32_t best_id = -1;
    for (const auto& sp : special_to_id_) {
      size_t f = text.find(sp.first, pos);
      if (f != std::string::npos && (f < best_pos || (f == best_pos && sp.first.size() > best_sp.size()))) {
        best_pos = f;
        best_sp = sp.first;
        best_id = sp.second;
      }
    }
    if (best_pos == std::string::npos) {
      encode_plain_chunk(text.substr(pos));
      break;
    }
    if (best_pos > pos) {
      encode_plain_chunk(text.substr(pos, best_pos - pos));
    }
    ids.push_back(clamp_id(best_id));
    pos = best_pos + best_sp.size();
  }
  return ids;
}

std::string Tokenizer::decode_token(int32_t token_id) const {
  if (token_id < 0) return "";
  const size_t idx = static_cast<size_t>(token_id);
  if (idx < id_to_piece_.size() && !id_to_piece_[idx].empty()) {
    return id_to_piece_[idx];
  }
  const char c = static_cast<char>(32 + (idx % 94));
  return std::string(1, c);
}

std::string Tokenizer::decode(const std::vector<int32_t>& token_ids) const {
  std::string out;
  out.reserve(token_ids.size() * 4u);
  for (int32_t tid : token_ids) {
    out.append(decode_token(tid));
  }
  return out;
}

}  // namespace dsv41
