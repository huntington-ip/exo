// JACCL-Fast v3 — Config, zero-dependency device JSON parser, and init()
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include "jaccl/jaccl.h"
#include "jaccl/mesh.h"
#include "jaccl/rdma.h"
#include "jaccl/ring.h"

namespace jaccl {

namespace {

class DeviceMatrixJsonParser {
 public:
  explicit DeviceMatrixJsonParser(std::string src) : s_(std::move(src)), pos_(0) {}

  std::vector<std::vector<std::vector<std::string>>> parse() {
    skip_ws();
    expect('[');
    std::vector<std::vector<std::vector<std::string>>> matrix;
    skip_ws();
    if (peek() != ']') {
      while (true) {
        matrix.push_back(parse_row());
        skip_ws();
        if (peek() == ',') {
          pos_++;
          skip_ws();
          continue;
        }
        break;
      }
    }
    expect(']');
    skip_ws();
    return matrix;
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
      pos_++;
    }
  }

  char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }

  void expect(char c) {
    skip_ws();
    if (peek() != c) {
      std::ostringstream msg;
      msg << "[jaccl-fast] JSON parse error at offset " << pos_ << ": expected '" << c << "'";
      throw std::runtime_error(msg.str());
    }
    pos_++;
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (pos_ >= s_.size()) throw std::runtime_error("[jaccl-fast] Unterminated escape in JSON");
        char esc = s_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(esc); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("[jaccl-fast] Unterminated JSON string");
  }

  void parse_null() {
    if (s_.compare(pos_, 4, "null") != 0) {
      throw std::runtime_error("[jaccl-fast] Invalid token in devices JSON");
    }
    pos_ += 4;
  }

  std::vector<std::string> parse_cell() {
    skip_ws();
    char c = peek();
    if (c == 'n') {
      parse_null();
      return {};
    }
    if (c == '"') {
      std::string v = parse_string();
      if (v.empty()) return {};
      return {std::move(v)};
    }
    if (c == '[') {
      expect('[');
      std::vector<std::string> devs;
      skip_ws();
      if (peek() != ']') {
        while (true) {
          skip_ws();
          if (peek() == 'n') {
            parse_null();
          } else {
            std::string v = parse_string();
            if (!v.empty()) devs.push_back(std::move(v));
          }
          skip_ws();
          if (peek() == ',') { pos_++; continue; }
          break;
        }
      }
      expect(']');
      return devs;
    }
    throw std::runtime_error("[jaccl-fast] Unexpected JSON value in device cell");
  }

  std::vector<std::vector<std::string>> parse_row() {
    expect('[');
    std::vector<std::vector<std::string>> row;
    skip_ws();
    if (peek() != ']') {
      while (true) {
        row.push_back(parse_cell());
        skip_ws();
        if (peek() == ',') { pos_++; continue; }
        break;
      }
    }
    expect(']');
    return row;
  }

  std::string s_;
  size_t pos_;
};

} // namespace

Config::Config() : rank_(-1), size_(-1), prefer_ring_(false) {}

Config& Config::set_rank(const char* rank_str) {
  if (rank_str != nullptr) rank_ = std::atoi(rank_str);
  return *this;
}

Config& Config::set_rank(int rank) {
  rank_ = rank;
  return *this;
}

Config& Config::set_coordinator(const char* coordinator) {
  if (coordinator != nullptr) coordinator_ = coordinator;
  return *this;
}

Config& Config::set_coordinator(std::string coordinator) {
  coordinator_ = std::move(coordinator);
  return *this;
}

Config& Config::set_devices_from_file(const char* dev_file) {
  if (dev_file == nullptr) return *this;
  std::ifstream f(dev_file);
  if (!f.is_open()) {
    std::ostringstream msg;
    msg << "[jaccl-fast] Could not open device file: " << dev_file;
    throw std::runtime_error(msg.str());
  }
  std::ostringstream ss;
  ss << f.rdbuf();
  DeviceMatrixJsonParser parser(ss.str());
  return set_devices(parser.parse());
}

Config& Config::set_devices(
    std::vector<std::vector<std::vector<std::string>>> devices) {
  devices_ = std::move(devices);
  size_ = static_cast<int>(devices_.size());
  return *this;
}

Config& Config::prefer_ring(bool prefer) {
  prefer_ring_ = prefer;
  return *this;
}

Config& Config::set_all_gather(AllGatherFn agf) {
  all_gather_fn_ = std::move(agf);
  return *this;
}

Config& Config::set_all_gather_factory(
    std::function<AllGatherFn(int, int)> factory) {
  all_gather_factory_ = std::move(factory);
  return *this;
}

bool Config::is_valid_mesh() const {
  if (rank_ < 0 || size_ <= 0 || rank_ >= size_) return false;
  if (static_cast<int>(devices_.size()) != size_) return false;
  for (int i = 0; i < size_; ++i) {
    if (static_cast<int>(devices_[i].size()) != size_) return false;
    for (int j = 0; j < size_; ++j) {
      if (i == j && !devices_[i][j].empty()) return false;
      if (i != j && devices_[i][j].empty()) return false;
    }
  }
  return true;
}

bool Config::is_valid_ring() const {
  if (rank_ < 0 || size_ < 2 || rank_ >= size_) return false;
  if (static_cast<int>(devices_.size()) != size_) return false;
  for (int i = 0; i < size_; ++i) {
    if (static_cast<int>(devices_[i].size()) != size_) return false;
    int left = (i + size_ - 1) % size_;
    int right = (i + 1) % size_;
    if (devices_[i][left].empty() || devices_[i][right].empty()) return false;
    if (devices_[i][left].size() != devices_[i][right].size()) return false;
  }
  return true;
}

bool Config::is_valid() const {
  if (!all_gather_fn_ && !all_gather_factory_ && coordinator_.empty()) return false;
  return is_valid_mesh() || is_valid_ring();
}

std::vector<std::vector<std::string>> Config::get_mesh_connectivity() const {
  std::vector<std::vector<std::string>> result(size_, std::vector<std::string>(size_));
  for (int i = 0; i < size_; ++i) {
    for (int j = 0; j < size_; ++j) {
      if (!devices_[i][j].empty()) result[i][j] = devices_[i][j][0];
    }
  }
  return result;
}

std::pair<std::vector<std::string>, std::vector<std::string>>
Config::get_ring_connectivity() const {
  int left = (rank_ + size_ - 1) % size_;
  int right = (rank_ + 1) % size_;
  return {devices_[rank_][left], devices_[rank_][right]};
}

SideChannel Config::get_side_channel() const {
  if (all_gather_fn_) return SideChannel(rank_, size_, all_gather_fn_);
  if (all_gather_factory_) return SideChannel(rank_, size_, all_gather_factory_(rank_, size_));
  auto tcp = std::make_shared<TCPAllGather>(rank_, size_, coordinator_.c_str());
  return SideChannel(
      rank_,
      size_,
      [tcp](const char* src, char* dst, size_t n_bytes) { (*tcp)(src, dst, n_bytes); });
}

static const char* first_env(const char* a, const char* b, const char* c = nullptr) {
  const char* v = std::getenv(a);
  if (v && v[0] != '\0') return v;
  v = std::getenv(b);
  if (v && v[0] != '\0') return v;
  if (c) {
    v = std::getenv(c);
    if (v && v[0] != '\0') return v;
  }
  return nullptr;
}

Config Config::from_env() {
  Config cfg;
  cfg.set_rank(first_env("JACCL_RANK", "MLX_RANK"));
  cfg.set_coordinator(first_env("JACCL_COORDINATOR", "MLX_JACCL_COORDINATOR", "MLX_IBV_COORDINATOR"));
  const char* dev_file = first_env("JACCL_IBV_DEVICES", "MLX_IBV_DEVICES");
  if (dev_file != nullptr && dev_file[0] != '\0') {
    cfg.set_devices_from_file(dev_file);
  }
  const char* ring_env = first_env("JACCL_RING", "MLX_JACCL_RING");
  if (ring_env != nullptr && std::atoi(ring_env) != 0) {
    cfg.prefer_ring(true);
  }
  return cfg;
}

bool is_available() {
  if (!ibv().is_available()) return false;
  int num_devices = 0;
  ibv_device** devices = ibv().get_device_list(&num_devices);
  bool available = (devices != nullptr && num_devices > 0);
  if (devices != nullptr) ibv().free_device_list(devices);
  return available;
}

std::shared_ptr<Group> init(const Config& cfg, bool strict) {
  if (!is_available()) {
    if (strict) throw std::runtime_error("[jaccl-fast] RDMA is not available on this host");
    return nullptr;
  }
  if (!cfg.is_valid()) {
    if (strict) throw std::runtime_error("[jaccl-fast] Invalid JACCL configuration");
    return nullptr;
  }

  auto side_channel = cfg.get_side_channel();
  const bool use_ring =
      (cfg.get_prefer_ring() && cfg.is_valid_ring()) || !cfg.is_valid_mesh();

  if (use_ring) {
    auto [left_devs, right_devs] = cfg.get_ring_connectivity();
    return std::make_shared<RingGroup>(
        cfg.get_rank(),
        cfg.get_size(),
        create_connections(left_devs),
        create_connections(right_devs),
        std::move(side_channel));
  }

  auto mesh = cfg.get_mesh_connectivity();
  return std::make_shared<MeshGroup>(
      cfg.get_rank(),
      cfg.get_size(),
      create_connections(mesh[cfg.get_rank()]),
      std::move(side_channel));
}

std::shared_ptr<Group> init(bool strict) {
  return init(Config::from_env(), strict);
}

std::shared_ptr<Group> init(
    bool strict,
    std::function<AllGatherFn(int, int)> factory) {
  Config cfg = Config::from_env();
  cfg.set_all_gather_factory(std::move(factory));
  return init(cfg, strict);
}

} // namespace jaccl
