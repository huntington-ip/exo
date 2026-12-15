#include "dsv41_http_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace dsv41 {

namespace {

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  return out;
}

bool send_all(int fd, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  size_t sent = 0;
  while (sent < len) {
    const ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

#if !defined(MSG_NOSIGNAL)
#define MSG_NOSIGNAL 0
#endif

// Lightweight zero-copy JSON field extractors for OpenAI chat/completions payloads
bool extract_json_bool(const std::string& body, const std::string& key, bool def_val) {
  const std::string pat = "\"" + key + "\"";
  size_t pos = body.find(pat);
  if (pos == std::string::npos) return def_val;
  pos = body.find(':', pos + pat.size());
  if (pos == std::string::npos) return def_val;
  ++pos;
  while (pos < body.size() && std::isspace(static_cast<unsigned char>(body[pos]))) ++pos;
  if (body.compare(pos, 4, "true") == 0) return true;
  if (body.compare(pos, 5, "false") == 0) return false;
  return def_val;
}

double extract_json_number(const std::string& body, const std::string& key, double def_val) {
  const std::string pat = "\"" + key + "\"";
  size_t pos = body.find(pat);
  if (pos == std::string::npos) return def_val;
  pos = body.find(':', pos + pat.size());
  if (pos == std::string::npos) return def_val;
  ++pos;
  while (pos < body.size() && std::isspace(static_cast<unsigned char>(body[pos]))) ++pos;
  char* endp = nullptr;
  const double v = std::strtod(body.c_str() + pos, &endp);
  return (endp != body.c_str() + pos) ? v : def_val;
}

std::string extract_json_string_at(const std::string& s, size_t& pos) {
  while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
  if (pos >= s.size() || s[pos] != '"') return "";
  ++pos;
  std::string out;
  while (pos < s.size() && s[pos] != '"') {
    if (s[pos] == '\\' && pos + 1 < s.size()) {
      ++pos;
      switch (s[pos]) {
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        default: out.push_back(s[pos]); break;
      }
      ++pos;
    } else {
      out.push_back(s[pos++]);
    }
  }
  if (pos < s.size() && s[pos] == '"') ++pos;
  return out;
}

std::string extract_json_string(const std::string& body, const std::string& key, const std::string& def_val) {
  const std::string pat = "\"" + key + "\"";
  size_t pos = body.find(pat);
  if (pos == std::string::npos) return def_val;
  pos = body.find(':', pos + pat.size());
  if (pos == std::string::npos) return def_val;
  ++pos;
  const std::string v = extract_json_string_at(body, pos);
  return v.empty() ? def_val : v;
}

std::vector<std::pair<std::string, std::string>> extract_chat_messages(const std::string& body) {
  std::vector<std::pair<std::string, std::string>> msgs;
  size_t pos = body.find("\"messages\"");
  if (pos == std::string::npos) return msgs;
  pos = body.find('[', pos);
  if (pos == std::string::npos) return msgs;

  while (pos < body.size()) {
    size_t obj_start = body.find('{', pos);
    if (obj_start == std::string::npos) break;
    // Track balanced braces for this message object
    int depth = 0;
    bool in_str = false;
    size_t obj_end = obj_start;
    for (; obj_end < body.size(); ++obj_end) {
      if (body[obj_end] == '"' && (obj_end == 0 || body[obj_end - 1] != '\\')) in_str = !in_str;
      if (!in_str) {
        if (body[obj_end] == '{') ++depth;
        else if (body[obj_end] == '}') {
          if (--depth == 0) break;
        }
      }
    }
    if (obj_end >= body.size()) break;
    const std::string obj = body.substr(obj_start, obj_end - obj_start + 1);
    const std::string role = extract_json_string(obj, "role", "user");
    const std::string content = extract_json_string(obj, "content", "");
    msgs.emplace_back(role, content);
    pos = obj_end + 1;
    // Stop at closing ']' of messages array
    while (pos < body.size() && std::isspace(static_cast<unsigned char>(body[pos]))) ++pos;
    if (pos < body.size() && body[pos] == ']') break;
  }
  return msgs;
}

const char* finish_reason_str(uint8_t fin) {
  switch (fin) {
    case 1: return "stop";
    case 2: return "length";
    case 3: return "cancelled";
    default: return "stop";
  }
}

}  // namespace

NativeHttpServer::NativeHttpServer(
    dsv41_engine_t* engine,
    std::shared_ptr<Tokenizer> tokenizer,
    HttpServerConfig cfg)
    : engine_(engine), tokenizer_(std::move(tokenizer)), cfg_(std::move(cfg)) {}

NativeHttpServer::~NativeHttpServer() { stop(); }

bool NativeHttpServer::start(std::string& err_out) {
  if (running_.load()) return true;

  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    err_out = "socket() failed";
    return false;
  }

  int opt = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg_.port);
  if (cfg_.host == "0.0.0.0" || cfg_.host.empty()) {
    addr.sin_addr.s_addr = INADDR_ANY;
  } else {
    ::inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr);
  }

  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    err_out = "bind() failed on port " + std::to_string(cfg_.port);
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }

  sockaddr_in bound{};
  socklen_t blen = sizeof(bound);
  if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
    bound_port_ = ntohs(bound.sin_port);
  } else {
    bound_port_ = cfg_.port;
  }

  if (::listen(listen_fd_, 64) < 0) {
    err_out = "listen() failed";
    ::close(listen_fd_);
    listen_fd_ = -1;
    return false;
  }

  running_.store(true, std::memory_order_release);
  batch_thread_ = std::thread([this]() { engine_batch_loop(); });
  accept_thread_ = std::thread([this]() { accept_loop(); });
  return true;
}

void NativeHttpServer::stop() {
  if (!running_.exchange(false, std::memory_order_acq_rel)) return;
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  pending_cv_.notify_all();
  if (accept_thread_.joinable()) accept_thread_.join();
  if (batch_thread_.joinable()) batch_thread_.join();
}

void NativeHttpServer::accept_loop() {
  while (running_.load(std::memory_order_acquire)) {
    sockaddr_in cli{};
    socklen_t clen = sizeof(cli);
    const int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
    if (cfd < 0) {
      if (!running_.load(std::memory_order_acquire)) break;
      continue;
    }
    int one = 1;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#if defined(SO_NOSIGPIPE)
    ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    std::thread([this, cfd]() { handle_client(cfd); }).detach();
  }
}

void NativeHttpServer::engine_batch_loop() {
  std::vector<dsv41_emitted_token_t> emitted(64);
  while (running_.load(std::memory_order_acquire)) {
    {
      std::unique_lock<std::mutex> lk(pending_mtx_);
      if (pending_.empty()) {
        pending_cv_.wait_for(lk, std::chrono::milliseconds(5), [this]() {
          return !pending_.empty() || !running_.load(std::memory_order_acquire);
        });
        if (!running_.load(std::memory_order_acquire)) break;
        if (pending_.empty()) continue;
      }
    }

    const int32_t n = dsv41_step_batch(engine_, emitted.data(), static_cast<uint32_t>(emitted.size()));
    if (n <= 0) {
      std::this_thread::yield();
      continue;
    }

    // Fan out emitted tokens to their respective concurrent user HTTP/SSE streams!
    std::lock_guard<std::mutex> lk(pending_mtx_);
    for (int32_t i = 0; i < n; ++i) {
      const auto& tok = emitted[static_cast<size_t>(i)];
      auto it = pending_.find(tok.request_id);
      if (it == pending_.end()) continue;
      auto req = it->second;
      {
        std::lock_guard<std::mutex> rlk(req->mtx);
        req->queue.push_back(tok);
        if (tok.is_finished != 0) {
          req->finished = true;
          req->finish_reason = tok.is_finished;
        }
      }
      req->cv.notify_one();
      if (tok.is_finished != 0) {
        pending_.erase(it);
      }
    }
  }
}

void NativeHttpServer::send_json(int fd, int status, const std::string& body) {
  const char* reason = (status == 200) ? "OK" : ((status == 404) ? "Not Found" : "Bad Request");
  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << " " << reason << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Access-Control-Allow-Origin: *\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n";
  const std::string h = hdr.str();
  send_all(fd, h.data(), h.size());
  send_all(fd, body.data(), body.size());
}

void NativeHttpServer::handle_client(int cfd) {
  // Read HTTP headers + Content-Length body
  std::string raw;
  raw.reserve(4096);
  char buf[4096];
  size_t hdr_end = std::string::npos;
  size_t content_len = 0;

  while (raw.size() < 2 * 1024 * 1024) {
    const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
    if (hdr_end == std::string::npos) {
      hdr_end = raw.find("\r\n\r\n");
      if (hdr_end != std::string::npos) {
        // Parse Content-Length (case-insensitive)
        std::string lower_hdr = raw.substr(0, hdr_end);
        std::transform(lower_hdr.begin(), lower_hdr.end(), lower_hdr.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        size_t cl = lower_hdr.find("content-length:");
        if (cl != std::string::npos) {
          content_len = static_cast<size_t>(std::strtoull(lower_hdr.c_str() + cl + 15, nullptr, 10));
        }
      }
    }
    if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_len) break;
  }

  if (hdr_end == std::string::npos) {
    ::close(cfd);
    return;
  }

  const size_t line_end = raw.find("\r\n");
  const std::string req_line = raw.substr(0, line_end);
  std::istringstream ls(req_line);
  std::string method, raw_path;
  ls >> method >> raw_path;
  std::string path = raw_path;
  std::string query;
  const size_t qpos = raw_path.find('?');
  if (qpos != std::string::npos) {
    path = raw_path.substr(0, qpos);
    query = raw_path.substr(qpos + 1);
  }
  const std::string body = raw.substr(hdr_end + 4, content_len);

  if (method == "OPTIONS") {
    const std::string resp =
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Connection: close\r\n\r\n";
    send_all(cfd, resp.data(), resp.size());
  } else if (method == "GET" && (path == "/health" || path == "/")) {
    send_json(cfd, 200, std::string("{\"status\":\"ok\",\"backend\":\"") + dsv41_backend_name() + "\"}");
  } else if (method == "GET" && path == "/v1/models") {
    std::ostringstream js;
    js << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(cfg_.model_id)
       << "\",\"object\":\"model\",\"owned_by\":\"huntington-ip\"}]}";
    send_json(cfd, 200, js.str());
  } else if (method == "GET" && path == "/v1/stats") {
    dsv41_engine_stats_t st{};
    dsv41_engine_get_stats(engine_, &st);
    std::ostringstream js;
    js << std::fixed << std::setprecision(2)
       << "{\"backend\":\"" << dsv41_backend_name() << "\","
       << "\"total_steps\":" << st.total_steps << ","
       << "\"total_tokens_emitted\":" << st.total_tokens_emitted << ","
       << "\"total_draft_tokens\":" << st.total_draft_tokens << ","
       << "\"total_accepted_tokens\":" << st.total_accepted_tokens << ","
       << "\"pld_accepted_tokens\":" << st.pld_accepted_tokens << ","
       << "\"dspark_accepted_tokens\":" << st.dspark_accepted_tokens << ","
       << "\"mean_step_ms\":" << st.mean_step_ms << ","
       << "\"mean_gpu_ms\":" << st.mean_gpu_ms << ","
       << "\"mean_rdma_ms\":" << st.mean_rdma_ms << ","
       << "\"mean_collective_us\":" << st.mean_collective_us << ","
       << "\"aggregate_tps\":" << st.aggregate_tps << ","
       << "\"per_user_tps\":" << st.per_user_tps << ","
       << "\"active_slots\":" << st.active_slots << ","
       << "\"gpu_cores\":" << st.gpu_cores << ","
       << "\"overlap_enabled\":" << (st.overlap_enabled ? "true" : "false") << "}";
    send_json(cfd, 200, js.str());
  } else if ((method == "GET" || method == "POST") && path == "/v1/benchmark") {
    uint32_t iters = 16u;
    const size_t ip = query.find("iters=");
    if (ip != std::string::npos) {
      const unsigned long v = std::strtoul(query.c_str() + ip + 6, nullptr, 10);
      if (v >= 1 && v <= 512) iters = static_cast<uint32_t>(v);
    }
    dsv41_ceiling_bench_result_t br{};
    dsv41_run_ceiling_bench(engine_, iters, &br);
    std::ostringstream js;
    js << std::fixed << std::setprecision(2)
       << "{\"backend\":\"" << dsv41_backend_name() << "\","
       << "\"rdma_10kb_us\":" << br.rdma_10kb_us << ","
       << "\"rdma_50kb_us\":" << br.rdma_50kb_us << ","
       << "\"rdma_200kb_us\":" << br.rdma_200kb_us << ","
       << "\"event_handoff_us\":" << br.event_handoff_us << ","
       << "\"uma_atomic_us\":" << br.uma_atomic_us << ","
       << "\"overlap_gain_pct\":" << br.overlap_gain_pct << ","
       << "\"b1_plain_tps\":" << br.b1_plain_tps << ","
       << "\"b1_dspark_tps\":" << br.b1_dspark_tps << ","
       << "\"b4_per_user_tps\":" << br.b4_per_user_tps << ","
       << "\"b4_aggregate_tps\":" << br.b4_aggregate_tps << "}";
    send_json(cfd, 200, js.str());
  } else if (method == "GET" && path == "/state") {
    dsv41_engine_stats_t st{};
    dsv41_engine_get_stats(engine_, &st);
    std::ostringstream js;
    js << std::fixed << std::setprecision(2)
       << "{\"engine\":\"dsv41-megakernel\",\"backend\":\"" << dsv41_backend_name() << "\","
       << "\"model_id\":\"" << json_escape(cfg_.model_id) << "\","
       << "\"active_slots\":" << st.active_slots << ","
       << "\"max_batch_slots\":" << cfg_.max_batch_slots << ","
       << "\"aggregate_tps\":" << st.aggregate_tps << ","
       << "\"per_user_tps\":" << st.per_user_tps << ","
       << "\"gpu_cores\":" << st.gpu_cores << ","
       << "\"overlap_enabled\":" << (st.overlap_enabled ? "true" : "false") << "}";
    send_json(cfd, 200, js.str());
  } else if (method == "POST" && path == "/v1/chat/completions") {
    handle_chat_completions(cfd, body, false);
  } else if (method == "POST" && path == "/v1/completions") {
    handle_chat_completions(cfd, body, true);
  } else {
    send_json(cfd, 404, "{\"error\":\"not_found\"}");
  }

  ::close(cfd);
}

void NativeHttpServer::handle_chat_completions(
    int fd,
    const std::string& body,
    bool is_legacy_completion) {
  const bool stream = extract_json_bool(body, "stream", false);
  const std::string req_model = extract_json_string(body, "model", cfg_.model_id);
  const uint32_t max_tokens = static_cast<uint32_t>(
      std::clamp(extract_json_number(body, "max_tokens", 256.0), 1.0, 32768.0));
  const float temp = static_cast<float>(extract_json_number(body, "temperature", 0.0));
  const float top_p = static_cast<float>(extract_json_number(body, "top_p", 1.0));

  std::string prompt_text;
  if (is_legacy_completion) {
    prompt_text = extract_json_string(body, "prompt", "Hello");
  } else {
    auto msgs = extract_chat_messages(body);
    if (msgs.empty()) {
      prompt_text = extract_json_string(body, "prompt", "Hello");
    } else {
      prompt_text = tokenizer_->apply_chat_template(msgs);
    }
  }

  auto prompt_ids = tokenizer_->encode(prompt_text);
  if (prompt_ids.empty()) prompt_ids.push_back(2);

  const uint64_t req_id = next_req_id_.fetch_add(1, std::memory_order_relaxed);
  auto pending = std::make_shared<PendingRequest>();
  pending->request_id = req_id;
  pending->stream = stream;
  pending->client_fd = fd;
  pending->model_id = req_model;
  pending->prompt_tokens = static_cast<uint32_t>(prompt_ids.size());

  // Wait for an available continuous-batching slot (B = 1..8)
  dsv41_slot_request_t sreq{};
  sreq.request_id = req_id;
  sreq.prompt_tokens = prompt_ids.data();
  sreq.prompt_len = static_cast<uint32_t>(prompt_ids.size());
  sreq.max_new_tokens = max_tokens;
  sreq.temperature = temp;
  sreq.top_p = top_p;
  sreq.seed = 42ULL + req_id;
  sreq.eos_tokens = tokenizer_->eos_tokens().data();
  sreq.eos_count = static_cast<uint32_t>(tokenizer_->eos_tokens().size());

  {
    std::lock_guard<std::mutex> lk(pending_mtx_);
    pending_[req_id] = pending;
  }

  int32_t slot = -11;
  while (running_.load(std::memory_order_acquire)) {
    slot = dsv41_slot_submit(engine_, &sreq);
    if (slot >= 0) break;
    std::this_thread::sleep_for(std::chrono::microseconds(250));
  }
  if (slot < 0) {
    std::lock_guard<std::mutex> lk(pending_mtx_);
    pending_.erase(req_id);
    send_json(fd, 503, "{\"error\":\"server_stopping\"}");
    return;
  }
  pending_cv_.notify_one();

  const std::string cid = "chatcmpl-dsv41-" + std::to_string(req_id);
  const auto t_start = std::chrono::steady_clock::now();

  if (stream) {
    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    if (!send_all(fd, hdr.data(), hdr.size())) {
      dsv41_slot_cancel(engine_, req_id);
      return;
    }

    uint32_t emitted_cnt = 0;
    for (;;) {
      std::vector<dsv41_emitted_token_t> batch;
      bool done = false;
      uint8_t fin_code = 0;
      {
        std::unique_lock<std::mutex> lk(pending->mtx);
        pending->cv.wait(lk, [&]() { return !pending->queue.empty() || pending->finished || !running_.load(); });
        batch.swap(pending->queue);
        done = pending->finished || !running_.load();
        fin_code = pending->finish_reason;
      }

      for (const auto& t : batch) {
        ++emitted_cnt;
        const std::string piece = tokenizer_->decode_token(t.token_id);
        std::ostringstream chunk;
        chunk << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\","
              << "\"model\":\"" << json_escape(req_model) << "\","
              << "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" << json_escape(piece)
              << "\"},\"finish_reason\":null}]}\n\n";
        const std::string s = chunk.str();
        if (!send_all(fd, s.data(), s.size())) {
          dsv41_slot_cancel(engine_, req_id);
          return;
        }
      }

      if (done) {
        std::ostringstream end_chunk;
        end_chunk << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\","
                  << "\"model\":\"" << json_escape(req_model) << "\","
                  << "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                  << finish_reason_str(fin_code) << "\"}],"
                  << "\"usage\":{\"prompt_tokens\":" << pending->prompt_tokens
                  << ",\"completion_tokens\":" << emitted_cnt
                  << ",\"total_tokens\":" << (pending->prompt_tokens + emitted_cnt) << "}}\n\n"
                  << "data: [DONE]\n\n";
        const std::string es = end_chunk.str();
        send_all(fd, es.data(), es.size());
        return;
      }
    }
  } else {
    // Non-streaming: collect all tokens emitted for this slot
    std::vector<int32_t> out_ids;
    uint8_t fin_code = 0;
    for (;;) {
      std::vector<dsv41_emitted_token_t> batch;
      bool done = false;
      {
        std::unique_lock<std::mutex> lk(pending->mtx);
        pending->cv.wait(lk, [&]() { return !pending->queue.empty() || pending->finished || !running_.load(); });
        batch.swap(pending->queue);
        done = pending->finished || !running_.load();
        fin_code = pending->finish_reason;
      }
      for (const auto& t : batch) out_ids.push_back(t.token_id);
      if (done) break;
    }

    const double elapsed_s = std::max(
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(), 1e-6);
    const std::string text = tokenizer_->decode(out_ids);
    std::ostringstream js;
    js << std::fixed << std::setprecision(2)
       << "{\"id\":\"" << cid << "\",\"object\":\""
       << (is_legacy_completion ? "text_completion" : "chat.completion") << "\","
       << "\"model\":\"" << json_escape(req_model) << "\","
       << "\"choices\":[{\"index\":0,"
       << (is_legacy_completion ? "\"text\":\"" : "\"message\":{\"role\":\"assistant\",\"content\":\"")
       << json_escape(text) << (is_legacy_completion ? "\"" : "\"}")
       << ",\"finish_reason\":\"" << finish_reason_str(fin_code) << "\"}],"
       << "\"usage\":{\"prompt_tokens\":" << pending->prompt_tokens
       << ",\"completion_tokens\":" << out_ids.size()
       << ",\"total_tokens\":" << (pending->prompt_tokens + out_ids.size()) << "},"
       << "\"timings\":{\"tps\":" << (double(out_ids.size()) / elapsed_s)
       << ",\"elapsed_ms\":" << (elapsed_s * 1000.0) << "}}";
    send_json(fd, 200, js.str());
  }
}

}  // namespace dsv41
