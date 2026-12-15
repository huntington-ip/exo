#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "dsv41_c_api.h"
#include "dsv41_tokenizer.hpp"

namespace dsv41 {

// ============================================================================
// Pure C++20 Zero-Python OpenAI-Compatible HTTP/1.1 + SSE Streaming Server
// Drives dsv41_engine_t directly with B = 1..8 continuous batching & sub-50us
// server overhead — zero Python GIL, zero FastAPI/Pydantic serialization lag!
// ============================================================================

struct HttpServerConfig {
  std::string host = "0.0.0.0";
  uint16_t port = 52415;           // 0 = bind ephemeral OS port for tests
  std::string model_id = "deepseek-ai/DeepSeek-V4.1-Flash-1214";
  uint32_t max_batch_slots = 4;
};

class NativeHttpServer {
 public:
  NativeHttpServer(
      dsv41_engine_t* engine,
      std::shared_ptr<Tokenizer> tokenizer,
      HttpServerConfig cfg);
  ~NativeHttpServer();

  bool start(std::string& err_out);
  void stop();

  uint16_t bound_port() const noexcept { return bound_port_; }
  bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }

 private:
  struct PendingRequest {
    uint64_t request_id = 0;
    bool stream = false;
    int client_fd = -1;
    std::string model_id;
    uint32_t prompt_tokens = 0;

    std::mutex mtx;
    std::condition_variable cv;
    std::vector<dsv41_emitted_token_t> queue;
    bool finished = false;
    uint8_t finish_reason = 0;
    bool disconnected = false;
  };

  void accept_loop();
  void engine_batch_loop();
  void handle_client(int client_fd);

  void send_json(int fd, int status, const std::string& body);
  void handle_chat_completions(int fd, const std::string& body, bool is_legacy_completion);

  dsv41_engine_t* engine_ = nullptr;
  std::shared_ptr<Tokenizer> tokenizer_;
  HttpServerConfig cfg_;

  int listen_fd_ = -1;
  uint16_t bound_port_ = 0;
  std::atomic<bool> running_{false};
  std::atomic<uint64_t> next_req_id_{1};

  std::thread accept_thread_;
  std::thread batch_thread_;

  std::mutex pending_mtx_;
  std::condition_variable pending_cv_;
  std::unordered_map<uint64_t, std::shared_ptr<PendingRequest>> pending_;
};

}  // namespace dsv41
