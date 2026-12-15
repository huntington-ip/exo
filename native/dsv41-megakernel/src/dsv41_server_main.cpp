#include "dsv41_c_api.h"
#include "dsv41_http_server.hpp"
#include "dsv41_tokenizer.hpp"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>

namespace {
std::atomic<bool> g_stop{false};
dsv41_engine_t* g_engine = nullptr;

void on_sig(int) {
  g_stop.store(true, std::memory_order_release);
  if (g_engine) dsv41_engine_request_shutdown(g_engine);
}
}  // namespace

int main(int argc, char** argv) {
  dsv41_engine_options_t opts{};
  opts.abi_version = DSV41_ABI_VERSION;
  opts.rank = 0;
  opts.world_size = 1;
  opts.max_seq_len = 8192;
  opts.max_batch_slots = 4;
  opts.sync_mode = DSV41_SYNC_OVERLAP_DUAL_SLICE;
  opts.enable_dspark = 1;
  opts.enable_pld = 1;
  opts.enable_adaptive_dspark = 1;
  opts.enable_moe_dedup = 1;
  opts.use_metal4 = 1;
  opts.model_dir = "synthetic://dsv41-server";

  dsv41::HttpServerConfig scfg{};
  scfg.host = "0.0.0.0";
  scfg.port = 52415;
  scfg.model_id = "deepseek-ai/DeepSeek-V4.1-Flash-1214";
  scfg.max_batch_slots = 4;

  bool bench_only = false;
  uint32_t bench_iters = 20;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) opts.model_dir = argv[++i];
    else if (std::strcmp(argv[i], "--metallib") == 0 && i + 1 < argc) opts.metallib_path = argv[++i];
    else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) scfg.host = argv[++i];
    else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) scfg.port = static_cast<uint16_t>(std::atoi(argv[++i]));
    else if (std::strcmp(argv[i], "--rank") == 0 && i + 1 < argc) opts.rank = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (std::strcmp(argv[i], "--world-size") == 0 && i + 1 < argc) opts.world_size = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (std::strcmp(argv[i], "--max-seq-len") == 0 && i + 1 < argc) opts.max_seq_len = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (std::strcmp(argv[i], "--max-batch-slots") == 0 && i + 1 < argc) {
      opts.max_batch_slots = static_cast<uint32_t>(std::atoi(argv[++i]));
      scfg.max_batch_slots = opts.max_batch_slots;
    } else if (std::strcmp(argv[i], "--coordinator") == 0 && i + 1 < argc) opts.coordinator_addr = argv[++i];
    else if (std::strcmp(argv[i], "--ibv-devices") == 0 && i + 1 < argc) opts.ibv_devices_json = argv[++i];
    else if (std::strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) scfg.model_id = argv[++i];
    else if (std::strcmp(argv[i], "--bench-only") == 0) bench_only = true;
    else if (std::strcmp(argv[i], "--bench-iters") == 0 && i + 1 < argc) bench_iters = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (std::strcmp(argv[i], "--no-overlap") == 0) opts.sync_mode = DSV41_SYNC_SHARED_EVENT_SPIN;
  }

  char err[512] = {0};
  dsv41_engine_t* engine = dsv41_engine_create(&opts, err, sizeof(err));
  if (!engine) {
    std::fprintf(stderr, "[dsv41_server] Engine init failed: %s\n", err);
    return 1;
  }
  g_engine = engine;
  std::signal(SIGINT, on_sig);
  std::signal(SIGTERM, on_sig);

  // Non-zero TP ranks run lockstep Metal + JACCL-Fast TB5 RDMA worker loop!
  if (opts.world_size > 1 && opts.rank > 0) {
    std::printf("[dsv41_server] Rank %u/%u ready in pure C++20 lockstep Metal worker mode (backend=%s)\n",
                opts.rank, opts.world_size, dsv41_backend_name());
    std::fflush(stdout);
    const int32_t rc = dsv41_worker_loop(engine);
    dsv41_engine_destroy(engine);
    return (rc == 0) ? 0 : 3;
  }

  if (bench_only) {
    dsv41_ceiling_bench_result_t br{};
    dsv41_run_ceiling_bench(engine, bench_iters, &br);
    std::printf("{\"backend\":\"%s\",\"rank\":%u,\"world_size\":%u,"
                "\"rdma_10kb_us\":%.2f,\"rdma_50kb_us\":%.2f,\"rdma_200kb_us\":%.2f,"
                "\"event_handoff_us\":%.2f,\"uma_atomic_us\":%.2f,\"overlap_gain_pct\":%.2f,"
                "\"b1_plain_tps\":%.2f,\"b1_dspark_tps\":%.2f,"
                "\"b4_per_user_tps\":%.2f,\"b4_aggregate_tps\":%.2f}\n",
                dsv41_backend_name(), opts.rank, opts.world_size,
                br.rdma_10kb_us, br.rdma_50kb_us, br.rdma_200kb_us,
                br.event_handoff_us, br.uma_atomic_us, br.overlap_gain_pct,
                br.b1_plain_tps, br.b1_dspark_tps,
                br.b4_per_user_tps, br.b4_aggregate_tps);
    std::fflush(stdout);
    dsv41_engine_destroy(engine);
    return 0;
  }

  auto tok = std::make_shared<dsv41::Tokenizer>();
  if (opts.model_dir && std::strncmp(opts.model_dir, "synthetic://", 12) != 0) {
    if (tok->load_from_model_dir(opts.model_dir)) {
      std::printf("[dsv41_server] Loaded tokenizer.json (%zu pieces, %zu BPE merges)\n",
                  tok->vocab_size(), tok->merge_count());
    }
  }

  dsv41::NativeHttpServer server(engine, tok, scfg);
  std::string serr;
  if (!server.start(serr)) {
    std::fprintf(stderr, "[dsv41_server] Server start failed: %s\n", serr.c_str());
    dsv41_engine_destroy(engine);
    return 2;
  }

  std::printf("[dsv41_server] Pure C++20 Metal Megakernel Server listening on http://%s:%u/v1 "
              "(backend=%s, rank=%u/%u, max_batch_slots=%u, max_seq_len=%u)\n",
              scfg.host.c_str(), server.bound_port(), dsv41_backend_name(),
              opts.rank, opts.world_size, opts.max_batch_slots, opts.max_seq_len);
  std::fflush(stdout);

  while (!g_stop.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  server.stop();
  dsv41_engine_destroy(engine);
  return 0;
}
