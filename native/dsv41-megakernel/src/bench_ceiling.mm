#include "dsv41_c_api.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
  dsv41_engine_options_t opts{};
  opts.abi_version = DSV41_ABI_VERSION;
  opts.rank = 0;
  opts.world_size = 1;
  opts.max_seq_len = 131072;
  opts.max_batch_slots = 4;
  opts.sync_mode = DSV41_SYNC_OVERLAP_DUAL_SLICE;
  opts.enable_dspark = 1;
  opts.enable_pld = 1;
  opts.enable_adaptive_dspark = 1;
  opts.enable_moe_dedup = 1;
  opts.use_metal4 = 1;
  opts.model_dir = "synthetic://ceiling-bench";
  opts.metallib_path = nullptr;

  uint32_t iters = 64;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--metallib") == 0 && i + 1 < argc) opts.metallib_path = argv[++i];
    else if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) opts.model_dir = argv[++i];
    else if (std::strcmp(argv[i], "--rank") == 0 && i + 1 < argc) opts.rank = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (std::strcmp(argv[i], "--world-size") == 0 && i + 1 < argc) opts.world_size = static_cast<uint32_t>(std::atoi(argv[++i]));
    else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = static_cast<uint32_t>(std::atoi(argv[++i]));
  }

  char err[512] = {0};
  dsv41_engine_t* eng = dsv41_engine_create(&opts, err, sizeof(err));
  if (!eng) {
    std::fprintf(stderr, "dsv41_bench_ceiling: engine create failed: %s\n", err);
    return 1;
  }

  dsv41_ceiling_bench_result_t res{};
  if (dsv41_run_ceiling_bench(eng, iters, &res) != 0) {
    std::fprintf(stderr, "dsv41_bench_ceiling: benchmark failed\n");
    dsv41_engine_destroy(eng);
    return 2;
  }

  dsv41_engine_stats_t st{};
  dsv41_engine_get_stats(eng, &st);

  std::printf("=== DeepSeek-V4.1-Flash Hardware Ceiling Benchmark ===\n");
  std::printf("Backend            : %s (kind=%u, gpu_cores=%u, overlap=%u)\n",
              dsv41_backend_name(), st.backend_kind, st.gpu_cores, st.overlap_enabled);
  std::printf("RDMA 10 KB (S=1)   : %8.2f us\n", res.rdma_10kb_us);
  std::printf("RDMA 50 KB (S=5)   : %8.2f us\n", res.rdma_50kb_us);
  std::printf("RDMA 200 KB (B=4)  : %8.2f us\n", res.rdma_200kb_us);
  std::printf("MTLSharedEvent spin: %8.2f us\n", res.event_handoff_us);
  if (res.uma_atomic_us >= 0.0) {
    std::printf("UMA coherent probe : %8.2f us (SUPPORTED)\n", res.uma_atomic_us);
  } else {
    std::printf("UMA coherent probe : unsupported (using hardware-coherent MTLSharedEvent spin)\n");
  }
  std::printf("Dual-Slice hiding  : %7.1f %%\n", res.overlap_gain_pct);
  std::printf("B=1 Plain Ceiling  : %8.1f tok/s\n", res.b1_plain_tps);
  std::printf("B=1 DSpark Ceiling : %8.1f tok/s\n", res.b1_dspark_tps);
  std::printf("B=4 Per-User       : %8.1f tok/s\n", res.b4_per_user_tps);
  std::printf("B=4 Aggregate      : %8.1f tok/s (target >= 1200.0 tok/s)\n", res.b4_aggregate_tps);

  dsv41_engine_destroy(eng);
  return 0;
}
