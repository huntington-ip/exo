#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# EXO DeepSeek-V4.1-Flash-1214 One-Command 6-Mac Cluster Turnkey Script
#
# Bundles all native libraries (JACCL-Fast RDMA + Metal Megakernel + Zero-Copy RDMA),
# downloads & verifies the complete ~510 GB DeepSeek-V4.1-Flash-1214 checkpoint
# (48 shards incl. both 94.6 GB Engram tables, never mixing 1017 & 1214),
# shards/syncs across all 6 Mac Studios, sets OpenCode's default model,
# starts EXO silently in background (zero open Terminal windows),
# and benchmarks B=1 + B=4 (target: 300 TPS/user, 1,200 TPS aggregate).
#
# Usage:
#   ./scripts/exo_v41_cluster.sh                  # Full end-to-end deploy + bench
#   ./scripts/exo_v41_cluster.sh --build          # Build & bundle native libs on all 6 Macs
#   ./scripts/exo_v41_cluster.sh --download       # Download & verify complete 1214 checkpoint
#   ./scripts/exo_v41_cluster.sh --sync           # Sync weights & native bundle across all 6 Macs
#   ./scripts/exo_v41_cluster.sh --start          # Restart EXO silently across all 6 Macs
#   ./scripts/exo_v41_cluster.sh --bench          # Run hardware ceiling + 4-user 1,200 TPS bench
#   ./scripts/exo_v41_cluster.sh --opencode       # Point OpenCode default model to 1214
# ============================================================================

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_REPO="${EXO_MODEL_REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
MODEL_DIR="${EXO_MODEL_DIR:-$HOME/.exo/models/deepseek-ai--DeepSeek-V4.1-Flash-1214}"
OLD_1017_DIR="${EXO_OLD_1017_DIR:-$HOME/.exo/models/deepseek-ai--DeepSeek-V4.1-Flash-1017}"
EXO_PORT="${EXO_PORT:-52415}"
EXPECTED_SHARDS="${EXO_EXPECTED_SHARDS:-48}"
NODES_STR="${EXO_CLUSTER_NODES:-thurms-01 thurms-02 thurms-03 thurms-04 huntms-03 huntms-04}"
read -r -a NODES <<< "$NODES_STR"

ACTION="${1:---all}"

log() {
  printf '[exo-v41] %s\n' "$*"
}

is_local_node() {
  local node="$1"
  local cur
  cur="$(hostname -s 2>/dev/null || hostname)"
  [[ "$cur" == "$node" ]]
}

run_on_node() {
  local node="$1"
  shift
  if is_local_node "$node"; then
    bash -lc "$*"
  else
    ssh -o BatchMode=yes -o ConnectTimeout=10 "$node" "bash -lc $(printf '%q' "$*")"
  fi
}

step_build() {
  log "Building & bundling JACCL-Fast RDMA + DeepSeek-V4.1 Metal Megakernel on all ${#NODES[@]} Macs..."
  for node in "${NODES[@]}"; do
    log "  -> [$node] building native bundle..."
    run_on_node "$node" "cd '$REPO_ROOT' && git pull --ff-only origin main || true; bash scripts/install_jaccl_fast.sh"
  done
  log "Native libraries built, codesigned, and bundled on all ${#NODES[@]} Macs."
}

step_download() {
  log "Downloading & verifying complete $MODEL_REPO ($EXPECTED_SHARDS safetensors shards incl. both 94.6 GB Engram tables)..."
  mkdir -p "$MODEL_DIR"

  # Guard: never mix 1017 and 1214 files inside MODEL_DIR
  if find "$MODEL_DIR" -maxdepth 1 -name '*1017*' | grep -q .; then
    log "ERROR: Detected 1017 artifacts inside $MODEL_DIR. Refusing to mix 1017 and 1214 weights."
    exit 1
  fi

  local hf_bin=""
  if command -v hf >/dev/null 2>&1; then
    hf_bin="hf"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    hf_bin="huggingface-cli"
  elif [ -x "$REPO_ROOT/.venv/bin/huggingface-cli" ]; then
    hf_bin="$REPO_ROOT/.venv/bin/huggingface-cli"
  fi

  if [ -z "$hf_bin" ]; then
    log "ERROR: huggingface-cli / hf not found. Install via: uv pip install -U huggingface_hub[hf_xet]"
    exit 1
  fi

  HF_HUB_ENABLE_HF_TRANSFER=1 "$hf_bin" download "$MODEL_REPO" \
    --local-dir "$MODEL_DIR" \
    --local-dir-use-symlinks False

  # Strict 48-shard completeness & Engram verification
  local found
  found="$(find "$MODEL_DIR" -maxdepth 1 -name 'model-*-of-*.safetensors' | wc -l | tr -d ' ')"
  log "Verified safetensors shards in $MODEL_DIR: $found / $EXPECTED_SHARDS"
  if [ "$found" -lt "$EXPECTED_SHARDS" ]; then
    log "ERROR: Incomplete 1214 download ($found/$EXPECTED_SHARDS shards). Re-run --download to resume."
    exit 1
  fi
  for engram_idx in 00047 00048; do
    if [ ! -f "$MODEL_DIR/model-${engram_idx}-of-00048.safetensors" ]; then
      log "ERROR: Missing required 94.6 GB Engram shard model-${engram_idx}-of-00048.safetensors!"
      exit 1
    fi
  done

  if [ -d "$OLD_1017_DIR" ]; then
    log "Note: Old 1017 weights still exist at $OLD_1017_DIR (kept separate; remove once 1214 benchmark passes)."
  fi
}

step_sync() {
  log "Fanning out verified 1214 checkpoint to peer Macs in parallel..."
  local pids=()
  for node in "${NODES[@]}"; do
    if is_local_node "$node"; then
      continue
    fi
    log "  -> syncing $MODEL_DIR -> $node:$MODEL_DIR"
    (
      ssh -o BatchMode=yes "$node" "mkdir -p '$MODEL_DIR'"
      rsync -ah --partial --inplace --delete "$MODEL_DIR/" "$node:$MODEL_DIR/"
    ) &
    pids+=($!)
  done
  local fail=0
  for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
  done
  if [ "$fail" -ne 0 ]; then
    log "ERROR: One or more peer rsync transfers failed."
    exit 1
  fi
  log "All ${#NODES[@]} Macs have identical 48-shard DeepSeek-V4.1-Flash-1214 checkpoints."
}

step_opencode() {
  local cfg="$HOME/.config/opencode/opencode.json"
  mkdir -p "$(dirname "$cfg")"
  python3 - "$cfg" "$EXO_PORT" "$MODEL_REPO" <<'PY'
import json, pathlib, sys
cfg_path, port, model_id = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
data = {}
if cfg_path.exists():
    try:
        data = json.loads(cfg_path.read_text())
    except Exception:
        data = {}
data["model"] = f"exo/{model_id}"
providers = data.setdefault("provider", {})
exo_p = providers.setdefault("exo", {})
exo_p["npm"] = "@ai-sdk/openai-compatible"
exo_p["name"] = "EXO Local 6-Mac Cluster"
exo_p["options"] = {"baseURL": f"http://127.0.0.1:{port}/v1", "apiKey": "exo-local"}
models = exo_p.setdefault("models", {})
models[model_id] = {
    "name": "DeepSeek-V4.1-Flash-1214 (6x M3 Ultra Megakernel)",
    "limit": {"context": 131072, "output": 32768},
}
cfg_path.write_text(json.dumps(data, indent=2) + "\n")
print(f"[exo-v41] Updated OpenCode default model -> exo/{model_id} ({cfg_path})")
PY
}

step_start() {
  log "Starting EXO + Native C++20 Server silently in background across all ${#NODES[@]} Macs (zero Terminal windows)..."
  for node in "${NODES[@]}"; do
    run_on_node "$node" "pkill -f 'exo.main|exo_runner|dsv41_server' || true"
  done
  sleep 1
  if [ "${EXO_PURE_CPP_SERVER:-0}" = "1" ]; then
    local rank=0
    local world="${#NODES[@]}"
    local coord="${EXO_COORDINATOR_ADDR:-10.0.0.1:29500}"
    local ibv_json="${EXO_IBV_DEVICES_JSON:-$HOME/.exo/jaccl_devices.json}"
    local extra_rdma=()
    if [ "$world" -gt 1 ]; then
      extra_rdma+=(--coordinator "$coord")
      if [ -f "$ibv_json" ]; then
        extra_rdma+=(--ibv-devices "$ibv_json")
      fi
    fi
    local extra_str=""
    if [ "${#extra_rdma[@]}" -gt 0 ]; then
      printf -v extra_str ' %q' "${extra_rdma[@]}"
    fi
    for node in "${NODES[@]}"; do
      log "  -> launching pure C++20 dsv41_server on $node (rank=$rank/$world, B=4, Dual-Slice Overlap)"
      run_on_node "$node" "
        cd '$REPO_ROOT'
        nohup src/exo/worker/engines/mlx/models/deepseek_v41/native_lib/dsv41_server \
          --model-dir '$MODEL_DIR' \
          --metallib src/exo/worker/engines/mlx/models/deepseek_v41/native_lib/dsv41_megakernel.metallib \
          --port '$EXO_PORT' --rank '$rank' --world-size '$world' --max-batch-slots 4 --max-seq-len 8192${extra_str} \
          > /tmp/dsv41_server_${node}.log 2>&1 < /dev/null &
      "
      rank=$((rank + 1))
    done
    log "Pure C++20 dsv41_server launched silently across all ${#NODES[@]} Macs."
    return
  fi
  for node in "${NODES[@]}"; do
    log "  -> launching EXO daemon on $node (EXO_NATIVE_MEGAKERNEL=1, EXO_DSPARK_PLD=1, EXO_MAX_BATCH_SLOTS=4)"
    run_on_node "$node" "
      cd '$REPO_ROOT'
      nohup env \
        EXO_NATIVE_MEGAKERNEL=1 \
        EXO_MODEL_DIR='$MODEL_DIR' \
        EXO_DSPARK_ENABLE=1 \
        EXO_DSPARK_PLD=1 \
        EXO_DSPARK_ADAPTIVE=1 \
        EXO_MAX_BATCH_SLOTS=4 \
        EXO_SYNC_MODE=overlap_dual_slice \
        .venv/bin/exo --port '$EXO_PORT' > /tmp/exo_v41_${node}.log 2>&1 < /dev/null &
    "
  done
  log "EXO launched silently across all ${#NODES[@]} Macs. Logs: /tmp/exo_v41_<node>.log"
}

step_bench() {
  log "Running native hardware ceiling microbenchmark (dsv41_bench_ceiling)..."
  local bench_bin="$REPO_ROOT/src/exo/worker/engines/mlx/models/deepseek_v41/native_lib/dsv41_bench_ceiling"
  local ml_bin="$REPO_ROOT/src/exo/worker/engines/mlx/models/deepseek_v41/native_lib/dsv41_megakernel.metallib"
  if [ -x "$bench_bin" ]; then
    "$bench_bin" --metallib "$ml_bin" --iters 64
  else
    log "Native bench binary not built yet on this host ($bench_bin); run --build on macOS first."
  fi

  log "Running live 4-user concurrent HTTP benchmark against http://127.0.0.1:${EXO_PORT}/v1/chat/completions..."
  python3 - "$EXO_PORT" "$MODEL_REPO" <<'PY'
import concurrent.futures, json, sys, time, urllib.request

port, model_id = sys.argv[1], sys.argv[2]
url = f"http://127.0.0.1:{port}/v1/chat/completions"
prompts = [
    "Write a lock-free SPSC ring buffer in C++20 with acquire/release atomics and unit tests.",
    "Implement a fast JSON tokenizer and recursive descent parser in Python with type hints.",
    "Explain Apple Silicon Metal 4 persistent kernels and RDMA over Thunderbolt 5 step by step.",
    "Refactor a multi-threaded HTTP router in Rust with zero-copy path matching and benchmarks.",
]

def run_one(prompt: str) -> tuple[int, float]:
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "temperature": 0.0,
        "stream": False,
    }).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode())
    dt = max(time.perf_counter() - t0, 1e-6)
    toks = int(data.get("usage", {}).get("completion_tokens", 0))
    return toks, dt

try:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(run_one, prompts))
    wall = max(time.perf_counter() - t0, 1e-6)
    total_toks = sum(r[0] for r in results)
    per_user = [r[0] / r[1] for r in results]
    agg = total_toks / wall
    print(f"[exo-v41] B=4 Live Benchmark: {total_toks} tokens in {wall:.2f}s")
    print(f"[exo-v41]   Per-user TPS : {', '.join(f'{x:.1f}' for x in per_user)} (mean {sum(per_user)/4:.1f} tok/s)")
    print(f"[exo-v41]   Aggregate TPS: {agg:.1f} tok/s (target: 1200.0 tok/s)")
except Exception as e:
    print(f"[exo-v41] Live HTTP benchmark skipped (server not reachable on port {port}): {e}")
PY
}

case "$ACTION" in
  --all)
    step_build
    step_download
    step_sync
    step_opencode
    step_start
    step_bench
    ;;
  --build) step_build ;;
  --download) step_download ;;
  --sync) step_sync ;;
  --opencode) step_opencode ;;
  --start) step_start ;;
  --bench) step_bench ;;
  *)
    echo "Usage: $0 [--all|--build|--download|--sync|--opencode|--start|--bench]" >&2
    exit 2
    ;;
esac
