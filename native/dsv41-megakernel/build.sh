#!/usr/bin/env bash
set -euo pipefail

# Build DeepSeek-V4.1-Flash Native Metal Megakernel + Zero-Copy JACCL-Fast RDMA + Pure C++20 Server
# Usage:
#   ./build.sh [OUT_DIR]
#   macOS: builds dsv41_megakernel.metallib, libdsv41_megakernel.dylib (with bundled JACCL-Fast!),
#          dsv41_bench_ceiling, dsv41_server
#   Linux: builds libdsv41_megakernel_ref.so, dsv41_server, and ASan+UBSan test_megakernel_suite

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR/build}"
if [[ "$OUT_DIR" == *.dylib || "$OUT_DIR" == *.so ]]; then
  OUT_DIR="$(dirname "$OUT_DIR")"
fi
mkdir -p "$OUT_DIR"

COMMON_SRCS=(
  "$SCRIPT_DIR/src/dsv41_rdma_engine.cpp"
  "$SCRIPT_DIR/src/dsv41_safetensors.cpp"
  "$SCRIPT_DIR/src/dsv41_reference.cpp"
  "$SCRIPT_DIR/src/dsv41_batch_scheduler.cpp"
)

SERVER_SRCS=(
  "$SCRIPT_DIR/src/dsv41_tokenizer.cpp"
  "$SCRIPT_DIR/src/dsv41_http_server.cpp"
)

# Auto-locate bundled JACCL-Fast v3/v4 RDMA sources (standalone repo or inside huntington-ip/exo)
JACCL_ROOT=""
if [[ -f "$SCRIPT_DIR/third_party/jaccl-fast/jaccl/jaccl.cpp" ]]; then
  JACCL_ROOT="$SCRIPT_DIR/third_party/jaccl-fast"
elif [[ -f "$SCRIPT_DIR/../jaccl-fast/jaccl/jaccl.cpp" ]]; then
  JACCL_ROOT="$(cd "$SCRIPT_DIR/../jaccl-fast" && pwd)"
fi

OS="$(uname -s)"
if [[ "$OS" == "Darwin" ]]; then
  echo "[dsv41-megakernel] Building macOS arm64 Metal 3.2/4.0 megakernel + pure C++20 server..."

  # 1. Compile MSL shader library if MetalToolchain is installed; otherwise runtime compiles .metal via Metal framework JIT!
  cp "$SCRIPT_DIR/shaders/dsv41_megakernel.metal" "$OUT_DIR/dsv41_megakernel.metal"
  if xcrun -sdk macosx metal --version >/dev/null 2>&1; then
    METAL_STD="-std=metal3.2"
    if xcrun -sdk macosx metal -std=metal4.0 -x metal /dev/null -c -o /dev/null 2>/dev/null; then
      METAL_STD="-std=metal4.0"
    fi
    echo "[dsv41-megakernel] Compiling dsv41_megakernel.metal ($METAL_STD)..."
    xcrun -sdk macosx metal $METAL_STD -O3 -ffast-math \
      -c "$SCRIPT_DIR/shaders/dsv41_megakernel.metal" \
      -o "$OUT_DIR/dsv41_megakernel.air"
    xcrun -sdk macosx metallib \
      "$OUT_DIR/dsv41_megakernel.air" \
      -o "$OUT_DIR/dsv41_megakernel.metallib"
    rm -f "$OUT_DIR/dsv41_megakernel.air"
  else
    echo "[dsv41-megakernel] MetalToolchain not installed; skipping offline .metallib (Metal runtime JIT compiles dsv41_megakernel.metal directly)."
  fi

  # Optional: compile & link battle-tested JACCL-Fast TB5 RDMA UC + NEON directly into libdsv41_megakernel!
  case "${DSV41_PROSE_PROFILE:-0}" in
    0|1) ;;
    *) echo "DSV41_PROSE_PROFILE must be 0 or 1" >&2; exit 2 ;;
  esac
  JACCL_FLAGS=()
  JACCL_SRCS=()
  if [[ -n "$JACCL_ROOT" ]]; then
    echo "[dsv41-megakernel] Bundling JACCL-Fast TB5 RDMA directly from $JACCL_ROOT..."
    SDK_PATH="$(xcrun --show-sdk-path)"
    JACCL_FLAGS+=(-DDSV41_HAS_JACCL_FAST=1 -I"$JACCL_ROOT")
    if [[ ! -f "$SDK_PATH/usr/include/infiniband/verbs.h" && -d /usr/include/infiniband ]]; then
      JACCL_FLAGS+=(-I/usr/include)
    fi
    JACCL_SRCS+=(
      "$JACCL_ROOT/jaccl/tcp.cpp"
      "$JACCL_ROOT/jaccl/rdma.cpp"
      "$JACCL_ROOT/jaccl/mesh.cpp"
      "$JACCL_ROOT/jaccl/ring.cpp"
      "$JACCL_ROOT/jaccl/jaccl.cpp"
    )
  fi

  # 2. Build libdsv41_megakernel.dylib (with real sharded .safetensors -> Metal weight loader + JACCL-Fast)
  xcrun clang++ -std=c++20 -O3 -mcpu=apple-m3 -arch arm64 -fPIC -shared \
    -fobjc-arc -Wall -Wextra -Wno-unused-parameter \
    -I"$SCRIPT_DIR/include" \
    -DDSV41_PROSE_PROFILE="${DSV41_PROSE_PROFILE:-0}" \
    -DDSV41_DEFAULT_SHADER_PATH="\"$SCRIPT_DIR/shaders/dsv41_megakernel.metal\"" \
    "${JACCL_FLAGS[@]}" \
    -framework Foundation -framework Metal \
    -install_name "@rpath/libdsv41_megakernel.dylib" \
    "${COMMON_SRCS[@]}" \
    "${JACCL_SRCS[@]}" \
    "$SCRIPT_DIR/src/dsv41_metal_weights.mm" \
    "$SCRIPT_DIR/src/dsv41_metal_runtime.mm" \
    -o "$OUT_DIR/libdsv41_megakernel.dylib"

  # 3. Build standalone hardware ceiling benchmark binary
  xcrun clang++ -std=c++20 -O3 -mcpu=apple-m3 -arch arm64 \
    -Wall -Wextra \
    -I"$SCRIPT_DIR/include" \
    -L"$OUT_DIR" -ldsv41_megakernel \
    -Wl,-rpath,@loader_path \
    "$SCRIPT_DIR/src/bench_ceiling.mm" \
    -o "$OUT_DIR/dsv41_bench_ceiling"

  # 4. Build pure C++20 zero-Python OpenAI HTTP/SSE server + TP worker binary
  xcrun clang++ -std=c++20 -O3 -mcpu=apple-m3 -arch arm64 \
    -Wall -Wextra -pthread \
    -I"$SCRIPT_DIR/include" \
    -L"$OUT_DIR" -ldsv41_megakernel \
    -Wl,-rpath,@loader_path \
    "${SERVER_SRCS[@]}" \
    "$SCRIPT_DIR/src/dsv41_server_main.cpp" \
    -o "$OUT_DIR/dsv41_server"

  # 5. Ad-hoc codesign binaries for macOS Gatekeeper / AMFI
  codesign --force --sign - "$OUT_DIR/libdsv41_megakernel.dylib"
  codesign --force --sign - "$OUT_DIR/dsv41_bench_ceiling"
  codesign --force --sign - "$OUT_DIR/dsv41_server"

  echo "[dsv41-megakernel] Built macOS arm64 bundle:"
  ls -lh "$OUT_DIR/dsv41_megakernel.metal" "$OUT_DIR/libdsv41_megakernel.dylib" \
         "$OUT_DIR/dsv41_bench_ceiling" "$OUT_DIR/dsv41_server"
  if [[ -f "$OUT_DIR/dsv41_megakernel.metallib" ]]; then
    ls -lh "$OUT_DIR/dsv41_megakernel.metallib"
  fi
else
  echo "[dsv41-megakernel] Building portable C++20 reference library + pure C++20 server (Linux)..."
  CXX="${CXX:-g++}"
  $CXX -std=c++20 -O2 -fPIC -shared -pthread \
    -Wall -Wextra -Werror \
    -I"$SCRIPT_DIR/include" \
    "${COMMON_SRCS[@]}" \
    "$SCRIPT_DIR/src/dsv41_ref_c_api.cpp" \
    -o "$OUT_DIR/libdsv41_megakernel_ref.so"

  $CXX -std=c++20 -O2 -pthread \
    -Wall -Wextra -Werror \
    -I"$SCRIPT_DIR/include" \
    "${SERVER_SRCS[@]}" \
    "$SCRIPT_DIR/src/dsv41_server_main.cpp" \
    -L"$OUT_DIR" -ldsv41_megakernel_ref \
    -Wl,-rpath,'$ORIGIN' \
    -o "$OUT_DIR/dsv41_server"

  if [[ -f "$SCRIPT_DIR/tests/test_megakernel_suite.cpp" ]]; then
    echo "[dsv41-megakernel] Building ASan+UBSan C++20 verification suite..."
    $CXX -std=c++20 -O2 -g -pthread -fsanitize=address,undefined \
      -Wall -Wextra -Werror \
      -I"$SCRIPT_DIR/include" \
      "${COMMON_SRCS[@]}" \
      "${SERVER_SRCS[@]}" \
      "$SCRIPT_DIR/src/dsv41_ref_c_api.cpp" \
      "$SCRIPT_DIR/tests/test_megakernel_suite.cpp" \
      -o "$OUT_DIR/test_megakernel_suite"
  fi
  ls -lh "$OUT_DIR/libdsv41_megakernel_ref.so" "$OUT_DIR/dsv41_server"
fi
