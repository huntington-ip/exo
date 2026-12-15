#!/usr/bin/env bash
set -euo pipefail

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_ARG="${1:-/tmp/jaccl_fast_build}"
if [[ "$OUT_ARG" == *.dylib ]]; then
  OUT_DIR="$(dirname "$OUT_ARG")"
  OUT_FILE="$OUT_ARG"
else
  OUT_DIR="$OUT_ARG"
  OUT_FILE="$OUT_DIR/libjaccl.dylib"
fi
mkdir -p "$OUT_DIR"

echo "[jaccl-fast] Building libjaccl.dylib for Apple Silicon M3 Ultra (C++20 + NEON + ThinLTO)..."

SDK_PATH="$(xcrun --show-sdk-path)"
INCLUDE_FLAGS=(-I"$SRC_DIR")
if [ ! -f "$SDK_PATH/usr/include/infiniband/verbs.h" ] && [ -d /usr/include/infiniband ]; then
  INCLUDE_FLAGS+=(-I/usr/include)
fi

SOURCES=(
  "$SRC_DIR/jaccl/tcp.cpp"
  "$SRC_DIR/jaccl/rdma.cpp"
  "$SRC_DIR/jaccl/mesh.cpp"
  "$SRC_DIR/jaccl/ring.cpp"
  "$SRC_DIR/jaccl/jaccl.cpp"
)

xcrun clang++ \
  -std=c++20 \
  -O3 \
  -mcpu=apple-m3 \
  -flto=thin \
  -fPIC \
  -Wall -Wextra -Wno-unused-parameter \
  "${INCLUDE_FLAGS[@]}" \
  -dynamiclib \
  -Wl,-install_name,@rpath/libjaccl.dylib \
  "${SOURCES[@]}" \
  -o "$OUT_FILE"

codesign --force --sign - "$OUT_FILE"

echo "[jaccl-fast] Built & signed: $OUT_FILE"
ls -lh "$OUT_FILE"
