#!/usr/bin/env bash
set -euo pipefail

# Builds, codesigns, and bundles ALL native EXO acceleration libraries into the
# active Python/EXO environment so inference works out-of-the-box with zero external setup:
#   1. JACCL-Fast v3/v4 RDMA backend (libjaccl.dylib) -> mlx/lib/libjaccl.dylib
#   2. DeepSeek-V4.1 Metal Megakernel + Zero-Copy RDMA (libdsv41_megakernel.dylib,
#      dsv41_megakernel.metallib, dsv41_bench_ceiling) -> bundled inside exo's deepseek_v41/native_lib/

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${1:-$REPO_ROOT/.venv/bin/python}"
JACCL_SRC="$REPO_ROOT/native/jaccl-fast"
MEGA_SRC="$REPO_ROOT/native/dsv41-megakernel"

if [ ! -f "$JACCL_SRC/build.sh" ]; then
  echo "ERROR: bundled native/jaccl-fast/build.sh not found at $JACCL_SRC" >&2
  exit 1
fi

BUILD_OUT="/tmp/exo_native_bundle_build"
rm -rf "$BUILD_OUT"
mkdir -p "$BUILD_OUT/jaccl" "$BUILD_OUT/megakernel"

# 1. Build & install JACCL-Fast RDMA backend
bash "$JACCL_SRC/build.sh" "$BUILD_OUT/jaccl"

MLX_LIB="$("$PYTHON_BIN" -c 'import mlx, mlx.core, pathlib; root = pathlib.Path(mlx.core.__file__).resolve().parent if getattr(mlx.core, "__file__", None) else pathlib.Path(list(mlx.__path__)[0]).resolve(); print(root / "lib")')"
DST="$MLX_LIB/libjaccl.dylib"
cp "$BUILD_OUT/jaccl/libjaccl.dylib" "$DST.new"
codesign --force --sign - "$DST.new"
# Always unlink + atomic rename so macOS amfid gets a fresh inode
rm -f "$DST"
mv "$DST.new" "$DST"
echo "[install_native_bundle] Installed JACCL-Fast -> $DST ($(stat -f%z "$DST") bytes)"

# 2. Build & bundle DeepSeek-V4.1 Metal Megakernel + Zero-Copy RDMA Engine
if [ -f "$MEGA_SRC/build.sh" ]; then
  bash "$MEGA_SRC/build.sh" "$BUILD_OUT/megakernel"

  BUNDLE_DIR="$("$PYTHON_BIN" -c 'import exo.worker.engines.mlx.models.deepseek_v41 as m, pathlib; print(pathlib.Path(m.__file__).resolve().parent / "native_lib")' 2>/dev/null || echo "$REPO_ROOT/src/exo/worker/engines/mlx/models/deepseek_v41/native_lib")"
  mkdir -p "$BUNDLE_DIR"

  for artifact in libdsv41_megakernel.dylib dsv41_megakernel.metallib dsv41_megakernel.metal dsv41_bench_ceiling dsv41_server; do
    if [ -f "$BUILD_OUT/megakernel/$artifact" ]; then
      cp "$BUILD_OUT/megakernel/$artifact" "$BUNDLE_DIR/$artifact.new"
      if [[ "$artifact" == *.dylib || "$artifact" == "dsv41_bench_ceiling" || "$artifact" == "dsv41_server" ]]; then
        codesign --force --sign - "$BUNDLE_DIR/$artifact.new"
      fi
      rm -f "$BUNDLE_DIR/$artifact"
      mv "$BUNDLE_DIR/$artifact.new" "$BUNDLE_DIR/$artifact"
    fi
  done
  chmod +x "$BUNDLE_DIR/dsv41_bench_ceiling" "$BUNDLE_DIR/dsv41_server" 2>/dev/null || true

  # Also mirror into repo-local native_lib so editable installs & app bundles find it immediately
  REPO_BUNDLE="$REPO_ROOT/src/exo/worker/engines/mlx/models/deepseek_v41/native_lib"
  if [ "$BUNDLE_DIR" != "$REPO_BUNDLE" ]; then
    mkdir -p "$REPO_BUNDLE"
    cp -f "$BUNDLE_DIR/"* "$REPO_BUNDLE/" 2>/dev/null || true
  fi
  echo "[install_native_bundle] Bundled DeepSeek-V4.1 Metal Megakernel -> $BUNDLE_DIR"
  ls -lh "$BUNDLE_DIR"
fi
