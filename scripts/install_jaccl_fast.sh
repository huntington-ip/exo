#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${1:-$REPO_ROOT/.venv/bin/python}"
JACCL_SRC="$REPO_ROOT/native/jaccl-fast"

if [ ! -f "$JACCL_SRC/build.sh" ]; then
  echo "ERROR: bundled native/jaccl-fast/build.sh not found at $JACCL_SRC" >&2
  exit 1
fi

BUILD_OUT="/tmp/exo_jaccl_fast_build"
rm -rf "$BUILD_OUT"
mkdir -p "$BUILD_OUT"
bash "$JACCL_SRC/build.sh" "$BUILD_OUT/libjaccl.dylib"

MLX_LIB="$("$PYTHON_BIN" -c 'import mlx, pathlib; print(pathlib.Path(mlx.__file__).resolve().parent / "lib")')"
DST="$MLX_LIB/libjaccl.dylib"
cp "$BUILD_OUT/libjaccl.dylib" "$DST.new"
codesign --force --sign - "$DST.new"
# Always unlink + atomic rename so macOS amfid gets a fresh inode
rm -f "$DST"
mv "$DST.new" "$DST"
echo "[install_jaccl_fast] Installed JACCL-Fast v3 -> $DST ($(stat -f%z "$DST") bytes)"
