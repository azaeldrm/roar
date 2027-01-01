#!/usr/bin/env bash
# Builds the pinned upstream LLVM (Hexagon target only) toolchain needed to compile
# Roar's zero-SDK Hexagon DSP library (libroar_dsp_skel_v{73,75,79}.so).
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
DEFAULT_DEST="$REPO_ROOT/.local/toolchain/llvm-hmx"
MODELS_JSON="$REPO_ROOT/core/models.json"

usage() {
  cat <<EOF
Usage: $(basename "$0") [dest]

Fetches and builds the pinned upstream LLVM (clang + lld, Hexagon target only)
configured in core/models.json ("hexagonToolchain").

Arguments:
  dest    Toolchain root directory (default: $DEFAULT_DEST).
          Sources are fetched into <dest>/src and built in <dest>/build.

Options:
  -h, --help    Show this help and exit.

Environment:
  JOBS          Parallel Ninja jobs (default: available CPU count, capped sensibly).
  LINK_JOBS     LLVM_PARALLEL_LINK_JOBS (default: 4).
EOF
}

DEST=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [ -n "$DEST" ]; then
        echo "error: unexpected argument: $1" >&2
        usage >&2
        exit 2
      fi
      DEST="$1"
      shift
      ;;
  esac
done

CUSTOM_DEST=0
if [ -n "$DEST" ]; then
  CUSTOM_DEST=1
  mkdir -p "$DEST"
  DEST=$(cd "$DEST" && pwd)
else
  DEST="$DEFAULT_DEST"
fi

if [ ! -f "$MODELS_JSON" ]; then
  echo "error: $MODELS_JSON not found" >&2
  exit 1
fi

read -r LLVM_URL LLVM_COMMIT < <(
  python3 - "$MODELS_JSON" <<'PY'
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    tc = json.load(f)["hexagonToolchain"]
print(tc["url"], tc["commit"])
PY
)

if [ -z "$LLVM_URL" ] || [ -z "$LLVM_COMMIT" ]; then
  echo "error: hexagonToolchain url/commit missing in $MODELS_JSON" >&2
  exit 1
fi

SRC_DIR="$DEST/src"
BUILD_DIR="$DEST/build"
BIN_DIR="$BUILD_DIR/bin"
STAMP_FILE="$BUILD_DIR/.roar-llvm-commit"

has_required_tools() {
  [ -x "$BIN_DIR/clang" ] &&
    [ -x "$BIN_DIR/ld.lld" ] &&
    [ -x "$BIN_DIR/llvm-mc" ] &&
    [ -x "$BIN_DIR/llvm-readelf" ] &&
    [ -x "$BIN_DIR/llvm-objdump" ] &&
    [ -x "$BIN_DIR/llvm-nm" ] &&
    [ -x "$BIN_DIR/llvm-ar" ] || return 1
  local res_dir
  res_dir=$("$BIN_DIR/clang" -print-resource-dir 2>/dev/null) || return 1
  [ -f "$res_dir/include/hexagon_types.h" ] &&
    [ -f "$res_dir/include/hvx_hexagon_protos.h" ] &&
    [ -f "$res_dir/include/hmx_hexagon_protos.h" ]
}

existing_commit() {
  # Only the completion stamp proves a finished build at this commit.
  if [ -f "$STAMP_FILE" ]; then
    tr -d '[:space:]' < "$STAMP_FILE"
  fi
}

print_done() {
  echo "Hexagon LLVM toolchain ready at $BUILD_DIR ($LLVM_COMMIT)"
  if [ "$CUSTOM_DEST" -eq 1 ]; then
    echo "export ROAR_HEXAGON_TOOLCHAIN=\"$BUILD_DIR\""
  fi
}

if [ "$(existing_commit)" = "$LLVM_COMMIT" ] && has_required_tools; then
  print_done
  exit 0
fi

cmake_version_ok() {
  local bin="$1"
  [ -x "$bin" ] || return 1
  local ver
  ver=$("$bin" --version 2>/dev/null | head -n 1) || return 1
  python3 - "$ver" <<'PY'
import re, sys
m = re.search(r"cmake version (\d+)\.(\d+)(?:\.(\d+))?", sys.argv[1], re.I)
if not m:
    sys.exit(1)
major, minor = int(m.group(1)), int(m.group(2))
sys.exit(0 if (major, minor) >= (3, 31) else 1)
PY
}

find_cmake_and_ninja() {
  CMAKE_BIN=""
  NINJA_BIN=""

  if command -v cmake >/dev/null 2>&1 && cmake_version_ok "$(command -v cmake)"; then
    CMAKE_BIN=$(command -v cmake)
  elif cmake_version_ok "$DEST/pytools/bin/cmake"; then
    CMAKE_BIN="$DEST/pytools/bin/cmake"
  fi

  if command -v ninja >/dev/null 2>&1; then
    NINJA_BIN=$(command -v ninja)
  elif [ -x "$DEST/pytools/bin/ninja" ]; then
    NINJA_BIN="$DEST/pytools/bin/ninja"
  fi

  if [ -n "$CMAKE_BIN" ] && [ -n "$NINJA_BIN" ]; then
    return 0
  fi

  # Bootstrap CMake >= 3.31 and Ninja into <dest>/pytools if uv or python3 venv+pip is available.
  local pytools="$DEST/pytools"
  local uv_bin=""
  if command -v uv >/dev/null 2>&1; then
    uv_bin=$(command -v uv)
  elif [ -x "$HOME/.local/bin/uv" ]; then
    uv_bin="$HOME/.local/bin/uv"
  fi

  if [ -n "$uv_bin" ]; then
    echo "Bootstrapping cmake and ninja into $pytools using uv..."
    "$uv_bin" venv --quiet "$pytools"
    "$uv_bin" pip install --quiet --python "$pytools/bin/python" "cmake>=3.31" ninja
  elif python3 -m venv "$pytools" >/dev/null 2>&1 && "$pytools/bin/pip" --version >/dev/null 2>&1; then
    echo "Bootstrapping cmake and ninja into $pytools using pip..."
    "$pytools/bin/pip" install --quiet "cmake>=3.31" ninja
  fi

  if [ -z "$CMAKE_BIN" ] && cmake_version_ok "$pytools/bin/cmake"; then
    CMAKE_BIN="$pytools/bin/cmake"
  fi
  if [ -z "$NINJA_BIN" ] && [ -x "$pytools/bin/ninja" ]; then
    NINJA_BIN="$pytools/bin/ninja"
  fi

  if [ -z "$CMAKE_BIN" ] || [ -z "$NINJA_BIN" ]; then
    echo "error: CMake >= 3.31 and Ninja are required to build LLVM." >&2
    echo "Install cmake (>= 3.31) and ninja on PATH, or install uv/pip and re-run." >&2
    exit 1
  fi
}

find_cmake_and_ninja

mkdir -p "$SRC_DIR"
if [ ! -d "$SRC_DIR/.git" ]; then
  git -C "$SRC_DIR" init -q .
  git -C "$SRC_DIR" remote add origin "$LLVM_URL"
else
  git -C "$SRC_DIR" remote set-url origin "$LLVM_URL"
fi

if [ "$(git -C "$SRC_DIR" rev-parse -q --verify HEAD 2>/dev/null || true)" != "$LLVM_COMMIT" ]; then
  echo "Fetching LLVM commit $LLVM_COMMIT from $LLVM_URL..."
  git -C "$SRC_DIR" fetch --depth 1 origin "$LLVM_COMMIT"
  git -C "$SRC_DIR" checkout -q --detach FETCH_HEAD
fi

NCPUS=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)
DEFAULT_JOBS=$(( NCPUS > 4 ? NCPUS - 4 : NCPUS ))
JOBS="${JOBS:-$DEFAULT_JOBS}"
LINK_JOBS="${LINK_JOBS:-4}"

# Clear any stale stamp before rebuilding so an interrupted build cannot look complete on retry.
rm -f "$STAMP_FILE"

"$CMAKE_BIN" -G Ninja \
  -S "$SRC_DIR/llvm" \
  -B "$BUILD_DIR" \
  -DCMAKE_MAKE_PROGRAM="$NINJA_BIN" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_TARGETS_TO_BUILD=Hexagon \
  -DLLVM_ENABLE_PROJECTS="clang;lld" \
  -DLLVM_DEFAULT_TARGET_TRIPLE=hexagon-unknown-unknown-elf \
  -DLLVM_INCLUDE_TESTS=OFF \
  -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF \
  -DLLVM_ENABLE_ZLIB=OFF \
  -DLLVM_ENABLE_ZSTD=OFF \
  -DLLVM_ENABLE_LIBXML2=OFF \
  -DLLVM_ENABLE_TERMINFO=OFF \
  -DCLANG_ENABLE_CIR=OFF \
  -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
  -DLLVM_PARALLEL_LINK_JOBS="$LINK_JOBS"

nice -n 10 "$NINJA_BIN" -C "$BUILD_DIR" -j "$JOBS" \
  clang \
  lld \
  llvm-mc \
  llvm-readelf \
  llvm-objdump \
  llvm-nm \
  llvm-ar \
  clang-resource-headers

if ! has_required_tools; then
  echo "error: build completed but expected Hexagon LLVM tools are missing in $BIN_DIR" >&2
  exit 1
fi

printf '%s\n' "$LLVM_COMMIT" > "$STAMP_FILE"
print_done
