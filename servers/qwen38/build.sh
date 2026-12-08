#!/usr/bin/env bash
# build.sh: builds the Qwen 3.8 server from servers/qwen38/llama.cpp and copies the result to servers/qwen38/bin.
# The source is made by "./install.sh --stage sources" (upstream base commit + patches/qwen38_v14.diff).
# Same CMake options as the production binary (bin_v14): CUDA, sm_120, all FlashAttention KV types, NCCL.
#
# Environment (all optional):
#   BUILD_JOBS       parallel jobs (default: number of CPUs)
#   CUDA_HOME        CUDA toolkit (default /usr/local/cuda-13.5, then /usr/local/cuda)
#   QWEN38_BUILD_DIR build directory (default servers/qwen38/build)
#   QWEN38_BIN_DIR   output directory (default servers/qwen38/bin)
#   BUILD_TARGETS    CMake targets (default llama-server)
#   DRY_RUN=1        print the commands only
# The version string is fixed to the fork (LLAMA_BUILD_NUMBER/LLAMA_BUILD_COMMIT), otherwise CMake would take
# them from the git history of this repository. The configure step downloads the prebuilt web UI from Hugging Face
# (tag b<build number>, else "latest"), as the original builds did. The API does not need it.
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
SRC=$HERE/llama.cpp
BUILD=${QWEN38_BUILD_DIR:-$HERE/build}
BIN=${QWEN38_BIN_DIR:-$HERE/bin}
JOBS=${BUILD_JOBS:-$(nproc)}
TARGETS=${BUILD_TARGETS:-llama-server}
if [ -z "${CUDA_HOME:-}" ]; then
  for c in /usr/local/cuda-13.5 /usr/local/cuda; do [ -x "$c/bin/nvcc" ] && { CUDA_HOME=$c; break; }; done
fi
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}

run() { echo "+ $*"; [ "${DRY_RUN:-0}" = 1 ] || "$@"; }
lock_get() { sed -n "s/^$1=//p" "$HERE/SOURCE.lock" | head -1; }

if [ "${DRY_RUN:-0}" != 1 ]; then
  [ -f "$SRC/CMakeLists.txt" ] || { echo "qwen38 build: source missing at $SRC, run: ./install.sh --stage sources" >&2; exit 1; }
  [ -x "$CUDA_HOME/bin/nvcc" ] || { echo "qwen38 build: nvcc not found in $CUDA_HOME (set CUDA_HOME or run ./install.sh --stage cuda)" >&2; exit 1; }
fi

echo "qwen38 build: src=$SRC build=$BUILD bin=$BIN jobs=$JOBS cuda=$CUDA_HOME"
run cmake -S "$SRC" -B "$BUILD" -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_CUDA_NCCL=ON \
  -DLLAMA_BUILD_NUMBER="$(lock_get BUILD_NUMBER)" -DLLAMA_BUILD_COMMIT="$(lock_get BASE_COMMIT | cut -c1-7)" \
  -DLLAMA_BUILD_TESTS=OFF
# shellcheck disable=SC2086
run cmake --build "$BUILD" --target $TARGETS -j "$JOBS"
[ "${DRY_RUN:-0}" = 1 ] && { echo "+ copy $BUILD/bin to $BIN"; exit 0; }
rm -rf "$BIN.tmp"; cp -a "$BUILD/bin" "$BIN.tmp"; rm -rf "$BIN"; mv "$BIN.tmp" "$BIN"
echo "qwen38 build: done, $BIN/llama-server"
"$BIN/llama-server" --version 2>&1 | grep -E "^version|^built" || true
