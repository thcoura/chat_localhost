#!/usr/bin/env bash
# build.sh: builds the Qwen4 server from servers/qwen4/llama.cpp and assembles servers/qwen4/bin.
#
# Two steps, the same as the production binary (bin_q4_m88):
#   1. CMake build of llama-server (CUDA, sm_120, all FlashAttention KV types, NCCL).
#   2. MMQ variant "ur": the Q8_0 instance of the MMQ kernels (template-instances/mmq-instance-q8_0.cu) is compiled
#      again with -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1 and libggml-cuda is linked again with that object. Every
#      production measurement used this variant. The plain library stays in build/bin.
#
# Environment (all optional):
#   BUILD_JOBS      parallel jobs (default: number of CPUs)
#   CUDA_HOME       CUDA toolkit (default /usr/local/cuda-13.5, then /usr/local/cuda)
#   QWEN4_BUILD_DIR build directory (default servers/qwen4/build)
#   QWEN4_BIN_DIR   output directory (default servers/qwen4/bin)
#   BUILD_TARGETS   CMake targets (default llama-server)
#   DRY_RUN=1       print the commands only
# The version string is fixed to the fork (LLAMA_BUILD_NUMBER/LLAMA_BUILD_COMMIT), otherwise CMake would take
# them from the git history of this repository. The configure step downloads the prebuilt web UI from Hugging Face
# (tag b<build number>, else "latest"), as the original builds did. The API does not need it.
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
SRC=$HERE/llama.cpp
BUILD=${QWEN4_BUILD_DIR:-$HERE/build}
BIN=${QWEN4_BIN_DIR:-$HERE/bin}
VAR=$HERE/build_mmq_ur
JOBS=${BUILD_JOBS:-$(nproc)}
TARGETS=${BUILD_TARGETS:-llama-server}
if [ -z "${CUDA_HOME:-}" ]; then
  for c in /usr/local/cuda-13.5 /usr/local/cuda; do [ -x "$c/bin/nvcc" ] && { CUDA_HOME=$c; break; }; done
fi
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}

run() { echo "+ $*"; [ "${DRY_RUN:-0}" = 1 ] || "$@"; }
lock_get() { sed -n "s/^$1=//p" "$HERE/SOURCE.lock" | head -1; }

[ -f "$SRC/CMakeLists.txt" ] || { echo "qwen4 build: source missing at $SRC" >&2; exit 1; }
[ "${DRY_RUN:-0}" = 1 ] || [ -x "$CUDA_HOME/bin/nvcc" ] || { echo "qwen4 build: nvcc not found in $CUDA_HOME (set CUDA_HOME or run ./install.sh --stage cuda)" >&2; exit 1; }

echo "qwen4 build: src=$SRC build=$BUILD bin=$BIN jobs=$JOBS cuda=$CUDA_HOME"
run cmake -S "$SRC" -B "$BUILD" -G "Unix Makefiles" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_CUDA_FA_ALL_QUANTS=ON -DGGML_CUDA_NCCL=ON \
  -DLLAMA_BUILD_NUMBER="$(lock_get BUILD_NUMBER)" -DLLAMA_BUILD_COMMIT="$(lock_get FORK_COMMIT | cut -c1-9)" \
  -DLLAMA_BUILD_TESTS=ON
# shellcheck disable=SC2086
run cmake --build "$BUILD" --target $TARGETS -j "$JOBS"

# --- step 2: MMQ variant ur ---
W=$BUILD/ggml/src/ggml-cuda
D=$W/CMakeFiles/ggml-cuda.dir
OBJ_REL=CMakeFiles/ggml-cuda.dir/template-instances/mmq-instance-q8_0.cu.o
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "+ (variant) nvcc <CMake flags of ggml-cuda> -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1 -c mmq-instance-q8_0.cu -o $VAR/mmq-instance-q8_0.cu.o"
  echo "+ (variant) relink libggml-cuda with that object into $VAR, copy $BUILD/bin to $BIN and put the variant library there"
  exit 0
fi
NVCC=$(sed -n 's/^CMAKE_CUDA_COMPILER:[A-Z]*=//p' "$BUILD/CMakeCache.txt")
DEF=$(sed -n 's/^CUDA_DEFINES = //p' "$D/flags.make")
INC=$(sed -n 's/^CUDA_INCLUDES = //p' "$D/flags.make")
FLG=$(sed -n 's/^CUDA_FLAGS = //p' "$D/flags.make")
[ -n "$INC" ] || INC="--options-file CMakeFiles/ggml-cuda.dir/includes_CUDA.rsp"
LIB=$(basename "$(readlink -f "$BUILD/bin/libggml-cuda.so")")
mkdir -p "$VAR"; rm -f "$VAR"/*.o "$VAR"/objects1.rsp "$VAR"/libggml-cuda.so*
cd "$W"
echo "+ nvcc (variant ur) mmq-instance-q8_0.cu"
eval "\"$NVCC\" -forward-unknown-to-host-compiler $DEF $INC $FLG -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1 -x cu -c \"$SRC/ggml/src/ggml-cuda/template-instances/mmq-instance-q8_0.cu\" -o \"$VAR/mmq-instance-q8_0.cu.o\""
sed "s#$OBJ_REL#$VAR/mmq-instance-q8_0.cu.o#" "$D/objects1.rsp" > "$VAR/objects1.rsp"
grep -q "$VAR/mmq-instance-q8_0.cu.o" "$VAR/objects1.rsp" || { echo "qwen4 build: variant object not replaced in objects1.rsp" >&2; exit 1; }
LINK=$(sed -e "s#@CMakeFiles/ggml-cuda.dir/objects1.rsp#@$VAR/objects1.rsp#" -e "s#-o [^ ]*#-o $VAR/$LIB#" "$D/link.txt")
echo "+ relink $LIB (variant ur)"
eval "$LINK"
[ -s "$VAR/$LIB" ] || { echo "qwen4 build: variant link failed" >&2; exit 1; }

rm -rf "$BIN.tmp"; cp -a "$BUILD/bin" "$BIN.tmp"; cp "$VAR/$LIB" "$BIN.tmp/$LIB"
rm -rf "$BIN"; mv "$BIN.tmp" "$BIN"
echo "qwen4 build: done, $BIN/llama-server with the MMQ variant ur ($LIB)"
"$BIN/llama-server" --version 2>&1 | grep -E "^version|^built" || true
