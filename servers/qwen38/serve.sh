#!/usr/bin/env bash
# Qwen3.8-27B UD-Q3_K_XL server, production configuration v14 (2026-12-04 16:25).
# Source: servers/qwen38/llama.cpp (llama.cpp 6d8a888 + patches/qwen38_v14.diff), built by servers/qwen38/build.sh.
# Tensor split over the two GPUs with the P2P Q8 all-reduce, MTP draft of 3 tokens, FlashAttention with fused KV
# dequant and positional mask, overlap between ubatches, 4 slots sharing 675840 tokens of KV q4_0, YaRN.
# Idle slots stay in the KV and are saved to the RAM cache before they are cleared.
# The original script with its version history is vault/production/serve_qwen38_exp.sh.
# Measured numbers: servers/qwen38/README.md.
#
# Environment (all optional):
#   MODELS_DIR     folder with the GGUF files (default: <repo>/models)
#   MODEL          GGUF file (default: the UD-Q3_K_XL file under MODELS_DIR/Qwen3.8-27B-GGUF)
#   QWEN38_BIN_DIR folder with llama-server and its libraries (default: servers/qwen38/bin)
#   CTX            total context shared by the 4 slots (default 675840, YaRN scale = CTX / 262144)
#   PORT, HOST     listen address (default 8080, 0.0.0.0)
# Extra arguments are passed to llama-server.
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
MODELS_DIR=${MODELS_DIR:-$REPO_ROOT/models}
BIN=${QWEN38_BIN_DIR:-$HERE/bin}
MODEL=${MODEL:-$(ls "$MODELS_DIR"/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf 2>/dev/null | head -1)}
CTX=${CTX:-675840}
PORT=${PORT:-8080}
HOST=${HOST:-0.0.0.0}
NATIVE=262144
SCALE=$(python3 -c "print(round($CTX/$NATIVE, 4))")
[ -x "$BIN/llama-server" ] || { echo "qwen38: $BIN/llama-server not found, run: ./install.sh --stage build" >&2; exit 1; }
[ -n "$MODEL" ] && [ -f "$MODEL" ] || { echo "qwen38: model not found under $MODELS_DIR/Qwen3.8-27B-GGUF (run: ./install.sh --stage models, or set MODELS_DIR)" >&2; exit 1; }

export LD_LIBRARY_PATH=$BIN
export GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216
export GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000
export LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1 GGML_CUDA_FATTN_GQA_NCOLS2=2
export GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512

echo "QWEN38 v14 ctx=$CTX tensor+MTP3+posmask+lanes model=$MODEL"

exec "$BIN/llama-server" \
  -m "$MODEL" \
  --alias qwen3.8-27b \
  --jinja \
  --chat-template-file "$HERE/qwen38_template.jinja" \
  -c "$CTX" \
  -np 4 --kv-unified \
  -ngl 999 \
  -sm tensor \
  -fa on \
  -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0 \
  -b 8192 \
  --cache-ram 32768 --no-cache-idle-slots \
  --rope-scaling yarn --rope-scale "$SCALE" --yarn-orig-ctx "$NATIVE" \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --host "$HOST" --port "$PORT" \
  "$@"
