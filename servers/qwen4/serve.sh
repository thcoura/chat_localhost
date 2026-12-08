#!/usr/bin/env bash
# Qwen4-35B-A3B UD-Q3_K_XL server, production configuration of 2026-12-08 (binary m88, --lazy-mode off).
# Source: servers/qwen4/llama.cpp (fork 7c6bb9d11 on llama.cpp v1.1.1), built by servers/qwen4/build.sh.
# Tensor split over the two GPUs, 4 slots sharing 1048576 tokens of KV q4_0, MTP draft of 1 token, -ub 512.
# Every switch below is described in vault/qwen4/RESULTADOS_QWEN4.md. The original script with its full
# history is vault/production/serve_qwen4_exp.sh. Measured numbers: servers/qwen4/README.md.
#
# Environment (all optional):
#   MODELS_DIR   folder with the GGUF files (default: <repo>/models)
#   MODEL        first GGUF shard (default: the UD-Q3_K_XL shard under MODELS_DIR)
#   QWEN4_BIN_DIR folder with llama-server and its libraries (default: servers/qwen4/bin)
#   CTX          total context shared by the 4 slots (default 1048576)
#   PORT, HOST   listen address (default 8080, 0.0.0.0)
#   QCPU         logical CPUs for the server (default 14,15, where every measurement ran: the two fastest cores
#                of the i9-14900K). QCPU= (empty) leaves the server unpinned. Change it on another CPU.
#   CTXGUARD     1 (default) refuses with HTTP 400 a request that does not fit the remaining shared context
#   GENPROMPTUB  prompt chunks of 512 tokens per round while other slots generate (default 1)
# Extra arguments are passed to llama-server.
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
MODELS_DIR=${MODELS_DIR:-$REPO_ROOT/models}
BIN=${QWEN4_BIN_DIR:-$HERE/bin}
MODEL=${MODEL:-$MODELS_DIR/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf}
CTX=${CTX:-1048576}; PORT=${PORT:-8080}; HOST=${HOST:-0.0.0.0}
[ -x "$BIN/llama-server" ] || { echo "qwen4: $BIN/llama-server not found, run: ./install.sh --stage build" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "qwen4: model not found: $MODEL (run: ./install.sh --stage models, or set MODELS_DIR)" >&2; exit 1; }
export LD_LIBRARY_PATH=$BIN
export LLAMA_KPOOL_RESERVE_SEQS=1 LLAMA_MTP_DEVICE_WAIT=1 LLAMA_MTP_EARLY=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 \
  LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512 \
  LLAMA_KPOOL_NEW_CHUNK=4096 LLAMA_MTP_N_CTX=65536 LLAMA_MTP_KV_WINDOW=16384 \
  GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 \
  GGML_CUDA_AR_Q8_BLOCK=0 LLAMA_SPLIT_OVERLAP=1 GGML_META_EVENTS=1 GGML_CUDA_GDN_MMA_RELAX=1 \
  LLAMA_KV_PAD_GEOM=16 LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 \
  GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 \
  LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200 \
  GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64 \
  GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384 \
  LLAMA_SPLIT_LANES=4 LLAMA_QSA_SPLIT_INDEXER=2 LLAMA_KPOOL_COMPACT=1 \
  GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1 LLAMA_TNS_LAZY_LOGITS=1 LLAMA_MTP_MERGE=1 \
  LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1 \
  LLAMA_LANE_MIXED=1 LLAMA_MTP_PROMPT_TAIL_SEQ=1 LLAMA_MIXED_ASYNC=1 GGML_CUDA_AR_KERNEL_GPU_WAIT=1 \
  LLAMA_SERVER_PROMPT_ORDER=1 LLAMA_SERVER_CTX_GUARD=${CTXGUARD:-1} LLAMA_SERVER_GEN_PROMPT_UB=${GENPROMPTUB:-1} \
  LLAMA_SPLIT_GEN_ALONE=8 GGML_META_LANE_SEQ=1 LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1 \
  GGML_SCHED_INPUT_PACK=1 GGML_BACKEND_SYNC_SKIP_IDLE=1 LLAMA_PLE_PREFETCH_SKIP_SMALL=16 LLAMA_HOST_READ_EVENT_SMALL_UBATCH=16 \
  LLAMA_RBUDGET_CANDIDATES=1 GGML_CUDA_GDN_PROLOGUE=1 GGML_CUDA_SSM_CONV_STATE=1
echo "QWEN4 m88 ctx=$CTX tensor split, 4 lanes, MTP1 (rejection-sampled drafts), -ub 512, multi-agent switches"
QCPU=${QCPU-14,15}
exec ${QCPU:+taskset -c $QCPU} "$BIN/llama-server" -m "$MODEL" --alias qwen4-35b-a3b --jinja -c "$CTX" -np 4 --kv-unified -ngl 999 \
  -sm tensor -ub 512 -fa on -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-sampling probabilistic -ctkd q4_0 -ctvd q4_0 --backend-sampling \
  --cache-ram 32768 --no-cache-idle-slots --lazy-mode off \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host "$HOST" --port "$PORT" "$@"
