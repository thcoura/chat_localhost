#!/usr/bin/env bash
# impl3: standard 977K measurement (3000 tokens) of the binary BIN, then state_func (compact on vs off) on it
Q=$MODELS_DIR/qwen4; B=${BIN:?}; TAG=${TAG:?}
say() { echo "[$(date +%T)] $*"; }
T16="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1 LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=4"
for s in ${STEPS:-reg state}; do
  case $s in
    reg) say "977K start"
      SBIN=$B RUNS=l3_s1x SFX=_i3_${TAG} NGEN=3000 XE="$T16 LLAMA_MTP_MERGE=1 LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_RBUDGET_CANDIDATES=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 ${XSW:-}" $Q/opt/split977.sh
      say "977K done: $(grep "_i3_${TAG} prompt_n" $Q/results/pp977.txt | tail -1 | cut -c1-360)";;
    state) say "state_func start"
      SBIN=$B XF="LLAMA_MTP_MERGE=1 LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 ${XSW:-}" XARGS="--spec-draft-sampling probabilistic" $Q/opt/state_func.sh
      say "state_func done";;
  esac
  pgrep -x llama-server >/dev/null && { say "server still running, queue stopped"; exit 1; }
done
say "QUEUE DONE"
