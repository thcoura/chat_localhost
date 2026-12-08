#!/usr/bin/env bash
# selection chunk of the indexer (LLAMA_QSA_SEL_CHUNK, tokens scored and selected at once) against lanes at 977K,
# tensor t15: the score and top-k scratch of a chunk is per lane, so a smaller chunk may let a 4th lane fit.
# CASES: "<lanes>:<chunk>" list.
Q=$MODELS_DIR/qwen4
T15="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1"
for c in ${CASES:-4:64 3:64}; do
  l=${c%%:*}; k=${c##*:}
  SBIN=${SBIN:-$Q/bin_wip_t39_ur} RUNS="l3_s1x" SFX=_l${l}c$k XE="$T15 LLAMA_SPLIT_LANES=$l LLAMA_QSA_SEL_CHUNK=$k" $Q/opt/split977.sh
done
echo "[$(date +%T)] CHUNK LANE SWEEP DONE" >> $Q/results/pp977.txt
