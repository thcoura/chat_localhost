#!/usr/bin/env bash
# how the draft token is sampled (--spec-draft-sampling greedy | probabilistic) at 977K with temperature TEMP (default
# 1, seed SEED), tensor t16, NGEN generated tokens: greedy accepts the draft when the target's sample matches it,
# probabilistic samples the draft and verifies by rejection (same output distribution, other tokens for a given seed).
Q=$MODELS_DIR/qwen4
export TEMP=${TEMP:-1} SEED=${SEED:-7}
T16="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1 LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=4"
for m in ${MODES:-probabilistic greedy}; do
  SBIN=${SBIN:-$Q/bin_wip_t42_ur} RUNS="l3_s1x" SFX=_ss_${m}_t$TEMP NGEN=${NGEN:-3000} PA="-ub 512 --backend-sampling --spec-draft-sampling $m" XE="$T16" $Q/opt/split977.sh
done
echo "[$(date +%T)] SPEC SAMPLING DONE" >> $Q/results/pp977.txt
