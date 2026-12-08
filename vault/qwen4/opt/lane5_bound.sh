#!/usr/bin/env bash
# what would a 5th lane give at 977K? It does not fit next to the MTP context, so both runs go without it (NMX=0):
# 5 lanes against 4 lanes, tensor t16 settings (compact pooled keys). Prefill speed only. LNS: lane counts.
Q=$MODELS_DIR/qwen4
T16="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1 LLAMA_KPOOL_COMPACT=1"
for l in ${LNS:-5 4}; do
  SBIN=${SBIN:-$Q/bin_wip_t41_ur} RUNS="l3_s1x" SFX=_l${l}nomtp16 NMX=0 XE="$T16 LLAMA_SPLIT_LANES=$l" $Q/opt/split977.sh
done
echo "[$(date +%T)] LANE5 BOUND DONE" >> $Q/results/pp977.txt
