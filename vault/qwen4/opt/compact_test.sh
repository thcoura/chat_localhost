#!/usr/bin/env bash
# LLAMA_KPOOL_COMPACT=1 (the pooled keys of the indexer in a table of their own, one row per pool instead of half of
# every cell's row: ~540 MiB less per GPU at 1M context) at 977K, tensor t15: 3 lanes (same output required,
# md5 1c3d8e64) and then the 4th lane that the freed memory should allow. LANES: list of lane counts.
Q=$MODELS_DIR/qwen4
T15="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1"
for l in ${LANES:-3 4}; do
  SBIN=${SBIN:-$Q/bin_wip_t40_ur} RUNS="l3_s1x" SFX=_cp$l NGEN=${NGEN:-512} XE="$T15 LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=$l ${XE2:-}" $Q/opt/split977.sh
done
echo "[$(date +%T)] COMPACT TEST DONE" >> $Q/results/pp977.txt
