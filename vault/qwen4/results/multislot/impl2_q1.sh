#!/usr/bin/env bash
# implementation round 2, queue 1: bases with bin_wip_t45_ur (LLAMA_MTP_MERGE_MAX_SEQS=1), then step 1b proxy
# (LLAMA_KPOOL_AFFINE=0 at 977K, single request). Each step waits for the previous one by its exit.
Q=$MODELS_DIR/qwen4; R=$Q/results/multislot; M=$Q/opt/multislot
say() { echo "[$(date +%T)] $*"; }
FA="--round2 --save-text --progress --stagger1 2 --stagger2 0.5"
for spec in "i2b1 4" "i2b2 4" "i2b1 1"; do
  set -- $spec
  say "ms_full $1 n=$2 start"
  FULL_ARGS="$FA" BIN=$Q/bin_wip_t45_ur $M/ms_full_run.sh $1 $2 BIN=$Q/bin_wip_t45_ur LLAMA_MTP_MERGE_MAX_SEQS=1 -- > $R/full_$1_n$2.out 2>&1
  say "ms_full $1 n=$2 exit $? done=$(cat $R/full_$1_n$2.done 2>/dev/null)"
  pgrep -x llama-server >/dev/null && { say "server still running after the run, queue stopped"; exit 1; }
done
B=$Q/bin_wip_t45_ur
T16="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1 LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=4"
say "977K affine0 start"
SBIN=$B RUNS=l3_s1x SFX=_i2_t45_affine0 NGEN=3000 XE="$T16 LLAMA_MTP_MERGE=1 LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_RBUDGET_CANDIDATES=1 LLAMA_KPOOL_AFFINE=0" $Q/opt/split977.sh
say "977K affine0 done: $(grep _i2_t45_affine0 $Q/results/pp977.txt | tail -2 | tr '\n' ' ')"
say "QUEUE1 DONE"
