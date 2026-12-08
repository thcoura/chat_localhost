#!/usr/bin/env bash
# queue 5: one diagnostic run (speed not valid): graph rebuilds and host time per decode ubatch, 4 agents, t47_ur + change A
Q=$MODELS_DIR/qwen4; R=$Q/results/multislot; M=$Q/opt/multislot
echo "[$(date +%T)] diag start"
FULL_ARGS="--round2 --save-text --progress --stagger1 2 --stagger2 0.02 --ids2" $M/ms_full_run.sh diag4 4 BIN=$Q/bin_wip_t47_ur LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_HOST_TIME=1 LLAMA_GRAPH_REUSE_WHY=1 LLAMA_KPOOL_TIMING=1 -- > $R/full_diag4_n4.out 2>&1
echo "[$(date +%T)] diag exit $? done=$(cat $R/full_diag4_n4.done 2>/dev/null)"
echo "[$(date +%T)] QUEUE5 DONE"
