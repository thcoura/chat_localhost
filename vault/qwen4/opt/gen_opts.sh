#!/usr/bin/env bash
# generation options at 977K on the tensor t16 settings (4 lanes, compact pooled keys), NGEN generated tokens:
# each entry of OPTS is an environment setting to try, "ref" runs the plain t16. Same output required (md5 cc7e71c4
# with 3000 tokens).
Q=$MODELS_DIR/qwen4
T16="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1 LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=4"
i=0
for o in ${OPTS:-LLAMA_MTP_MERGE=1 ref}; do
  i=$((i+1)); x=$o; [ "$o" = ref ] && x=""
  SBIN=${SBIN:-$Q/bin_wip_t40_ur} RUNS="l3_s1x" SFX=_go$(echo "$o" | tr -c 'A-Za-z0-9\n' '_' | cut -c1-28)_$i NGEN=${NGEN:-3000} XE="$T16 $x" $Q/opt/split977.sh
done
echo "[$(date +%T)] GEN OPTS DONE" >> $Q/results/pp977.txt
