#!/usr/bin/env bash
# change 1 regression, repeat of the 977K run (the first one got 3 foreign requests on slots 1-3 and failed with HTTP 500)
Q=$MODELS_DIR/qwen4; B=$Q/bin_wip_t44_ur
T16="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1 LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=4"
SBIN=$B RUNS=l3_s1x SFX=_c1_t44_maxseqs1_r2 NGEN=3000 XE="$T16 LLAMA_MTP_MERGE=1 LLAMA_MTP_MERGE_MAX_SEQS=1" $Q/opt/split977.sh
echo "977K DONE $(date +%T)"
