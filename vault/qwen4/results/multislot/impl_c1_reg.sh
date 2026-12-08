#!/usr/bin/env bash
# change 1 regression: 977K at N=1 with the switch on (3000 tokens, temperature 0), then state_func A/B of the switch
Q=$MODELS_DIR/qwen4; B=$Q/bin_wip_t44_ur
T16="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1 LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=4"
SBIN=$B RUNS=l3_s1x SFX=_c1_t44_maxseqs1 NGEN=3000 XE="$T16 LLAMA_MTP_MERGE=1 LLAMA_MTP_MERGE_MAX_SEQS=1" $Q/opt/split977.sh
echo "977K DONE $(date +%T)"
SBIN=$B FVAR=LLAMA_MTP_MERGE_MAX_SEQS FVALS="1 0" XF="LLAMA_MTP_MERGE=1" XARGS="--spec-draft-sampling probabilistic" $Q/opt/state_func.sh
echo "STATE DONE $(date +%T)"
