#!/usr/bin/env bash
# does a 4th lane fit at 1M context now that the adopted graph executables free ~128 MiB? Tensor t15 settings with
# LLAMA_SPLIT_LANES=4, with the MTP draft context as it is (65536 cells) and smaller (MCTX list). 977K prompt.
Q=$MODELS_DIR/qwen4
T15="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1"
for m in ${MCTX:-65536 40960}; do
  SBIN=${SBIN:-$Q/bin_wip_t39_ur} RUNS="l3_s1x" SFX=_l4m$m XE="$T15 LLAMA_SPLIT_LANES=4 LLAMA_MTP_N_CTX=$m" $Q/opt/split977.sh
done
echo "[$(date +%T)] LANE4 FIT DONE" >> $Q/results/pp977.txt
