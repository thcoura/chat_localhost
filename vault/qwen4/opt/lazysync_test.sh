#!/usr/bin/env bash
# GGML_SCHED_REALLOC_LAZY_SYNC=1 (the scheduler waits for its backends on a graph reallocation only when a compute
# buffer is really freed) at 977K, tensor t14 settings, 3 lanes: on twice (a race would show as a different output),
# then off, same binary. Same output required (md5 1c3d8e64).
Q=$MODELS_DIR/qwen4
for v in ${VS:-1 1 0}; do
  n=$(grep -c "s977_l3_s1x_lsync$v prompt_n" $Q/results/pp977.txt)
  SBIN=${SBIN:-$Q/bin_wip_t39_ur} RUNS="l3_s1x" SFX=_lsync$v XE="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=$v" $Q/opt/split977.sh
done
echo "[$(date +%T)] LAZYSYNC TEST DONE" >> $Q/results/pp977.txt
