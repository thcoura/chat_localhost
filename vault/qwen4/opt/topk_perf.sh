#!/usr/bin/env bash
# 121K/300K tensor exact: base vs candidates (LLAMA_TNS_TOPK=64) vs candidates + q8 producers, alternated
Q=$MODELS_DIR/qwen4; export PBIN=$Q/bin_wip_topk1 CFGS=tnsx
echo "--- TENSOR exact: base / topk64 / topk64+q8prod $(date +%T)" >> $Q/results/perf_1m.txt
for r in 1; do
  echo "# base load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt; XENV= $Q/perf_1m.sh
  echo "# topk load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt; XENV=LLAMA_TNS_TOPK=64 $Q/perf_1m.sh
  echo "# topk+prod load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt; XENV="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1" $Q/perf_1m.sh
done
echo "TOPK PERF DONE" >> $Q/results/perf_1m.txt
