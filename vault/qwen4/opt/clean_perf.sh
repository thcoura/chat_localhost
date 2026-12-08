#!/usr/bin/env bash
# 121K/300K tensor exact: base vs full (topk64 + q8 producers + slot cache), alternated
Q=$MODELS_DIR/qwen4; export PBIN=$Q/bin_wip_slotc CFGS=tnsx
echo "--- TENSOR exact: base vs full(topk64+q8prod+slotcache) ABAB $(date +%T)" >> $Q/results/perf_1m.txt
for r in 1 2; do
  echo "# base r$r load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt; XENV="GGML_META_SLOT_CACHE=0" $Q/perf_1m.sh
  echo "# full r$r load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt; XENV="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1" $Q/perf_1m.sh
done
echo "CLEAN PERF DONE" >> $Q/results/perf_1m.txt
