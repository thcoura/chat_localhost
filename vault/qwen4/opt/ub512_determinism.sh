#!/usr/bin/env bash
# is -ub 512 deterministic, and does the chunked selection or the all-reduce overlap change its output? ctx 400K
Q=$MODELS_DIR/qwen4; B=$Q/bin_wip_t9
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1"
echo "--- -ub 512 determinism at 400K ctx $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt
for rep in 1 2; do
  echo "# A$rep single pass, AR overlap 4" >> $Q/results/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X" XARGS="-ub 512" $Q/perf_1m.sh
  echo "# B$rep sel chunk 256, AR overlap 4" >> $Q/results/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X LLAMA_QSA_SEL_CHUNK=256" XARGS="-ub 512" $Q/perf_1m.sh
  echo "# C$rep single pass, AR overlap 1" >> $Q/results/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X GGML_META_AR_OVERLAP=1" XARGS="-ub 512" $Q/perf_1m.sh
done
echo "DETERMINISM DONE" >> $Q/results/perf_1m.txt
