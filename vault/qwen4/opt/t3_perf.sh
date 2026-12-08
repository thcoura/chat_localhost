#!/usr/bin/env bash
# 121K/300K tensor: t2 config (bin_wip_slotc) vs t3 (fast host input + scale_silu, bin_wip_scsilu)
Q=$MODELS_DIR/qwen4; export CFGS=tnsx
echo "--- TENSOR t2 vs t3 121K/300K $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt
echo "# t2" >> $Q/results/perf_1m.txt; PBIN=$Q/bin_wip_slotc XENV="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1" $Q/perf_1m.sh
echo "# t3" >> $Q/results/perf_1m.txt; PBIN=$Q/bin_wip_scsilu XENV="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1" $Q/perf_1m.sh
echo "T3 PERF DONE" >> $Q/results/perf_1m.txt
