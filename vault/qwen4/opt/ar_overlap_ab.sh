#!/usr/bin/env bash
# GGML_META_AR_OVERLAP 4 (current) vs 8 vs 2 at 121K/300K, tensor t3 + lane reuse
Q=$MODELS_DIR/qwen4; export CFGS=tnsx PBIN=$Q/bin_wip_lanereuse
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1"
echo "--- TENSOR t4 GGML_META_AR_OVERLAP 8 / 2 (4 = lr1 above) $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt
echo "# ov8" >> $Q/results/perf_1m.txt; XENV="$X GGML_META_AR_OVERLAP=8" $Q/perf_1m.sh
echo "# ov2" >> $Q/results/perf_1m.txt; XENV="$X GGML_META_AR_OVERLAP=2" $Q/perf_1m.sh
echo "AR OVERLAP DONE" >> $Q/results/perf_1m.txt
