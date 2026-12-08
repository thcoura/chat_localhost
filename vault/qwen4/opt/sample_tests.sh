#!/usr/bin/env bash
# sampled-pivot top-k (GGML_CUDA_TOP_K_SAMPLE=1) on tensor t5: md5 check at 121K/300K, then 977K prefill base vs sample
Q=$MODELS_DIR/qwen4; B=$Q/bin_wip_sample
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1"
echo "--- TENSOR t5 + sampled top-k 121K/300K $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt
echo "# t5 + GGML_CUDA_TOP_K_SAMPLE=1 (ref md5 23b44d79 / 827f35bd)" >> $Q/results/perf_1m.txt
CFGS=tnsx PBIN=$B XENV="$X GGML_CUDA_TOP_K_SAMPLE=1" $Q/perf_1m.sh
echo "SAMPLE PERF DONE" >> $Q/results/perf_1m.txt
PNAME=t5_base   PBIN=$B NPRED=64 $Q/opt/pp977.sh
PNAME=t5_sample PBIN=$B NPRED=64 XENV="GGML_CUDA_TOP_K_SAMPLE=1" $Q/opt/pp977.sh
echo "[$(date +%T)] SAMPLE TESTS DONE" >> $Q/results/pp977.txt
