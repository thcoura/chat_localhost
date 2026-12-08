#!/usr/bin/env bash
# mixed wire: Q8 only for ffn_moe_out, BF16 for attention outputs (tensor t4), 121K/300K
Q=$MODELS_DIR/qwen4; export CFGS=tnsx PBIN=$Q/bin_wip_q8name
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1"
echo "--- TENSOR t4 mixed AR wire (Q8 ffn_moe_out only) 121K/300K $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt
echo "# q8moe" >> $Q/results/perf_1m.txt; XENV="$X GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 GGML_CUDA_AR_Q8_NAME=ffn_moe_out" $Q/perf_1m.sh
echo "Q8MOE PERF DONE" >> $Q/results/perf_1m.txt
