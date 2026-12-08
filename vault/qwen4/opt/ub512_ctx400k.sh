#!/usr/bin/env bash
# potential of -ub 512 on tensor t6 where it fits: context 400K, prefill 121K/300K against -ub 256 in the same context
Q=$MODELS_DIR/qwen4
until grep -q "UB512 TEST DONE" $Q/results/perf_1m.txt; do sleep 3; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1"
echo "--- TENSOR t6 -ub 512 vs 256 at 400K ctx $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt
echo "# ctx 400K -ub 512" >> $Q/results/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$Q/bin_wip_t7 XENV="$X" XARGS="-ub 512" $Q/perf_1m.sh
echo "# ctx 400K -ub 256" >> $Q/results/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$Q/bin_wip_t7 XENV="$X" $Q/perf_1m.sh
echo "UB512 CTX400K DONE" >> $Q/results/perf_1m.txt
