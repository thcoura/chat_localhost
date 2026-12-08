#!/usr/bin/env bash
# -ub 512 on tensor t6 at 1M context: does it load, and prefill 121K/300K against -ub 256
Q=$MODELS_DIR/qwen4
( cd $Q/llama-p2p && cmake --build build --target test-backend-ops llama-server -j 8 > build_t7.log 2>&1; echo "EXIT $?" >> build_t7.log )
grep -q "EXIT 0" $Q/llama-p2p/build_t7.log || { echo "BUILD FAILED" >> $Q/results/perf_1m.txt; exit 1; }
[ -e $Q/bin_wip_t7 ] || cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t7
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1"
echo "--- TENSOR t6 -ub 512 at 1M ctx $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt
echo "# t6 -ub 256 (bin_wip_t7, sample 4096)" >> $Q/results/perf_1m.txt; CFGS=tnsx PBIN=$Q/bin_wip_t7 XENV="$X" $Q/perf_1m.sh
echo "# t6 -ub 512" >> $Q/results/perf_1m.txt; CFGS=tnsx PBIN=$Q/bin_wip_t7 XENV="$X" XARGS="-ub 512" $Q/perf_1m.sh
echo "UB512 TEST DONE" >> $Q/results/perf_1m.txt
