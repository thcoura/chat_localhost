#!/usr/bin/env bash
# all-reduce wire tests on tensor t4 (121K/300K): exact BF16 through the non-blocking start/finish path, 12-bit wire,
# and the Q8 + 1 outlier wire of Qwen 3.8 in the same base
Q=$MODELS_DIR/qwen4
until grep -qE "^EXIT" $Q/llama-p2p/build_q12.log; do sleep 5; done
grep -q "EXIT 0" $Q/llama-p2p/build_q12.log || { echo "BUILD FAILED" >> $Q/results/perf_1m.txt; exit 1; }
rm -rf $Q/bin_wip_q12; cp -a $Q/llama-p2p/build/bin $Q/bin_wip_q12
export CFGS=tnsx PBIN=$Q/bin_wip_q12
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1"
echo "--- TENSOR t4 AR wire tests 121K/300K $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt
echo "# bf16_async (exact)" >> $Q/results/perf_1m.txt; XENV="$X GGML_CUDA_AR_BF16_ASYNC=1" $Q/perf_1m.sh
echo "# q12 block64"        >> $Q/results/perf_1m.txt; XENV="$X GGML_CUDA_AR_Q8_BLOCK=64 GGML_CUDA_AR_Q_BITS=12" $Q/perf_1m.sh
echo "# q8 block32 +1 outlier (fio do Qwen 3.8)" >> $Q/results/perf_1m.txt; XENV="$X GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1" $Q/perf_1m.sh
echo "WIRE TESTS DONE" >> $Q/results/perf_1m.txt
