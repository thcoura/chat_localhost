#!/usr/bin/env bash
# LLAMA_LANE_REUSE off/on at 121K/300K (tensor t3)
Q=$MODELS_DIR/qwen4
until grep -qE "^EXIT" $Q/llama-p2p/build_lanereuse.log; do sleep 5; done
grep -q "EXIT 0" $Q/llama-p2p/build_lanereuse.log || { echo "BUILD FAILED" >> $Q/results/perf_1m.txt; exit 1; }
rm -rf $Q/bin_wip_lanereuse; cp -a $Q/llama-p2p/build/bin $Q/bin_wip_lanereuse
export CFGS=tnsx PBIN=$Q/bin_wip_lanereuse
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1"
echo "--- TENSOR t3 LLAMA_LANE_REUSE off/on 121K/300K $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt
echo "# lr0" >> $Q/results/perf_1m.txt; XENV="$X" $Q/perf_1m.sh
echo "# lr1" >> $Q/results/perf_1m.txt; XENV="$X LLAMA_LANE_REUSE=1" $Q/perf_1m.sh
echo "LANE REUSE DONE" >> $Q/results/perf_1m.txt
