#!/usr/bin/env bash
# Qwen 3.8 flags missing in the Qwen4 tensor config: FA GQA ncols2=2 and -b 8192 (waits for the running build)
Q=$MODELS_DIR/qwen4
until grep -qE "^EXIT" $Q/llama-p2p/build_q8pad.log; do sleep 5; done
export PBIN=$Q/bin_wip_fus5 CFGS=tnsx
echo "--- TENSOR exact: base vs GQA_NCOLS2=2 vs -b 8192 (flags do Qwen 3.8) $(date +%T)" >> $Q/results/perf_1m.txt
XENV= XARGS= $Q/perf_1m.sh
XENV=GGML_CUDA_FATTN_GQA_NCOLS2=2 XARGS= $Q/perf_1m.sh
XENV= XARGS="-b 8192" $Q/perf_1m.sh
echo "Q38 FLAGS DONE" >> $Q/results/perf_1m.txt
