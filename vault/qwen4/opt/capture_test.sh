#!/usr/bin/env bash
# LLAMA_GRAPH_CAPTURE_ON_CHANGE=64: no direct warmup pass after a graph shape change in the prefill. md5 and prefill.
Q=$MODELS_DIR/qwen4; D=$Q/results
until grep -q "MTP TAIL TEST DONE" $D/perf_1m.txt; do sleep 3; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
( cd $Q/llama-p2p && cmake --build build --target llama-server -j 8 > build_t18.log 2>&1; echo "EXIT $?" >> build_t18.log )
grep -q "EXIT 0" $Q/llama-p2p/build_t18.log || { echo "BUILD FAILED $(grep -m2 'error' $Q/llama-p2p/build_t18.log | cut -c1-160)" >> $D/perf_1m.txt; exit 1; }
[ -e $Q/bin_wip_t18 ] || cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t18
B=$Q/bin_wip_t18
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64"
echo "--- capture on change $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt
echo "# t6 -ub 256 ctx 1M + capture (ref 4924 / 5468, md5 23b44d79 / 827f35bd)" >> $D/perf_1m.txt; CFGS=tnsx PBIN=$B XENV="$X" $Q/perf_1m.sh
echo "# t7 -ub 512 ctx 400K + tail + capture (ref with tail 5999 / 6742, md5 5438c7a8 / 71cd8bd5)" >> $D/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384" XARGS="-ub 512" $Q/perf_1m.sh
echo "CAPTURE TEST DONE" >> $D/perf_1m.txt
