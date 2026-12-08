#!/usr/bin/env bash
# LLAMA_QSA_SEL_CHUNK=256 with -ub 512: same md5 as the single pass at 400K ctx (5438c7a8 / 1613e01c), then load at 1M
Q=$MODELS_DIR/qwen4
until grep -q "UB512 CTX400K DONE" $Q/results/perf_1m.txt; do sleep 3; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
( cd $Q/llama-p2p && cmake --build build --target llama-server -j 8 > build_t8.log 2>&1; echo "EXIT $?" >> build_t8.log )
grep -q "EXIT 0" $Q/llama-p2p/build_t8.log || { echo "BUILD FAILED" >> $Q/results/perf_1m.txt; exit 1; }
[ -e $Q/bin_wip_t8 ] || cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t8
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1"
echo "--- TENSOR t6 -ub 512 + LLAMA_QSA_SEL_CHUNK=256 $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt
echo "# ctx 400K -ub 512 chunk 256 (ref md5 5438c7a8 / 1613e01c)" >> $Q/results/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$Q/bin_wip_t8 XENV="$X LLAMA_QSA_SEL_CHUNK=256" XARGS="-ub 512" $Q/perf_1m.sh
echo "# ctx 1M -ub 512 chunk 256" >> $Q/results/perf_1m.txt; CFGS=tnsx PBIN=$Q/bin_wip_t8 XENV="$X LLAMA_QSA_SEL_CHUNK=256" XARGS="-ub 512" $Q/perf_1m.sh
echo "SELCHUNK TEST DONE" >> $Q/results/perf_1m.txt
