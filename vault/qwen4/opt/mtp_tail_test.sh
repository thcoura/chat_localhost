#!/usr/bin/env bash
# LLAMA_MTP_PROMPT_TAIL=16384: the draft skips prompt batches far from the end. md5 (lossless), acceptance, prefill.
Q=$MODELS_DIR/qwen4; D=$Q/results
( cd $Q/llama-p2p && cmake --build build --target llama-server -j 8 > build_t17.log 2>&1; echo "EXIT $?" >> build_t17.log )
grep -q "EXIT 0" $Q/llama-p2p/build_t17.log || { echo "BUILD FAILED $(grep -m2 'error' $Q/llama-p2p/build_t17.log | cut -c1-160)" >> $D/perf_1m.txt; exit 1; }
[ -e $Q/bin_wip_t17 ] || cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t17
B=$Q/bin_wip_t17
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_MTP_PROMPT_TAIL=16384"
echo "--- MTP prompt tail 16384 $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt
echo "# t6 -ub 256 ctx 1M + tail (ref 4924 / 5468, md5 23b44d79 / 827f35bd, acc 116/139 113/141, tg 233 / 222)" >> $D/perf_1m.txt; CFGS=tnsx PBIN=$B XENV="$X" $Q/perf_1m.sh
echo "# t7 -ub 512 ctx 400K + tail (ref 5708 / 6419, md5 5438c7a8 / 71cd8bd5, acc 112/142 108/147, tg 227 / 224)" >> $D/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128" XARGS="-ub 512" $Q/perf_1m.sh
echo "MTP TAIL TEST DONE" >> $D/perf_1m.txt
