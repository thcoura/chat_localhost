#!/usr/bin/env bash
# small strided copies as a kernel (GGML_CUDA_SMALL_COPY_2D_KERNEL, default on): tests, md5 and prefill on t6 and t7
Q=$MODELS_DIR/qwen4; D=$Q/results
( cd $Q/llama-p2p && cmake --build build --target llama-server test-backend-ops -j 8 > build_t15.log 2>&1; echo "EXIT $?" >> build_t15.log )
grep -q "EXIT 0" $Q/llama-p2p/build_t15.log || { echo "BUILD FAILED" >> $D/perf_1m.txt; exit 1; }
[ -e $Q/bin_wip_t15 ] || cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t15
B=$Q/bin_wip_t15
( cd $Q/llama-p2p; for op in CPY CONT DUP; do echo "== $op: $(CUDA_VISIBLE_DEVICES=0 timeout 600 build/bin/test-backend-ops test -o $op -b CUDA0 2>&1 | grep -E 'tests passed|FAIL' | sort | uniq -c | tail -2 | tr '\n' ' ')"; done ) > $D/copy2d_tests.txt 2>&1
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1"
echo "--- small 2D copies as a kernel $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg) tests: $(cat $D/copy2d_tests.txt | tr '\n' ' ')" >> $D/perf_1m.txt
echo "# t6 -ub 256 ctx 1M (ref 4975 / 5478, md5 23b44d79 / 827f35bd)" >> $D/perf_1m.txt; CFGS=tnsx PBIN=$B XENV="$X" $Q/perf_1m.sh
echo "# t7 -ub 512 ctx 400K (ref 5667 / 6328, md5 5438c7a8 / 71cd8bd5)" >> $D/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128" XARGS="-ub 512" $Q/perf_1m.sh
echo "COPY2D TEST DONE" >> $D/perf_1m.txt
