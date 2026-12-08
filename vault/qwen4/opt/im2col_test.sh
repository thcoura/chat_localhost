#!/usr/bin/env bash
# flat im2col kernel (build t24): operator tests against the CPU, then md5 of the tensor prefill at context 400K
Q=$MODELS_DIR/qwen4; D=$Q/results; O=$D/im2col_test.txt; : > $O
cd $Q/llama-p2p
for op in IM2COL IM2COL_3D; do
  echo "test $op: $(CUDA_VISIBLE_DEVICES=0 timeout 600 build/bin/test-backend-ops test -o $op -b CUDA0 2>&1 | grep -E 'tests passed|FAIL' | sort | uniq -c | tail -3 | tr '\n' ' ' | cut -c1-160)" >> $O
done
echo "test IM2COL with the flat kernel off: $(GGML_CUDA_IM2COL_FLAT=0 CUDA_VISIBLE_DEVICES=0 timeout 600 build/bin/test-backend-ops test -o IM2COL -b CUDA0 2>&1 | grep -E 'tests passed|FAIL' | sort | uniq -c | tail -2 | tr '\n' ' ' | cut -c1-160)" >> $O
rm -rf $Q/bin_wip_t24 $Q/bin_wip_t24_ur; cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t24
BASE=$Q/bin_wip_t24 $Q/opt/build_mmq_variant.sh ur -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1 > $D/build_mmq_ur_t24.log 2>&1
grep -q "VARIANT ur BUILD DONE" $D/build_mmq_ur_t24.log || { echo "variant build failed" >> $O; exit 1; }
B=$Q/bin_wip_t24_ur
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
echo "--- im2col flat (build t24 ur) $(date +%T), ref md5 5438c7a8 / 71cd8bd5" >> $D/perf_1m.txt
for f in 1 0; do
  echo "# im2col flat $f, 2 lanes, -ub 512 ctx 400K load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt
  CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U GGML_CUDA_IM2COL_FLAT=$f" XARGS="-ub 512" $Q/perf_1m.sh
done
echo "IM2COL TEST DONE" >> $D/perf_1m.txt
