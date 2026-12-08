#!/usr/bin/env bash
# fewer graph shape changes: LLAMA_KV_PAD_GEOM 8 and 4 against 16 on t7 (context 400K, 121K/300K)
Q=$MODELS_DIR/qwen4; B=$Q/bin_wip_t13
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 GGML_CUDA_GRAPH_EVICT_MS=1000"
echo "--- TENSOR t7 KV_PAD_GEOM 8 / 4 at 400K ctx (ref GEOM 16: 5667 / 6328, md5 5438c7a8 / 71cd8bd5) $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt
echo "# GEOM 8" >> $Q/results/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X LLAMA_KV_PAD_GEOM=8" XARGS="-ub 512" $Q/perf_1m.sh
echo "# GEOM 4" >> $Q/results/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X LLAMA_KV_PAD_GEOM=4" XARGS="-ub 512" $Q/perf_1m.sh
echo "GEOM TEST DONE" >> $Q/results/perf_1m.txt
