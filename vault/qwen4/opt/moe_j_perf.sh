#!/usr/bin/env bash
# MoE column tile at 150 % / 200 % of the average tokens per expert, in the real prefill: md5 and tok/s on t8
Q=$MODELS_DIR/qwen4; D=$Q/results; B=$Q/bin_wip_t19
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
echo "--- MoE column tile scale $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt
echo "# t8 -ub 512 ctx 400K, J scale 150 (ref 6980 / 7512, md5 5438c7a8 / 71cd8bd5)" >> $D/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U GGML_CUDA_MMQ_ID_J_SCALE=150" XARGS="-ub 512" $Q/perf_1m.sh
echo "# t8 -ub 512 ctx 400K, J scale 200" >> $D/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U GGML_CUDA_MMQ_ID_J_SCALE=200" XARGS="-ub 512" $Q/perf_1m.sh
echo "# t8 -ub 256 ctx 1M, J scale 150 (ref 5475 / 5701, md5 23b44d79 / 827f35bd)" >> $D/perf_1m.txt; CFGS=tnsx PBIN=$B XENV="$X GGML_CUDA_MMQ_ID_J_SCALE=150" $Q/perf_1m.sh
echo "# t8 -ub 256 ctx 1M, J scale 200" >> $D/perf_1m.txt; CFGS=tnsx PBIN=$B XENV="$X GGML_CUDA_MMQ_ID_J_SCALE=200" $Q/perf_1m.sh
echo "MOE J PERF DONE" >> $D/perf_1m.txt
