#!/usr/bin/env bash
# Goal queue 4: host time per ubatch (LLAMA_UBATCH_TRACE) on tensor t9 variant ur, -ub 512, context 400K, 121K + 300K prompts
Q=$MODELS_DIR/qwen4; D=$Q/results; B=$Q/bin_wip_t21_ur
until grep -q "GQ3 DONE" $D/pp977.txt; do sleep 5; done
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
for i in $(seq 1 240); do awk "BEGIN{exit !($(cut -d' ' -f1 /proc/loadavg) < 3.0)}" && break; sleep 5; done
echo "# ubatch trace -ub 512 ctx 400K load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt
CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U LLAMA_UBATCH_TRACE=1" XARGS="-ub 512" $Q/perf_1m.sh
cp $D/server_perf_tnsx.log $D/server_ubt_t9ur.log 2>/dev/null
echo "[$(date +%T)] GQ4 DONE" >> $D/pp977.txt
