#!/usr/bin/env bash
# clean A/B of the MoE column tile scale: each run waits for a quiet CPU (1-minute load below 3) and logs the load
Q=$MODELS_DIR/qwen4; D=$Q/results; B=$Q/bin_wip_t19
until grep -q "MOE J PERF DONE" $D/perf_1m.txt; do sleep 3; done
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
quiet() { for i in $(seq 1 240); do l=$(cut -d' ' -f1 /proc/loadavg); awk "BEGIN{exit !($l < 3.0)}" && return 0; sleep 5; done; return 1; }
echo "--- MoE column tile scale, quiet CPU $(date +%T)" >> $D/perf_1m.txt
for cfg in "512 100" "512 200" "512 300" "256 100" "256 200" "512 100" "512 200"; do
  set -- $cfg; quiet || echo "# (load stayed high: $(cut -d' ' -f1-3 /proc/loadavg))" >> $D/perf_1m.txt
  if [ $1 = 512 ]; then
    echo "# clean -ub 512 ctx 400K J $2 load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt; CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U GGML_CUDA_MMQ_ID_J_SCALE=$2" XARGS="-ub 512" $Q/perf_1m.sh
  else
    echo "# clean -ub 256 ctx 1M J $2 load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt; CFGS=tnsx PBIN=$B XENV="$X GGML_CUDA_MMQ_ID_J_SCALE=$2" $Q/perf_1m.sh
  fi
  echo "#   load after: $(cut -d' ' -f1-3 /proc/loadavg)" >> $D/perf_1m.txt
done
echo "MOE J CLEAN DONE" >> $D/perf_1m.txt
