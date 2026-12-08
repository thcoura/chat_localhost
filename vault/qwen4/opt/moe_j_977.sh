#!/usr/bin/env bash
# MoE column tile at 200 % on the 977K prefill, quiet CPU: -ub 256 (ref 5501, md5 ad3aa1a1) and -ub 512 (ref 7040, md5 59d6493d)
Q=$MODELS_DIR/qwen4; B=$Q/bin_wip_t19
until grep -q "MOE J CLEAN DONE" $Q/results/perf_1m.txt; do sleep 3; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
quiet() { for i in $(seq 1 240); do l=$(cut -d' ' -f1 /proc/loadavg); awk "BEGIN{exit !($l < 3.0)}" && return 0; sleep 5; done; return 1; }
C="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
quiet; echo "[$(date +%T)] load before t8_256_j200: $(cut -d' ' -f1-3 /proc/loadavg)" >> $Q/results/pp977.txt
PNAME=t8_256_j200 PBIN=$B NPRED=64 XENV="$C" $Q/opt/pp977.sh
quiet; echo "[$(date +%T)] load before t8_512_j200: $(cut -d' ' -f1-3 /proc/loadavg)" >> $Q/results/pp977.txt
PNAME=t8_512_j200 PBIN=$B NPRED=64 PARGS="-ub 512 --backend-sampling" XENV="$C GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384" $Q/opt/pp977.sh
echo "[$(date +%T)] MOE J 977 DONE load $(cut -d' ' -f1-3 /proc/loadavg)" >> $Q/results/pp977.txt
