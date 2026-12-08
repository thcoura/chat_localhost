#!/usr/bin/env bash
# capture on change (+ graph eviction 1 s) on the 977K prefill: t6 (-ub 256, md5 ref ad3aa1a1, 5425 tok/s) and
# t7 with the draft tail skip (-ub 512, md5 ref 59d6493d, 6441 tok/s)
Q=$MODELS_DIR/qwen4; B=$Q/bin_wip_t18
until grep -q "CAPTURE T6 REPRO DONE" $Q/results/perf_1m.txt; do sleep 3; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
C="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000"
PNAME=t6_capture PBIN=$B NPRED=64 XENV="$C" $Q/opt/pp977.sh
PNAME=t7_capture_tail PBIN=$B NPRED=64 PARGS="-ub 512 --backend-sampling" XENV="$C GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384" $Q/opt/pp977.sh
echo "[$(date +%T)] CAPTURE 977 DONE" >> $Q/results/pp977.txt
