#!/usr/bin/env bash
# Goal queue 3 (tensor t9, variant ur, 977K, 512 generated tokens): host-side batch boundary (the profile shows a 14.5 ms
# stop of both GPUs every 4096 tokens): larger -b and larger k-pool chunk.
Q=$MODELS_DIR/qwen4; B=${GBIN:-$Q/bin_wip_t21_ur}; L=$Q/results/pp977.txt
C="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
CD="CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory CUDA_COREDUMP_SHOW_PROGRESS=1 CUDA_COREDUMP_FILE=$Q/prompts/gpucore/gpucore_%p_%t"
quiet() { for i in $(seq 1 360); do awk "BEGIN{exit !($(cut -d' ' -f1 /proc/loadavg) < 3.0)}" && return 0; sleep 5; done; return 1; }
run() { # run <name> <pargs> <extra env> [NMAX]
  quiet; echo "[$(date +%T)] GQ $1 start load $(cut -d' ' -f1 /proc/loadavg)" >> $L
  PNAME=$1 PBIN=$B NPRED=512 NMAX=${4:-1} PARGS="$2" XENV="$C $U $CD $3" $Q/opt/pp977.sh
  tail -3 $L | grep -q "$1 FAILED\|$1 LOAD FAILED" && echo "[$(date +%T)] GQ $1 failed: $(grep -iE 'out of memory|CUDA error|Error PC|failed to' $Q/results/server_pp977_$1.log | tail -2 | tr '\n' ' ' | cut -c1-220)" >> $L
}
until grep -q "GQ2 PROFILE DONE" $L; do sleep 5; done
run g3_b4096       "-ub 512 -b 4096 --backend-sampling" ""
run g3_b8192       "-ub 512 -b 8192 --backend-sampling" ""
run g3_kp8192      "-ub 512 --backend-sampling" "LLAMA_KPOOL_NEW_CHUNK=8192"
run g3_b8192_kp8192 "-ub 512 -b 8192 --backend-sampling" "LLAMA_KPOOL_NEW_CHUNK=8192"
echo "[$(date +%T)] GQ3 DONE" >> $L
