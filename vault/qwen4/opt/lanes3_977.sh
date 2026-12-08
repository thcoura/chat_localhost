#!/usr/bin/env bash
# 3 lanes at the 1M context with the output-preserving VRAM savings (shared cuBLAS handle, MTP ubatch 64, default
# 32 MiB cuBLAS workspace): 977K prefill with 512 generated tokens; reference md5 dd52a3eb.
Q=$MODELS_DIR/qwen4; D=$Q/results; L=$D/pp977.txt; B=$Q/bin_wip_t27_ur
C="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
CD="CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory CUDA_COREDUMP_SHOW_PROGRESS=1 CUDA_COREDUMP_FILE=$Q/prompts/gpucore/gpucore_%p_%t"
S="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64"
run() { # run <name> <extra env>
  echo "[$(date +%T)] L3 $1 start load $(cut -d' ' -f1 /proc/loadavg)" >> $L
  PNAME=$1 PBIN=$B NPRED=512 PARGS="-ub 512 --backend-sampling" XENV="$C $U $CD $S $2" $Q/opt/pp977.sh
  tail -3 $L | grep -q "$1 FAILED" && echo "[$(date +%T)] L3 $1 failed at $(grep 'progress =' $D/server_pp977_$1.log | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/') tokens, VRAM $(tail -1 $D/gpu_mon_pp977_$1.log | awk '{print $3,$4}'): $(grep -iE 'CUDA error:|in function' $D/server_pp977_$1.log | tail -2 | sed 's/.*E //; s#/ho[m]e/[^ ]*/##' | tr '\n' ' ' | cut -c1-200)" >> $L
}
run l3_2lanes        ""
run l3_3lanes        "LLAMA_SPLIT_LANES=3"
run l3_3lanes_ar8    "LLAMA_SPLIT_LANES=3 GGML_CUDA_AR_COPY_MAX_BYTES=8388608"
run l3_2lanes_ar8    "GGML_CUDA_AR_COPY_MAX_BYTES=8388608"
echo "[$(date +%T)] LANES3 977 DONE" >> $L
(GBIN=$Q/bin_wip_t24_ur MAXSOAK=40 nohup $Q/opt/goal_mq2.sh > $D/goal_mq2.out 2>&1 &)
