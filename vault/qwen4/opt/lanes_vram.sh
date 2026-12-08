#!/usr/bin/env bash
# 3 lanes at context 1M: which selection chunk fits in the VRAM (a config that does not fit fails in ~15 s);
# 977K prefill with 512 generated tokens, tok/s, watts and VRAM per GPU
Q=$MODELS_DIR/qwen4; D=$Q/results; B=$Q/bin_wip_t22_ur; L=$D/pp977.txt
C="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_MTP_PROMPT_TAIL=16384"
CD="CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory CUDA_COREDUMP_SHOW_PROGRESS=1 CUDA_COREDUMP_FILE=$Q/prompts/gpucore/gpucore_%p_%t"
for cfg in ${CFGS:-"3 64" "3 32" "2 64"}; do
  set -- $cfg; n=lv_l$1_c$2
  echo "[$(date +%T)] LV $n start load $(cut -d' ' -f1 /proc/loadavg)" >> $L
  PNAME=$n PBIN=$B NPRED=512 PARGS="-ub 512 --backend-sampling" XENV="$C $U $CD LLAMA_SPLIT_LANES=$1 LLAMA_QSA_SEL_CHUNK=$2 $XTRA" $Q/opt/pp977.sh
  tail -3 $L | grep -q "$n FAILED" && echo "[$(date +%T)] LV $n failed at $(grep 'progress =' $D/server_pp977_$n.log | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/') tokens, VRAM $(tail -1 $D/gpu_mon_pp977_$n.log | awk '{print $3,$4}'): $(grep -iE 'CUDA error:|in function|GGML_ASSERT' $D/server_pp977_$n.log | tail -2 | sed 's/.*E //; s#/ho[m]e/[^ ]*/##' | tr '\n' ' ' | cut -c1-200)" >> $L
done
echo "[$(date +%T)] LANES VRAM DONE" >> $L
