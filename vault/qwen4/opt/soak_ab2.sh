#!/usr/bin/env bash
# Interleaved soak of the tensor -ub 512 config at 977K over variants of the backend library that differ only in
# mmq.cu, with GPU core dumps: base (bin_wip_t21), o1 (ptxas -O1), ur (Q8_0 row address without the embedded constant).
# swap = base binary with the two GPUs in the opposite order (CUDA_VISIBLE_DEVICES=1,0): does the fault follow the card?
# A variant joins the rotation once its bin dir exists and its build log says DONE. Faults are counted per variant.
# Usage: [ROUNDS=45] opt/soak_ab.sh
Q=$MODELS_DIR/qwen4; D=$Q/results; L=$D/pp977.txt; T=$D/soak_ab.txt
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
CD="CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory CUDA_COREDUMP_SHOW_PROGRESS=1 CUDA_COREDUMP_FILE=$Q/prompts/gpucore/gpucore_%p_%t"
declare -A RUNS FAULTS; RUNS[base]=${B_R:-0}; FAULTS[base]=${B_F:-0}; RUNS[o1]=${O_R:-0}; RUNS[ur]=${U_R:-0}; FAULTS[ur]=${U_F:-0}; R0=${R0:-1}
ready() { case $1 in base|swap) [ -e $Q/bin_wip_t21 ];; *) [ -e $Q/bin_wip_t21_$1 ] && grep -q "VARIANT $1 BUILD DONE\|O1 BUILD DONE" $D/build_mmq_$1.log 2>/dev/null;; esac; }
bindir() { [ $1 = base -o $1 = swap ] && echo $Q/bin_wip_t21 || echo $Q/bin_wip_t21_$1; }
echo "[$(date +%T)] AB start, up $(uptime -p)" >> $L
for r in $(seq $R0 ${ROUNDS:-45}); do
  for v in base o1 ur swap; do
    ready $v || continue
    [ -e $D/soak_ab.skip_$v ] && continue
    [ $(df --output=avail -BG /home | tail -1 | tr -dc 0-9) -lt 150 ] && { echo "[$(date +%T)] AB stopped: disk below 150G" >> $L; exit 1; }
    n=ab_${v}_$r; RUNS[$v]=$(( ${RUNS[$v]:-0} + 1 ))
    PNAME=$n PBIN=$(bindir $v) NPRED=64 PARGS="-ub 512 --backend-sampling" XENV="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200 $U $CD $( [ $v = swap ] && echo CUDA_VISIBLE_DEVICES=1,0 )" $Q/opt/pp977.sh
    if tail -3 $L | grep -q "$n FAILED\|$n LOAD FAILED"; then
      FAULTS[$v]=$(( ${FAULTS[$v]:-0} + 1 )); sleep 2; S=$D/server_pp977_$n.log
      echo "[$(date +%T)] AB FAULT variant $v run $r (load $(cut -d' ' -f1 /proc/loadavg)): tokens $(grep 'progress =' $S | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/') | $(grep -E 'Device:|SM:|Warp:|Error PC' $S | sed 's/.*coredump: *- //' | tr '\n' ' ' | cut -c1-130) | $(journalctl -k --since '-5 min' --no-pager 2>/dev/null | grep -i 'xid' | grep -o 'PCI:[0-9a-f:]*' | head -1) $(journalctl -k --since '-5 min' --no-pager 2>/dev/null | grep -i 'xid' | grep -o 'GPC[ 0-9A-Za-z_,]*' | head -1) | dump $(ls -t $Q/prompts/gpucore/ | head -1) ($(du -sh $Q/prompts/gpucore | cut -f1) in the folder)" >> $L
    fi
    echo "$(date +%T) round $r: base ${FAULTS[base]:-0}/${RUNS[base]:-0}  o1 ${FAULTS[o1]:-0}/${RUNS[o1]:-0}  ur ${FAULTS[ur]:-0}/${RUNS[ur]:-0}  swap ${FAULTS[swap]:-0}/${RUNS[swap]:-0}  (faults/runs)" > $T
  done
done
echo "[$(date +%T)] AB END: base ${FAULTS[base]:-0}/${RUNS[base]:-0}  o1 ${FAULTS[o1]:-0}/${RUNS[o1]:-0}  ur ${FAULTS[ur]:-0}/${RUNS[ur]:-0}  swap ${FAULTS[swap]:-0}/${RUNS[swap]:-0} (faults/runs)" >> $L
