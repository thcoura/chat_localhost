#!/usr/bin/env bash
# impl5 final validation of bin_wip_t63_ur, one run each, in series:
#  off: ms_full N=4 --ids2 with all new switches off (same env as full_i4off_n4)
#  q977: standard 977K single request with the switches on
#  state: state_func_set.sh for the two new switches
#  qa: ms_qa.py with the switches on
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot; B=${QBIN:-$Q/bin_wip_t63_ur}; X=${QSFX:-}
say() { echo "[$(date +%T)] $*"; }
BASE="LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1"
ON="LLAMA_LANE_MIXED=1 LLAMA_MTP_PROMPT_TAIL_SEQ=1 LLAMA_SERVER_GEN_PROMPT_UB=1 LLAMA_MIXED_ASYNC=1 LLAMA_SERVER_PROMPT_ORDER=1 GGML_CUDA_AR_KERNEL_GPU_WAIT=1 LLAMA_SERVER_CTX_GUARD=1"
for s in ${STEPS:-off q977 state qa}; do
  pgrep -x llama-server >/dev/null && { say "a server is running before step $s, queue stopped"; exit 1; }
  say "step $s start"
  case $s in
    off) FULL_ARGS='--round2 --save-text --progress --stagger1 2 --stagger2 0.02 --ids2' \
           bash $Q/opt/multislot/ms_full_run.sh i5off 4 BIN=$B $BASE LLAMA_KPOOL_SLOT_DIAG=1 > $D/full_i5off_n4.out 2>&1
         say "off: $(tail -1 $D/full_i5off_n4.done 2>/dev/null)";;
    q977) BIN=$B TAG=i5on$X STEPS=reg XSW="LLAMA_KPOOL_DEVTAB=1 $ON" bash $D/impl3_q977.sh > $D/impl5_q977$X.out 2>&1
         say "q977: $(tail -2 $D/impl5_q977$X.out | head -1 | cut -c1-200)";;
    state) SBIN=$B FON="GGML_CUDA_AR_KERNEL_GPU_WAIT=1 LLAMA_SERVER_CTX_GUARD=1" FOFF="GGML_CUDA_AR_KERNEL_GPU_WAIT=0 LLAMA_SERVER_CTX_GUARD=0" \
           XF="LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=4 LLAMA_MTP_MERGE=1 LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1" \
           XARGS="--spec-draft-sampling probabilistic" bash $Q/opt/multislot/state_func_set.sh > $D/impl5_state$X.out 2>&1
         say "state: $(tail -1 $Q/results/state_func.txt)";;
    qa) CLIENT=$Q/opt/multislot/ms_qa.py FULL_ARGS='--round2 --save-text --progress --stagger1 2 --stagger2 0.02 --ids2 --npredict2 400' \
           bash $Q/opt/multislot/ms_full_run.sh i5qaon$X 4 BIN=$B $BASE $ON > $D/full_i5qaon${X}_n4.out 2>&1
         say "qa: $(tail -1 $D/full_i5qaon${X}_n4.done 2>/dev/null)";;
    scen) CLIENT=$Q/opt/multislot/ms_arrive.py FULL_ARGS=--save-text \
           bash $Q/opt/multislot/ms_full_run.sh arrfinal$X 4 BIN=$B $BASE $ON > $D/full_arrfinal${X}_n4.out 2>&1
         say "scen: $(tail -1 $D/full_arrfinal${X}_n4.done 2>/dev/null)";;
  esac
  x=$(journalctl -k --since "-15 min" --no-pager 2>/dev/null | grep -c "NVRM: Xid")
  [ "${x:-0}" -gt 0 ] && { say "NVRM: Xid seen after step $s, queue stopped"; exit 1; }
done
say "QUEUE DONE"
