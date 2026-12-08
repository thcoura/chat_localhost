#!/usr/bin/env bash
# impl7 final validation of bin_wip_t68_ur, one run each, in series:
#  off:   ms_full N=4 --ids2 with all new switches off (same env as full_i5off_n4): must give the 8 base md5s
#  qa:    ms_qa.py with the switches on (recommended set + LLAMA_SPLIT_GEN_ALONE=8 GGML_META_LANE_SEQ=1)
#  leak:  leak_full_run7.sh 1 2 with the switches on
#  q977:  standard 977K single request with the switches on
#  state: state_func_set.sh, GGML_META_LANE_SEQ=1 vs 0 over the set with LLAMA_SPLIT_GEN_ALONE=8
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot; B=${QBIN:-$Q/bin_wip_t68_ur}
say() { echo "[$(date +%T)] $*"; }
BASE="LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1"
ON="LLAMA_LANE_MIXED=1 LLAMA_MTP_PROMPT_TAIL_SEQ=1 LLAMA_SERVER_GEN_PROMPT_UB=1 LLAMA_MIXED_ASYNC=1 LLAMA_SERVER_PROMPT_ORDER=1 GGML_CUDA_AR_KERNEL_GPU_WAIT=1 LLAMA_SERVER_CTX_GUARD=1"
NEW="LLAMA_SPLIT_GEN_ALONE=8 GGML_META_LANE_SEQ=1"
for s in ${STEPS:-off qa leak q977 state}; do
  pgrep -x llama-server >/dev/null && { say "a server is running before step $s, queue stopped"; exit 1; }
  say "step $s start"
  case $s in
    off) FULL_ARGS='--round2 --save-text --progress --stagger1 2 --stagger2 0.02 --ids2' \
           bash $Q/opt/multislot/ms_full_run.sh i7off 4 BIN=$B $BASE LLAMA_KPOOL_SLOT_DIAG=1 > $D/full_i7off_n4.out 2>&1
         say "off: $(tail -1 $D/full_i7off_n4.done 2>/dev/null)";;
    qa) CLIENT=$Q/opt/multislot/ms_qa.py FULL_ARGS='--round2 --save-text --progress --stagger1 2 --stagger2 0.02 --ids2 --npredict2 400' \
           bash $Q/opt/multislot/ms_full_run.sh i7qaon 4 BIN=$B $BASE $ON $NEW > $D/full_i7qaon_n4.out 2>&1
         say "qa: $(tail -1 $D/full_i7qaon_n4.done 2>/dev/null)";;
    leak) LBIN=$B LEXTRA="$NEW" bash $D/leak_full_run7.sh 1 2 > $D/leakfull7_run.out 2>&1
         say "leak: $(tail -1 $D/leakfull7_run.out)";;
    q977) BIN=$B TAG=i7on STEPS=reg XSW="LLAMA_KPOOL_DEVTAB=1 $ON $NEW" bash $D/impl3_q977.sh > $D/impl7_q977.out 2>&1
         say "q977: $(tail -2 $D/impl7_q977.out | head -1 | cut -c1-200)";;
    state) SBIN=$B FON="GGML_META_LANE_SEQ=1" FOFF="GGML_META_LANE_SEQ=0" \
           XF="LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=4 LLAMA_MTP_MERGE=1 $BASE $ON LLAMA_SPLIT_GEN_ALONE=8" \
           XARGS="--spec-draft-sampling probabilistic" bash $Q/opt/multislot/state_func_set.sh > $D/impl7_state.out 2>&1
         say "state: $(tail -1 $Q/results/state_func.txt)";;
  esac
  x=$(journalctl -k --since "-15 min" --no-pager 2>/dev/null | grep -c "NVRM: Xid")
  [ "${x:-0}" -gt 0 ] && { say "NVRM: Xid seen after step $s, queue stopped"; exit 1; }
done
say "QUEUE DONE"
