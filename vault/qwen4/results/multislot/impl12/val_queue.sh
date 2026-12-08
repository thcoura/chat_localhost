#!/usr/bin/env bash
# impl12 validation of bin_wip_t75_ur with LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1 over the candidate set, one run each
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot; O=$D/impl12; B=$Q/bin_wip_t75_ur
say() { echo "[$(date +%T)] $*"; }
BASE="LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1"
ON="LLAMA_LANE_MIXED=1 LLAMA_MTP_PROMPT_TAIL_SEQ=1 LLAMA_SERVER_GEN_PROMPT_UB=1 LLAMA_MIXED_ASYNC=1 LLAMA_SERVER_PROMPT_ORDER=1 GGML_CUDA_AR_KERNEL_GPU_WAIT=1 LLAMA_SERVER_CTX_GUARD=1"
NEW="LLAMA_SPLIT_GEN_ALONE=8 GGML_META_LANE_SEQ=1"
P12="LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1"
for s in ${STEPS:-q977 arrive qa leak room state}; do
  pgrep -x llama-server >/dev/null && { say "a server is running before step $s, queue stopped"; exit 1; }
  say "step $s start"
  case $s in
    q977) BIN=$B TAG=i12 STEPS=reg XSW="LLAMA_KPOOL_DEVTAB=1 $ON $NEW $P12" bash $D/impl3_q977.sh > $O/q977.out 2>&1
         say "q977: $(tail -2 $O/q977.out | head -1 | cut -c1-300)";;
    arrive) CLIENT=$Q/opt/multislot/ms_arrive.py FULL_ARGS='--save-text' \
           bash $Q/opt/multislot/ms_full_run.sh i12arr 4 BIN=$B $BASE $ON $NEW LLAMA_KPOOL_SLOT_DIAG=1 $P12 > $D/full_i12arr_n4.out 2>&1
         say "arrive: $(tail -1 $D/full_i12arr_n4.done 2>/dev/null)";;
    qa) CLIENT=$Q/opt/multislot/ms_qa.py FULL_ARGS='--round2 --save-text --progress --stagger1 2 --stagger2 0.02 --ids2 --npredict2 400' \
           bash $Q/opt/multislot/ms_full_run.sh i12qa 4 BIN=$B $BASE $ON $NEW LLAMA_KPOOL_SLOT_DIAG=1 $P12 > $D/full_i12qa_n4.out 2>&1
         say "qa: $(tail -1 $D/full_i12qa_n4.done 2>/dev/null)";;
    leak) LBIN=$B LEXTRA="$NEW $P12" bash $O/leak_full_run12.sh 1 2 > $O/leak.out 2>&1
         say "leak: $(tail -1 $O/leak.out)";;
    room) TBIN=$B TAG=t75p XSED='s/^  LLAMA_SPLIT_GEN_ALONE=8 GGML_META_LANE_SEQ=1$/  LLAMA_SPLIT_GEN_ALONE=8 GGML_META_LANE_SEQ=1 LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1/' \
           bash $Q/opt/multislot/mtp_room_test.sh > $O/room.out 2>&1
         say "room: $(grep RESULT $D/impl10/room_t75p.out | tail -1)";;
    state) SBIN=$B FON="$P12" FOFF="LLAMA_DECODE_PREP=0 LLAMA_KPOOL_DEVTAB_BATCH=0" \
           XF="LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=4 LLAMA_MTP_MERGE=1 $BASE $ON $NEW" \
           XARGS="--spec-draft-sampling probabilistic" bash $Q/opt/multislot/state_func_set.sh > $O/state.out 2>&1
         say "state: $(tail -1 $Q/results/state_func.txt)";;
  esac
  x=$(journalctl -k --since "-15 min" --no-pager 2>/dev/null | grep -c "NVRM: Xid")
  [ "${x:-0}" -gt 0 ] && { say "NVRM: Xid seen after step $s, queue stopped"; exit 1; }
done
say "QUEUE DONE"
