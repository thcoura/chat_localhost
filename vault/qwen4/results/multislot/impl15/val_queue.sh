#!/usr/bin/env bash
# impl15 validation of the final binary with the candidate set of impl14 plus GGML_META_AR_GRAPH=1, one run each
# (same steps as impl14/val_queue.sh). The forced spin-bound test is a separate, last step (spin).
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot; O=$D/impl15; B=${B:?}
say() { echo "[$(date +%T)] $*"; }
BASE="LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1"
ON="LLAMA_LANE_MIXED=1 LLAMA_MTP_PROMPT_TAIL_SEQ=1 LLAMA_SERVER_GEN_PROMPT_UB=1 LLAMA_MIXED_ASYNC=1 LLAMA_SERVER_PROMPT_ORDER=1 GGML_CUDA_AR_KERNEL_GPU_WAIT=1 LLAMA_SERVER_CTX_GUARD=1"
NEW="LLAMA_SPLIT_GEN_ALONE=8 GGML_META_LANE_SEQ=1"
P12="LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1"
BU="GGML_SCHED_INPUT_PACK=1 GGML_BACKEND_SYNC_SKIP_IDLE=1 LLAMA_PLE_PREFETCH_SKIP_SMALL=16 LLAMA_HOST_READ_EVENT_SMALL_UBATCH=16"
BUOFF="GGML_SCHED_INPUT_PACK=0 GGML_BACKEND_SYNC_SKIP_IDLE=0 LLAMA_PLE_PREFETCH_SKIP_SMALL=0 LLAMA_HOST_READ_EVENT_SMALL_UBATCH=0"
G="GGML_META_AR_GRAPH=1"
T1="-t 1 -tb 1"
for s in ${STEPS:-q977 fb qa leak room state arrive}; do
  pgrep -x llama-server >/dev/null && { say "a server is running before step $s, queue stopped"; exit 1; }
  say "step $s start"
  case $s in
    q977) PA="-ub 512 --backend-sampling $T1" BIN=$B TAG=i15 STEPS=reg XSW="LLAMA_KPOOL_DEVTAB=1 $ON $NEW $P12 $BU $G" bash $D/impl3_q977.sh > $O/q977.out 2>&1
         say "q977: $(grep 's977_l3_s1x_i3_i15 prompt_n' $Q/results/pp977.txt | tail -1 | cut -c1-360)";;
    fb) for f in on drop; do
           pgrep -x llama-server >/dev/null && { say "a server is running before fb $f, queue stopped"; exit 1; }
           case $f in on) X="$P12";; drop) X="$P12 LLAMA_DECODE_PREP_FORCE_DROP=2";; esac
           CLIENT=$Q/opt/multislot/prep_fallback_test.py bash $Q/opt/multislot/ms_full_run.sh i15vfb$f 4 BIN=$B $BASE LLAMA_KPOOL_SLOT_DIAG=1 $X $BU $G -- $T1 > $D/full_i15vfb${f}_n4.out 2>&1
           say "fb $f: $(cat $D/full_i15vfb${f}_n4.done) | $(grep RESULT $D/full_i15vfb${f}_n4.run.log | tail -1) | E: $(grep '^E slot' $D/full_i15vfb${f}_n4.run.log | grep -o 'md5 [0-9a-f]*' | tr '\n' ' ')"
         done;;
    qa) CLIENT=$Q/opt/multislot/ms_qa.py FULL_ARGS='--round2 --save-text --progress --stagger1 2 --stagger2 0.02 --ids2 --npredict2 400' \
           bash $Q/opt/multislot/ms_full_run.sh i15qa 4 BIN=$B $BASE $ON $NEW LLAMA_KPOOL_SLOT_DIAG=1 $P12 $BU $G -- $T1 > $D/full_i15qa_n4.out 2>&1
         say "qa: $(tail -1 $D/full_i15qa_n4.done 2>/dev/null) | $(grep -iE 'keys|agulha|needle|RESULT' $D/full_i15qa_n4.run.log | tail -2 | tr '\n' ' ' | cut -c1-300)";;
    leak) LBIN=$B LEXTRA="$NEW $P12 $BU $G" LARGS="$T1" bash $O/leak_full_run15.sh 1 2 > $O/leak.out 2>&1
         say "leak: $(tail -1 $O/leak.out)";;
    room) TBIN=$B TAG=t${TN:?}i15 XSED="$(cat $O/room_xsed.txt)" bash $Q/opt/multislot/mtp_room_test.sh > $O/room.out 2>&1
         say "room: $(grep RESULT $D/impl10/room_t${TN}i15.out | tail -1)";;
    state) SBIN=$B FON="$P12 $BU $G" FOFF="LLAMA_DECODE_PREP=0 LLAMA_KPOOL_DEVTAB_BATCH=0 $BUOFF GGML_META_AR_GRAPH=0" \
           XF="LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=4 LLAMA_MTP_MERGE=1 $BASE $ON $NEW" \
           XARGS="--spec-draft-sampling probabilistic $T1" bash $Q/opt/multislot/state_func_set.sh > $O/state.out 2>&1
         say "state: $(tail -1 $Q/results/state_func.txt)";;
    arrive) CLIENT=$Q/opt/multislot/ms_arrive.py FULL_ARGS='--save-text' \
           bash $Q/opt/multislot/ms_full_run.sh i15arr 4 BIN=$B $BASE $ON $NEW LLAMA_KPOOL_SLOT_DIAG=1 $P12 $BU $G -- $T1 > $D/full_i15arr_n4.out 2>&1
         say "arrive: $(tail -1 $D/full_i15arr_n4.done 2>/dev/null)";;
  esac
  x=$(journalctl -k --since "-15 min" --no-pager 2>/dev/null | grep -c "NVRM: Xid")
  [ "${x:-0}" -gt 0 ] && { say "NVRM: Xid seen after step $s, queue stopped"; exit 1; }
done
say "QUEUE DONE"
