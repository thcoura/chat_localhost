#!/usr/bin/env bash
# impl14: short functional check of the bundle (one server, prep_fallback_test.py, ~3K-token prompts): every part's
# counter must show its path taken, and the D/E md5s must equal the t75 ones.
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot; B=${B:-$Q/bin_wip_t78_ur}; L=${L:-i14fb}
say() { echo "[$(date +%T)] $*"; }
pgrep -x llama-server >/dev/null && { say "a server is running, not started"; exit 1; }
BASE="LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1 LLAMA_KPOOL_SLOT_DIAG=1 LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1"
BUNDLE=${BUNDLE:-"GGML_SCHED_INPUT_PACK=1 GGML_BACKEND_SYNC_SKIP_IDLE=1 LLAMA_PLE_PREFETCH_SKIP_SMALL=16"}
say "start $L bin=$B bundle='$BUNDLE'"
CLIENT=$Q/opt/multislot/prep_fallback_test.py bash $Q/opt/multislot/ms_full_run.sh $L 4 BIN=$B $BASE $BUNDLE GGML_SCHED_HOST_READ_STATS=1 -- ${TARGS:--t 1 -tb 1} > $D/full_${L}_n4.out 2>&1
say "done: $(cat $D/full_${L}_n4.done 2>/dev/null) | $(grep RESULT $D/full_${L}_n4.run.log | tail -1)"
say "QUEUE DONE"
