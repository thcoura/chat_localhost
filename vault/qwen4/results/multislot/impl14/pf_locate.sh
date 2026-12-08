#!/usr/bin/env bash
# impl14: locate the round-1 prefill drop of the bundle (6764 -> 6642/6653 tok/s) at reduced context: 4 agents,
# 240K tokens in all, same binary, the bundle with and without GGML_SCHED_HOST_READ_EVENT=2
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot; B=$Q/bin_wip_t81_ur
say() { echo "[$(date +%T)] $*"; }
BASE="LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1 LLAMA_KPOOL_SLOT_DIAG=1 LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1"
B3="GGML_SCHED_INPUT_PACK=1 GGML_BACKEND_SYNC_SKIP_IDLE=1 LLAMA_PLE_PREFETCH_SKIP_SMALL=16"
for s in ${STEPS:-noev ev}; do
  pgrep -x llama-server >/dev/null && { say "a server is running before $s, queue stopped"; exit 1; }
  case $s in noev) X="";; ev) X="GGML_SCHED_HOST_READ_EVENT=2";; esac
  say "step $s start"
  FULL_ARGS="--save-text --progress --stagger1 2 --total 240000 --npredict 100" bash $Q/opt/multislot/ms_full_run.sh i14pf$s 4 BIN=$B $BASE $B3 $X -- -t 1 -tb 1 > $D/full_i14pf${s}_n4.out 2>&1
  say "step $s: $(cat $D/full_i14pf${s}_n4.done) | $(grep -o 'AGG PREFILL [0-9]* tok/s' $D/full_i14pf${s}_n4.out | head -1) | $(grep -h 'pps=' $D/full_i14pf${s}_n4.run.log | grep -o 'pps=[0-9]*' | tr '\n' ' ')"
  x=$(journalctl -k --since "-10 min" --no-pager 2>/dev/null | grep -c "NVRM: Xid")
  [ "${x:-0}" -gt 0 ] && { say "NVRM: Xid seen after $s, queue stopped"; exit 1; }
done
say "QUEUE DONE"
