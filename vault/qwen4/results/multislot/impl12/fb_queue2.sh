#!/usr/bin/env bash
# impl12: functional check of LLAMA_DECODE_PREP (prep_fallback_test.py) with the switch off, on, and on with forced drops
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot; B=$Q/bin_wip_t75_ur
say() { echo "[$(date +%T)] $*"; }
BASE="LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1 LLAMA_KPOOL_SLOT_DIAG=1"
for s in ${STEPS:-off on drop}; do
  pgrep -x llama-server >/dev/null && { say "a server is running before $s, queue stopped"; exit 1; }
  case $s in
    off)  X="";;
    on)   X="LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1";;
    drop) X="LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1 LLAMA_DECODE_PREP_FORCE_DROP=2";;
  esac
  say "step $s start"
  CLIENT=$Q/opt/multislot/prep_fallback_test.py bash $Q/opt/multislot/ms_full_run.sh i12fb${TAGP:-}$s 4 BIN=$B $BASE $X > $D/full_i12fb${TAGP:-}${s}_n4.out 2>&1
  say "step $s: $(cat $D/full_i12fb${TAGP:-}${s}_n4.done 2>/dev/null) | $(grep RESULT $D/full_i12fb${TAGP:-}${s}_n4.run.log | tail -1)"
  x=$(journalctl -k --since "-10 min" --no-pager 2>/dev/null | grep -c "NVRM: Xid")
  [ "${x:-0}" -gt 0 ] && { say "NVRM: Xid seen after $s, queue stopped"; exit 1; }
done
say "QUEUE DONE"
