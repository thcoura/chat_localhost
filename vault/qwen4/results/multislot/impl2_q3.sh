#!/usr/bin/env bash
# queue 3: identity proof of change A with a round 2 independent of the server speed (--ids2 --stagger2 0.02)
Q=$MODELS_DIR/qwen4; R=$Q/results/multislot; M=$Q/opt/multislot
say() { echo "[$(date +%T)] $*"; }
FA="--round2 --save-text --progress --stagger1 2 --stagger2 0.02 --ids2"
full() { local l=$1 n=$2 b=$3; shift 3
  say "ms_full $l n=$n start ($(basename $b) $*)"
  FULL_ARGS="$FA" $M/ms_full_run.sh $l $n BIN=$b LLAMA_MTP_MERGE_MAX_SEQS=1 "$@" -- > $R/full_${l}_n$n.out 2>&1
  say "ms_full $l n=$n exit $? done=$(cat $R/full_${l}_n$n.done 2>/dev/null)"
  grep -A3 "^round2:" $R/full_${l}_n$n.run.log | grep "gen" | cut -c1-200
  echo "   md5: $(grep 'md5=' $R/full_${l}_n$n.run.log | sed 's/.*md5=\([0-9a-f]*\).*/\1/' | tr '\n' ' ')"
  pgrep -x llama-server >/dev/null && { say "server still running after the run, queue stopped"; exit 1; }
}
full i2d1 4 $Q/bin_wip_t45_ur
full i2d2 4 $Q/bin_wip_t45_ur
full a1d 4 $Q/bin_wip_t47_ur LLAMA_KPOOL_RANGE_MASK_MULTI=1
full i2d1 2 $Q/bin_wip_t45_ur
full a1d 2 $Q/bin_wip_t47_ur LLAMA_KPOOL_RANGE_MASK_MULTI=1
say "QUEUE3 DONE"
