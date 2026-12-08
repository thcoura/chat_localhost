#!/usr/bin/env bash
# queue 4: change D (SW, default LLAMA_KPOOL_DEVTAB=1) on BIN against BASEBIN, both with BASESW (change A on).
# round 2 with --ids2 --stagger2 0.02 (batch history independent of the server speed). steps: c4 c1 c2 short reg state
Q=$MODELS_DIR/qwen4; R=$Q/results/multislot; M=$Q/opt/multislot
B=${BIN:-$Q/bin_wip_t48_ur}; BB=${BASEBIN:-$Q/bin_wip_t47_ur}; BS=${BASESW:-LLAMA_KPOOL_RANGE_MASK_MULTI=1}
SW=${SW:-LLAMA_KPOOL_DEVTAB=1}; TAG=${TAG:-d1}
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
for s in ${@:-c4 c1 c2 short reg state}; do
  case $s in
    b4) full ${TAG}b 4 $BB $BS;;
    c4) full ${TAG}c 4 $B $BS $SW;;
    b1) full ${TAG}b 1 $BB $BS;;
    c1) full ${TAG}c 1 $B $BS $SW;;
    c2) full ${TAG}c 2 $B $BS $SW;;
    short)
      export BENCH_ARGS="--n 1,4 --npredict 2000"
      say "short base start"; $M/ms_run.sh ${TAG}_sbase BIN=$BB LLAMA_MTP_MERGE_MAX_SEQS=1 $BS -- > $R/run_${TAG}_sbase.out 2>&1; say "short base exit $?"
      pgrep -x llama-server >/dev/null && { say "server still running, queue stopped"; exit 1; }
      say "short cand start"; $M/ms_run.sh ${TAG}_scand BIN=$B LLAMA_MTP_MERGE_MAX_SEQS=1 $BS $SW -- > $R/run_${TAG}_scand.out 2>&1; say "short cand exit $?"
      pgrep -x llama-server >/dev/null && { say "server still running, queue stopped"; exit 1; };;
    reg)
      T16="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1 LLAMA_KPOOL_COMPACT=1 LLAMA_SPLIT_LANES=4"
      say "977K start"
      SBIN=$B RUNS=l3_s1x SFX=_i2_${TAG} NGEN=3000 XE="$T16 LLAMA_MTP_MERGE=1 LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_RBUDGET_CANDIDATES=1 $BS $SW" $Q/opt/split977.sh
      say "977K done: $(grep "_i2_${TAG} prompt_n" $Q/results/pp977.txt | tail -1 | cut -c1-330)";;
    state)
      say "state_func start"
      SBIN=$B FVAR=${SW%%=*} FVALS="${SW#*=} 0" XF="LLAMA_MTP_MERGE=1 LLAMA_MTP_MERGE_MAX_SEQS=1 $BS" XARGS="--spec-draft-sampling probabilistic" $Q/opt/state_func.sh
      say "state_func done: $(tail -40 $Q/results/state_func.txt | grep -c '^v=') answer lines";;
  esac
done
say "QUEUE4 DONE"
