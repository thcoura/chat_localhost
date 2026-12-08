#!/usr/bin/env bash
# 4th lane bound, second try: without MTP the 4th lane still runs out of memory at the first ubatch, so both runs
# also use a context that just holds the prompt (CTX 985000 instead of 1048576, ~6 % less cache). 4 lanes vs 3 lanes.
# Waits for opt/lane4_bound.sh to finish first (its end marker in results/pp977.txt), at most WAITS seconds.
Q=$MODELS_DIR/qwen4; L=$Q/results/pp977.txt
t0=$(date +%s); until [ "$(grep -c 'LANE4 BOUND DONE' $L)" -gt ${NB1:-0} ]; do
  [ $(( $(date +%s) - t0 )) -gt ${WAITS:-400} ] && { echo "[$(date +%T)] LANE4 BOUND2: the first job did not finish in time, not started" >> $L; exit 1; }
  sleep 5
done
export CTX=985000
SBIN=${SBIN:-$Q/bin_wip_t35_ur} RUNS="l3_s1x" SFX=_l4c985 NMX=0 XE="LLAMA_SPLIT_LANES=4" $Q/opt/split977.sh
SBIN=${SBIN:-$Q/bin_wip_t35_ur} RUNS="l3_s1x" SFX=_l3c985 NMX=0 $Q/opt/split977.sh
echo "[$(date +%T)] LANE4 SECOND DONE" >> $L
