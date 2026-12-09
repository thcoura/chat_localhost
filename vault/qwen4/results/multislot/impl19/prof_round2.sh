#!/usr/bin/env bash
# Waits for the round 2 release of a full run, then records perf (LBR call stacks) on every thread of the server.
# usage: prof_round2.sh LABEL DELAY SECONDS   (run log results/multislot/full_LABEL_n4.run.log, pid in .spid)
set -u
D=$MODELS_DIR/qwen4/results/multislot; O=$D/impl19
LABEL=$1; DELAY=$2; SEC=$3
RLOG=$D/full_${LABEL}_n4.run.log; SPIDF=$D/full_${LABEL}_n4.spid
say() { echo "[$(date +%T)] $*"; }
t0=$(date +%s)
until [ -s $SPIDF ]; do [ $(( $(date +%s) - t0 )) -gt 60 ] && { say "FAILED: no spid file in 60 s"; exit 1; }; sleep 1; done
P=$(cat $SPIDF); say "server pid $P"
t0=$(date +%s)
until grep -q "round2: releasing" $RLOG 2>/dev/null; do
  kill -0 $P 2>/dev/null || { say "FAILED: server $P gone before round 2"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 600 ] && { say "FAILED: no round 2 in 600 s"; exit 1; }
  sleep 0.5
done
say "round 2 released, waiting $DELAY s"
sleep $DELAY
say "GPU before: $(nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader | tr '\n' ';')"
ps -L -o tid,stat,pcpu,psr,comm -p $P > $O/${LABEL}_threads_before.txt
taskset -c ${PERF_CPUS:-16-31} sudo -n perf record -F ${FREQ:-4999} --call-graph lbr -p $P -o $O/${LABEL}_perf.data -- sleep $SEC > $O/${LABEL}_perf_record.txt 2>&1
say "perf exit $?: $(tail -1 $O/${LABEL}_perf_record.txt)"
sudo -n chown $(id -u):$(id -g) $O/${LABEL}_perf.data
say "GPU after: $(nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader | tr '\n' ';')"
ps -L -o tid,stat,pcpu,psr,comm -p $P > $O/${LABEL}_threads_after.txt
grep -q "round2 done" $RLOG && say "WARNING: round 2 ended before the record ended" || say "round 2 still running at the end of the record"
say "PROF DONE"
