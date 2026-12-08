#!/usr/bin/env bash
# Exits (and so notifies) only when the run is done or something is wrong. Waits by PID and marker file.
# usage: ms_full_watch.sh LABEL N SERVER_PID RUN_PID [MAX_MIN]
#   SERVER_PID may be 0: then it is read from results/multislot/full_LABEL_nN.spid once ms_full_run.sh wrote it.
# exit codes: 0 done OK, 2 run gone without done marker, 3 deadline, 4 server died, 5 no growth 10 min,
#   6 GPU idle ~2 min while running, 8 Xid, 9 swap growth, 10 server RSS, 11 done marker says FAILED, 12 bad arguments
set -u
[ $# -ge 4 ] || { echo "usage: $0 LABEL N SERVER_PID RUN_PID [MAX_MIN]"; exit 12; }
Q=$MODELS_DIR/qwen4; R=$Q/results/multislot
LABEL=$1; N=$2; SPID=$3; RPID=$4; MAXM=${5:-90}; TAG=${LABEL}_n$N
DONE=$R/full_$TAG.done; STARTED=$R/full_$TAG.started; SPIDF=$R/full_$TAG.spid; BEND=$R/full_$TAG.bench_end
SLOG=$R/full_server_$TAG.log; RLOG=$R/full_$TAG.run.log; BJ=$R/full_$TAG.jsonl
T0=$(date +%s); SINCE=$(date '+%Y-%m-%d %H:%M:%S'); SWAP0=$(free -m | awk '/Swap/{print $3}'); idle=0
say() { echo "[$(date +%T)] $*"; }
mt() { stat -c %Y "$1" 2>/dev/null || echo 0; }
state() {
  say "run log tail: $(tail -1 $RLOG 2>/dev/null | cut -c1-230)"
  say "server log tail: $(tail -1 $SLOG 2>/dev/null | cut -c1-200)"
  say "gpu: $(nvidia-smi --query-gpu=index,utilization.gpu,power.draw,memory.used,gpu_recovery_action --format=csv,noheader | tr '\n' ';')"
  say "server: $(ps -o pid,stat,rss,nlwp,etimes -p ${SPID:-0} 2>/dev/null | tail -1) | ram: $(free -g | awk '/Mem/{print "avail " $7 "G"} /Swap/{print "swap " $3 "G"}' | tr '\n' ' ')"
}
say "watching $TAG run pid $RPID server pid $SPID max ${MAXM} min"
while true; do
  sleep 30
  if [ -f $DONE ]; then
    say "RUN DONE: $(cat $DONE)"; tail -12 $RLOG 2>/dev/null
    grep -q '^OK' $DONE && exit 0
    state; exit 11
  fi
  if [ "${SPID:-0}" = 0 ] && [ -s $SPIDF ]; then SPID=$(cat $SPIDF); say "server pid read from file: $SPID"; fi
  if ! kill -0 $RPID 2>/dev/null; then say "ANOMALY: run process $RPID is gone without the done marker"; tail -5 $RLOG 2>/dev/null; state; exit 2; fi
  [ $(( $(date +%s) - T0 )) -gt $(( MAXM * 60 )) ] && { say "ANOMALY: deadline of $MAXM min reached"; state; exit 3; }
  if [ "${SPID:-0}" != 0 ] && [ ! -f $BEND ] && ! kill -0 $SPID 2>/dev/null; then
    sleep 3; [ -f $BEND ] && continue
    say "ANOMALY: server $SPID died"; tail -3 $SLOG | cut -c1-200; state; exit 4
  fi
  # growth: newest mtime of run log, server log and output must be younger than 10 min (after server start)
  last=$(( $(mt $RLOG) > $(mt $SLOG) ? $(mt $RLOG) : $(mt $SLOG) )); [ $(mt $BJ) -gt $last ] && last=$(mt $BJ)
  [ $last -lt $T0 ] && last=$T0
  age=$(( $(date +%s) - last ))
  [ $age -gt 600 ] && { say "ANOMALY: no growth of run log, server log or output for $age s"; state; exit 5; }
  # GPU idle check only while the client runs (started marker present, done absent)
  if [ -f $STARTED ]; then
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr '\n' ' ')
    if [ "$(echo $u | awk '{m=0; for(i=1;i<=NF;i++) if ($i < 5) m=1; print m}')" = 1 ]; then idle=$((idle + 1)); else idle=0; fi
    [ $idle -ge 4 ] && { say "ANOMALY: a GPU below 5 % for ~2 min with the run active (util: $u)"; state; exit 6; }
  fi
  x=$(journalctl -k --since "$SINCE" --no-pager 2>/dev/null | grep -c "NVRM: Xid"); [ "${x:-0}" -gt 0 ] && { say "ANOMALY: $x Xid lines in the kernel log"; journalctl -k --since "$SINCE" --no-pager | grep "NVRM: Xid" | tail -2 | cut -c1-200; state; exit 8; }
  sw=$(free -m | awk '/Swap/{print $3}'); [ $(( sw - SWAP0 )) -gt 4096 ] && { say "ANOMALY: swap grew by $(( sw - SWAP0 )) MiB"; state; exit 9; }
  if [ "${SPID:-0}" != 0 ]; then
    rss=$(ps -o rss= -p $SPID 2>/dev/null | tr -d ' '); [ "${rss:-0}" -gt 60000000 ] && { say "ANOMALY: server RSS ${rss} kB"; state; exit 10; }
  fi
done
