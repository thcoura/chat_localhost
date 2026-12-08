#!/usr/bin/env bash
# Exits (and so notifies) only when the queue is done or something is wrong. Waits by PID and marker file.
# usage: watchdog.sh RUN_ID QUEUE_PID SERVER_PID [MAX_HOURS]
set -u
cd $MODELS_DIR/qwen4
ID=$1; QPID=$2; SPID=$3; MAXH=${4:-9}; R=results/reason_eval
T0=$(date +%s); SINCE=$(date '+%Y-%m-%d %H:%M:%S'); SWAP0=$(free -m | awk '/Swap/{print $3}'); idle=0
say() { echo "[$(date +%T)] $*"; }
state() {
  say "state: $(tail -1 $R/eval_$ID.log 2>/dev/null | cut -c1-230)"
  say "gpu: $(nvidia-smi --query-gpu=index,utilization.gpu,power.draw,memory.used,gpu_recovery_action --format=csv,noheader | tr '\n' ';')"
  say "server: $(ps -o pid,stat,rss,nlwp,etimes -p $SPID 2>/dev/null | tail -1) | ram: $(free -g | awk '/Mem/{print "avail " $7 "G"} /Swap/{print "swap " $3 "G"}' | tr '\n' ' ')"
}
while true; do
  sleep 30
  if [ -f $R/$ID.done ]; then say "QUEUE DONE"; tail -4 $R/queue_$ID.out; exit 0; fi
  if ! kill -0 $QPID 2>/dev/null; then say "ANOMALY: queue process $QPID is gone without the done marker"; tail -5 $R/queue_$ID.out; state; exit 2; fi
  [ $(( $(date +%s) - T0 )) -gt $(( MAXH * 3600 )) ] && { say "ANOMALY: deadline of $MAXH h reached"; state; exit 3; }
  grep -q "eval exit" $R/queue_$ID.out 2>/dev/null && continue    # evaluation over: continuations and summary are short
  if ! kill -0 $SPID 2>/dev/null; then say "ANOMALY: server $SPID died during the evaluation"; tail -3 $R/server.log | cut -c1-200; state; exit 4; fi
  age=$(( $(date +%s) - $(stat -c %Y $R/eval_$ID.log 2>/dev/null || echo $T0) ))
  [ $age -gt 1200 ] && { say "ANOMALY: no progress line for $age s"; state; exit 5; }
  u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr '\n' ' ')
  if [ "$(echo $u | awk '{print ($1 < 5 || $2 < 5) ? 1 : 0}')" = 1 ]; then idle=$((idle + 1)); else idle=0; fi
  [ $idle -ge 4 ] && { say "ANOMALY: a GPU below 5 % for ~2 min with the evaluation running (util: $u)"; state; exit 6; }
  e=$(grep -c "ERROR" $R/eval_$ID.log 2>/dev/null); [ "${e:-0}" -gt 5 ] && { say "ANOMALY: $e request errors"; grep "ERROR" $R/eval_$ID.log | tail -2 | cut -c1-200; state; exit 7; }
  x=$(journalctl -k --since "$SINCE" --no-pager 2>/dev/null | grep -c "NVRM: Xid"); [ "${x:-0}" -gt 0 ] && { say "ANOMALY: $x Xid lines in the kernel log"; journalctl -k --since "$SINCE" --no-pager | grep "NVRM: Xid" | tail -2 | cut -c1-200; state; exit 8; }
  sw=$(free -m | awk '/Swap/{print $3}'); [ $(( sw - SWAP0 )) -gt 4096 ] && { say "ANOMALY: swap grew by $(( sw - SWAP0 )) MiB"; state; exit 9; }
  rss=$(ps -o rss= -p $SPID 2>/dev/null | tr -d ' '); [ "${rss:-0}" -gt 60000000 ] && { say "ANOMALY: server RSS ${rss} kB"; state; exit 10; }
done
