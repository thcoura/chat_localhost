#!/usr/bin/env bash
# impl15: run one ms_full_run.sh job under a watchdog. usage: run_wd.sh LABEL DEADLINE_S STALL_S -- ENV=... -- server args
# (everything after the first "--" is passed to ms_full_run.sh LABEL 4). CLIENT / FULL_ARGS come from the environment.
# Watchdog: total time above DEADLINE_S, or no change of the server log and of the live/jsonl files for STALL_S while the
# server lives: SIGINT to the server (never SIGKILL), then wait. Writes impl15/wd_LABEL.log.
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot; O=$D/impl15
LABEL=$1; DEADLINE=$2; STALL=$3; shift 3; [ "$1" = "--" ] && shift
W=$O/wd_$LABEL.log
say() { echo "[$(date +%T)] $*" >> $W; }
say "start label=$LABEL deadline=${DEADLINE}s stall=${STALL}s args: $*"
bash $Q/opt/multislot/ms_full_run.sh $LABEL 4 "$@" > $D/full_${LABEL}_n4.out 2>&1 &
RP=$!
say "ms_full_run pid $RP"
t0=$(date +%s); last=$t0; lastsig=""
SL=$D/full_server_${LABEL}_n4.log
while kill -0 $RP 2>/dev/null; do
  sleep 5
  now=$(date +%s)
  sig=$(stat -c '%s %Y' $SL $D/full_${LABEL}_n4.jsonl $D/live_slot0.txt $D/live_slot1.txt $D/live_slot2.txt $D/live_slot3.txt 2>/dev/null | md5sum)
  [ "$sig" != "$lastsig" ] && { lastsig=$sig; last=$now; }
  SPID=$(cat $D/full_${LABEL}_n4.spid 2>/dev/null)
  if [ -n "$SPID" ] && kill -0 $SPID 2>/dev/null; then
    if [ $((now - t0)) -gt $DEADLINE ] || [ $((now - last)) -gt $STALL ]; then
      say "WATCHDOG: elapsed $((now - t0)) s, no file change for $((now - last)) s: SIGINT to server $SPID"
      nvidia-smi --query-gpu=index,utilization.gpu,power.draw,memory.used --format=csv,noheader >> $W
      ps -o pid,stat,etimes,rss,nlwp -p $SPID >> $W
      tail -5 $SL >> $W
      kill -INT $SPID
      for i in $(seq 1 180); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
      kill -0 $SPID 2>/dev/null && say "WATCHDOG: server $SPID alive 180 s after SIGINT (no SIGKILL sent)" || say "WATCHDOG: server stopped"
      break
    fi
  fi
done
wait $RP; RC=$?
say "ms_full_run exit $RC, done marker: $(cat $D/full_${LABEL}_n4.done 2>/dev/null)"
echo "WD_DONE $LABEL $(date +%s)" >> $W
