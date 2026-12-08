#!/usr/bin/env bash
# leak_run.sh: step 1 of fullctx. One fresh test server (t45_ur, base: no new switches) per variant.
# usage: leak_run.sh VARIANT... (VARIANT = seq_b1 | seq_b2 | conc_b1 | conc_b2 | conc_b1r | seq_b1r)
set -u
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot; BIN=$Q/bin_wip_t45_ur
say() { echo "[$(date +%T)] $*"; }
for V in "$@"; do
  if pgrep -x llama-server > /dev/null; then say "REFUSED: a llama-server exists"; exit 1; fi
  mode=${V%%_*}; b=${V#*_b}; b=${b%r}; [ $mode = alone ] && b=1
  SLOG=$D/leak_server_$V.log; OUT=$D/leak_$V.json
  [ -e $OUT ] && { say "REFUSED: $OUT exists"; exit 1; }
  SINCE=$(date '+%Y-%m-%d %H:%M:%S')
  nohup env BIN=$BIN PORT=8081 UB=512 LANES=4 $MODELS_DIR/serve_qwen4_tensor.sh > $SLOG 2>&1 &
  SPID=$!
  say "$V: server pid $SPID"
  up=0; t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt 120 ]; do
    kill -0 $SPID 2>/dev/null || { say "FAILED: server died at start"; tail -5 $SLOG; exit 1; }
    [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:8081/health)" = 200 ] && { up=1; break; }
    sleep 1
  done
  [ $up = 1 ] || { say "FAILED: no health in 120 s"; kill -INT $SPID; exit 1; }
  say "$V: health ok after $(( $(date +%s) - t0 )) s, comm $(cat /proc/$SPID/comm)"
  python3 -u $D/leak_test.py $OUT --mode $mode --b $b --label $V
  rc=$?
  say "$V: client exit $rc"
  grep -E "print_timing.*(prompt eval|eval time|draft acc)|release" $SLOG | cut -c1-200 | tail -8
  kill -INT $SPID
  for i in $(seq 1 90); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
  kill -0 $SPID 2>/dev/null && { say "WARNING: server $SPID alive 90 s after SIGINT"; exit 1; }
  say "$V: server stopped"
  x=$(journalctl -k --since "$SINCE" --no-pager 2>/dev/null | grep -c "NVRM: Xid")
  [ "${x:-0}" -gt 0 ] && { say "ANOMALY: Xid lines: $x"; exit 1; }
  [ $rc = 0 ] || exit 1
  sleep 3
done
say "LEAK RUN DONE"
