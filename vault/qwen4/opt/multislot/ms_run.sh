#!/usr/bin/env bash
# Test server on 8081 (production t18 settings) + ms_bench.py + SIGINT stop.
# usage: ms_run.sh LABEL [ENV=VALUE ...] -- [extra server args]
# env: BENCH_ARGS (extra args for ms_bench.py), KEEP=1 (leave the server running),
#      SERVE=path (serve script, default serve_qwen4_tensor.sh). NOTE: "--spec-type none" as an extra argument does NOT
#      turn MTP off: --spec-type appends to the list (common/arg.cpp:4363, the log shows "types = none,draft-mtp").
#      For MTP off use SERVE=results/multislot/serve_tensor_nomtp.sh (copy with --spec-type none in place of draft-mtp).
set -u
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot
[ $# -ge 1 ] || { echo "usage: $0 LABEL [ENV=VALUE ...] -- [extra server args]"; exit 2; }
LABEL=$1; shift
ENVS=(); EXTRA=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do ENVS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")
say() { echo "[$(date +%T)] $*"; }
if pgrep -x llama-server > /dev/null; then say "REFUSED: a llama-server process exists (pid $(pgrep -x llama-server | tr '\n' ' '))"; exit 1; fi
[ -f $Q/results/reason_eval/r2.done ] || { say "REFUSED: $Q/results/reason_eval/r2.done does not exist (queue not finished)"; exit 1; }
mkdir -p $D
SLOG=$D/server_$LABEL.log; BJ=$D/bench_$LABEL.jsonl
[ -e "$SLOG" ] && { say "REFUSED: $SLOG already exists (use a new LABEL)"; exit 1; }
SERVE=${SERVE:-$MODELS_DIR/serve_qwen4_tensor.sh}
bash -n $SERVE || { say "serve script syntax error"; exit 1; }
say "start label=$LABEL serve=$SERVE env='${ENVS[*]:-}' extra='${EXTRA[*]:-}'"
nohup env PORT=8081 UB=512 LANES=4 "${ENVS[@]}" $SERVE "${EXTRA[@]}" > $SLOG 2>&1 &
SPID=$!
sleep 2
# the exec chain (nohup, env, script, taskset, llama-server) keeps the PID: wait for the final binary name
t0=$(date +%s)
until [ "$(cat /proc/$SPID/comm 2>/dev/null)" = "llama-server" ]; do
  kill -0 $SPID 2>/dev/null || { say "FAILED: process $SPID gone before llama-server started"; head -20 $SLOG; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 30 ] && { say "FAILED: pid $SPID is not llama-server after 30 s (comm=$(cat /proc/$SPID/comm 2>/dev/null))"; head -20 $SLOG; exit 1; }
  sleep 1
done
say "server pid $SPID (comm llama-server), etime $(ps -o etimes= -p $SPID | tr -d ' ') s"
stop_server() {
  kill -INT $SPID 2>/dev/null
  for i in $(seq 1 60); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
  kill -0 $SPID 2>/dev/null && say "WARNING: server $SPID still alive 60 s after SIGINT (no SIGKILL sent)" || say "server stopped"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu,gpu_recovery_action --format=csv,noheader | tr '\n' ' '; echo
}
t0=$(date +%s); up=0
while [ $(( $(date +%s) - t0 )) -lt 120 ]; do
  kill -0 $SPID 2>/dev/null || { say "FAILED: server died during startup"; break; }
  [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:8081/health)" = 200 ] && { up=1; break; }
  sleep 2
done
ERRL=$(grep -iE "error|failed|abort|illegal|cuda_check" $SLOG | head -8 | cut -c1-220)
[ -n "$ERRL" ] && { say "log error lines:"; echo "$ERRL"; }
if [ $up != 1 ]; then
  say "FAILED: /health not 200 within 120 s (or server died). log tail:"; tail -8 $SLOG | cut -c1-220
  kill -0 $SPID 2>/dev/null && stop_server
  exit 1
fi
say "health ok after $(( $(date +%s) - t0 )) s, process alive: $(ps -o pid,stat,rss,nlwp -p $SPID | tail -1)"
say "bench -> $BJ"
taskset -c 16-31 python3 -u $Q/opt/multislot/ms_bench.py $BJ --port 8081 --server-pid $SPID --label "$LABEL" ${BENCH_ARGS:-}
say "bench exit=$?"
x=$(journalctl -k --since "-20min" --no-pager 2>/dev/null | grep -c "NVRM: Xid"); [ "${x:-0}" -gt 0 ] && say "ANOMALY: $x Xid lines in the kernel log, stop and report"
if [ "${KEEP:-0}" = 1 ]; then say "KEEP=1: server $SPID left running"; exit 0; fi
stop_server
