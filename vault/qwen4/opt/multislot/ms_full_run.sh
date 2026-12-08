#!/usr/bin/env bash
# Full-context multi-agent benchmark: fresh test server on 8081 (UB=512 LANES=4 CTX=1048576, -np 4 --kv-unified from the
# serve script) + ms_full.py + SIGINT stop. One N per run (the KV fills up: every N needs its own fresh server).
# usage: ms_full_run.sh LABEL N [ENV=VALUE ...] -- [extra server args]
# env: FULL_ARGS (extra args for ms_full.py, e.g. "--round2 --total 900000"), KEEP=1 (leave the server running),
#      SERVE=path (serve script, default serve_qwen4_tensor.sh), CLIENT=path (client, default ms_full.py, e.g. ms_qa.py).
# NOTE: "--spec-type none" as an extra server argument does NOT turn MTP off (it appends to the list).
# Writes results/multislot/full_LABEL_nN.{jsonl,gpu.csv,run.log,started,bench_end,spid,done} and full_server_LABEL_nN.log.
# The .done file (written on every exit after the checks) holds "OK ..." or "FAILED ..." for ms_full_watch.sh.
set -u
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot
[ $# -ge 2 ] || { echo "usage: $0 LABEL N [ENV=VALUE ...] -- [extra server args]"; exit 2; }
LABEL=$1; N=$2; shift 2
case $N in 1|2|3|4) ;; *) echo "N must be 1..4"; exit 2;; esac
ENVS=(); EXTRA=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do ENVS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
EXTRA=("$@")
say() { echo "[$(date +%T)] $*"; }
if pgrep -x llama-server > /dev/null; then say "REFUSED: a llama-server process exists (pid $(pgrep -x llama-server | tr '\n' ' '))"; exit 1; fi
mkdir -p $D
TAG=${LABEL}_n$N
SLOG=$D/full_server_$TAG.log; BJ=$D/full_$TAG.jsonl; RLOG=$D/full_$TAG.run.log
DONE=$D/full_$TAG.done; BEND=$D/full_$TAG.bench_end; STARTED=$D/full_$TAG.started; SPIDF=$D/full_$TAG.spid
for f in $SLOG $BJ $RLOG $DONE $STARTED $BEND $SPIDF $D/full_$TAG.gpu.csv; do
  [ -e "$f" ] && { say "REFUSED: $f already exists (use a new LABEL)"; exit 1; }
done
SERVE=${SERVE:-$MODELS_DIR/serve_qwen4_tensor.sh}
bash -n $SERVE || { say "serve script syntax error"; exit 1; }
SINCE=$(date '+%Y-%m-%d %H:%M:%S')
STATUS="FAILED before the run finished"; SPID=""
finish() { echo "$STATUS $(date '+%F %T')" > $DONE; say "done marker: $STATUS"; }
trap finish EXIT
# CTX override in the env assignments must reach ms_full.py too
CTXV=1048576
for e in "${ENVS[@]:-}"; do case $e in CTX=*) CTXV=${e#CTX=};; esac; done
say "start label=$LABEL n=$N serve=$SERVE env='${ENVS[*]:-}' extra='${EXTRA[*]:-}' full_args='${FULL_ARGS:-}'"
# BIN: the serve script defaults to bin_wip_t43_ur; this benchmark uses t45_ur unless BIN= is given in ENV
nohup env BIN=$MODELS_DIR/qwen4/bin_wip_t45_ur PORT=8081 UB=512 LANES=4 CTX=1048576 "${ENVS[@]}" $SERVE "${EXTRA[@]}" > $SLOG 2>&1 &
SPID=$!
echo $SPID > $SPIDF
sleep 2
t0=$(date +%s)
until [ "$(cat /proc/$SPID/comm 2>/dev/null)" = "llama-server" ]; do
  kill -0 $SPID 2>/dev/null || { say "FAILED: process $SPID gone before llama-server started"; head -20 $SLOG; STATUS="FAILED server process gone at start"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 30 ] && { say "FAILED: pid $SPID is not llama-server after 30 s (comm=$(cat /proc/$SPID/comm 2>/dev/null))"; head -20 $SLOG; STATUS="FAILED pid is not llama-server"; exit 1; }
  sleep 1
done
say "server pid $SPID (comm llama-server), etime $(ps -o etimes= -p $SPID | tr -d ' ') s"
stop_server() {
  kill -INT $SPID 2>/dev/null
  for i in $(seq 1 120); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
  kill -0 $SPID 2>/dev/null && say "WARNING: server $SPID still alive 120 s after SIGINT (no SIGKILL sent)" || say "server stopped"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu,gpu_recovery_action --format=csv,noheader | tr '\n' ' '; echo
}
t0=$(date +%s); up=0
while [ $(( $(date +%s) - t0 )) -lt 180 ]; do
  kill -0 $SPID 2>/dev/null || { say "FAILED: server died during startup"; break; }
  [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:8081/health)" = 200 ] && { up=1; break; }
  sleep 2
done
# benign startup lines of this fork: "common_fit_params ... not implemented for SPLIT_MODE_TENSOR, abort" and
# "backend offload failed for seq_id=N; using CPU sampler" (sampling is always on the CPU with -sm tensor)
ERRL=$(grep -iE "error|failed|abort|illegal|cuda_check" $SLOG | grep -vE "common_fit_params: failed to fit|backend offload failed for seq_id" | head -8 | cut -c1-220)
[ -n "$ERRL" ] && { say "log error lines:"; echo "$ERRL"; }
if [ $up != 1 ]; then
  say "FAILED: /health not 200 within 180 s (or server died). log tail:"; tail -8 $SLOG | cut -c1-220
  kill -0 $SPID 2>/dev/null && stop_server
  STATUS="FAILED server did not become healthy"; exit 1
fi
if [ -n "$ERRL" ]; then
  say "FAILED: error lines in the server log at startup, not running the benchmark"
  stop_server; STATUS="FAILED error lines in the server log"; exit 1
fi
say "health ok after $(( $(date +%s) - t0 )) s, process alive: $(ps -o pid,stat,rss,nlwp -p $SPID | tail -1)"
say "bench -> $BJ (log $RLOG)"
date +%s > $STARTED
taskset -c 16-31 python3 -u ${CLIENT:-$Q/opt/multislot/ms_full.py} $BJ --port 8081 --n $N --ctx $CTXV --server-pid $SPID --label "$LABEL" ${FULL_ARGS:-} > $RLOG 2>&1
RC=$?
rm -f $STARTED; date +%s > $BEND
say "bench exit=$RC"; tail -25 $RLOG
x=$(journalctl -k --since "$SINCE" --no-pager 2>/dev/null | grep -c "NVRM: Xid")
if [ "${x:-0}" -gt 0 ]; then say "ANOMALY: $x 'NVRM: Xid' lines in the kernel log since $SINCE, stop and report"; else say "no NVRM: Xid in the kernel log since $SINCE"; fi
if [ $RC = 0 ] && [ "${x:-0}" = 0 ]; then STATUS="OK bench exit 0"; else STATUS="FAILED bench exit $RC xid=$x"; fi
if [ "${KEEP:-0}" = 1 ]; then say "KEEP=1: server $SPID left running"; exit $RC; fi
stop_server
exit $RC
