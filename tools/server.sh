#!/usr/bin/env bash
# server.sh start|stop|status|log qwen4|qwen38
# Starts one of the two servers in the background, waits until /health answers, and stops it again.
# Both servers use both GPUs fully, so only one runs at a time: start refuses while any llama-server runs.
#   start   runs servers/<name>/serve.sh with nohup, log in RUN_DIR/<name>.log, pid in RUN_DIR/<name>.pid.
#           For qwen4 with QCPU set (the default 14,15) it also starts tools/pin_server.sh, as in production.
#   stop    sends TERM to the pid of RUN_DIR/<name>.pid (and the pin helper), KILL after 30 s. It never touches
#           a process this script did not start.
#   status  pid, /health and the port.
#   log     follows the log.
# Environment: RUN_DIR (default <repo>/run), PORT (default 8080), LOAD_TIMEOUT in s (default 600), PIN=0 to skip the
# pin helper, plus every variable of servers/<name>/serve.sh (MODELS_DIR, CTX, QCPU, ...).
set -uo pipefail
REPO_ROOT=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)
RUN_DIR=${RUN_DIR:-$REPO_ROOT/run}
PORT=${PORT:-8080}; export PORT
LOAD_TIMEOUT=${LOAD_TIMEOUT:-600}
CMD=${1:-}; NAME=${2:-}
usage() { echo "usage: $0 start|stop|status|log qwen4|qwen38" >&2; exit 2; }
case $NAME in qwen4|qwen38) ;; *) usage ;; esac
SERVE=$REPO_ROOT/servers/$NAME/serve.sh
PIDF=$RUN_DIR/$NAME.pid; PINF=$RUN_DIR/$NAME.pin.pid; LOG=$RUN_DIR/$NAME.log
log() { echo "[$NAME] $*" >&2; }
healthy() { curl -sf -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; }
alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

stop_pid() {  # pidfile label
  local f=$1 p
  alive "$f" || { rm -f "$f"; return 0; }
  p=$(cat "$f"); log "stopping $2 (pid $p)"
  kill -TERM "$p" 2>/dev/null
  for _ in $(seq 1 60); do kill -0 "$p" 2>/dev/null || break; sleep 0.5; done
  if kill -0 "$p" 2>/dev/null; then log "$2 did not exit after TERM, sending KILL"; kill -KILL "$p" 2>/dev/null; sleep 1; fi
  kill -0 "$p" 2>/dev/null && { log "$2 (pid $p) still alive"; return 1; }
  rm -f "$f"; return 0
}

case $CMD in
start)
  mkdir -p "$RUN_DIR"
  if alive "$PIDF"; then
    healthy && { log "already running and healthy (pid $(cat "$PIDF"), port $PORT)"; exit 0; }
    log "already running (pid $(cat "$PIDF")) but /health does not answer yet"; exit 1
  fi
  if pgrep -x llama-server >/dev/null; then
    log "another llama-server is running (pids: $(pgrep -x llama-server | tr '\n' ' ')). Stop it first."; exit 1
  fi
  if command -v ss >/dev/null && [ -n "$(ss -ltnH "sport = :$PORT" 2>/dev/null)" ]; then
    log "port $PORT is in use"; exit 1
  fi
  [ -x "$SERVE" ] || { log "missing $SERVE"; exit 1; }
  log "starting (log: $LOG)"
  nohup "$SERVE" > "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"   # serve.sh execs llama-server: this pid is the server
  if [ "$NAME" = qwen4 ] && [ "${PIN:-1}" = 1 ]; then
    Q=${QCPU-14,15}
    if [ -n "$Q" ] && [[ $Q == *,* ]]; then
      HEAVY=${Q%%,*} LIGHT=${Q##*,} nohup "$REPO_ROOT/tools/pin_server.sh" > "$RUN_DIR/$NAME.pin.log" 2>&1 < /dev/null &
      echo $! > "$PINF"; log "pin helper started (pid $(cat "$PINF"), main thread on ${Q%%,*}, others on ${Q##*,})"
    fi
  fi
  for i in $(seq 1 "$LOAD_TIMEOUT"); do
    if healthy; then log "ready in ${i}s on port $PORT (pid $(cat "$PIDF"))"; exit 0; fi
    if ! alive "$PIDF"; then
      log "llama-server exited during load, last lines of $LOG:"; tail -15 "$LOG" >&2
      stop_pid "$PINF" "pin helper"; rm -f "$PIDF"; exit 1
    fi
    sleep 1
  done
  log "no /health answer after ${LOAD_TIMEOUT}s, see $LOG"; exit 1 ;;
stop)
  rc=0; stop_pid "$PIDF" "llama-server" || rc=1; stop_pid "$PINF" "pin helper" || rc=1
  [ $rc = 0 ] && log "stopped"; exit $rc ;;
status)
  if alive "$PIDF"; then
    if healthy; then log "running, pid $(cat "$PIDF"), port $PORT, healthy"; else log "running, pid $(cat "$PIDF"), port $PORT, /health does not answer"; fi
    alive "$PINF" && log "pin helper running, pid $(cat "$PINF")"
    exit 0
  fi
  log "not running (from this script)"; exit 3 ;;
log)
  [ -f "$LOG" ] || { log "no log at $LOG"; exit 1; }
  exec tail -f "$LOG" ;;
*) usage ;;
esac
