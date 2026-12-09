#!/usr/bin/env bash
# lclaude: opens Claude Code on the local Qwen4-35B-A3B server (port 8080).
# If the Qwen4 server is not loaded it starts it first (production script), waits until it is ready, and then
# opens claude with the local server settings and --dangerously-skip-permissions. Extra arguments go to claude.
# Environment: LCLAUDE_PORT (default 8080), LCLAUDE_LOAD_TIMEOUT in seconds (default 300).
# Previous version (Qwen3.8): lclaude.sh.pre_qwen4.
set -uo pipefail
DIR=$MODELS_DIR
PORT=${LCLAUDE_PORT:-8080}
MODEL=qwen4-35b-a3b
SERVE=$DIR/serve_qwen4_exp.sh
LOG=$DIR/qwen4_server.log
SETTINGS=$CLAUDE_CONFIG
PIN=$DIR/qwen4/opt/pin_server.sh
say() { echo "[lclaude] $*" >&2; }

loaded_model() { curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -o '"id":"[^"]*"' | head -1 | cut -d'"' -f4; }
healthy() { curl -s -m 3 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; }

M=$(loaded_model)
if [ "$M" = "$MODEL" ] && healthy; then
  say "Qwen4 server already loaded on port $PORT"
else
  if [ -n "$M" ]; then
    say "port $PORT is serving another model ($M). Stop that server first, then run lclaude again."; exit 1
  fi
  if pgrep -x llama-server >/dev/null; then
    say "a llama-server process exists but port $PORT does not answer as $MODEL. Not starting a second one."; exit 1
  fi
  [ -x "$SERVE" ] || { say "server script not found: $SERVE"; exit 1; }
  # the helper that keeps the server main thread on its own CPU
  if [ -x "$PIN" ] && ! pgrep -f "[p]in_server.sh" >/dev/null; then
    (cd "$DIR/qwen4" && setsid nohup bash opt/pin_server.sh >/dev/null 2>&1 &)
  fi
  say "starting the Qwen4 server (log: $LOG)"
  (PORT=$PORT setsid nohup "$SERVE" > "$LOG" 2>&1 &)
  T=${LCLAUDE_LOAD_TIMEOUT:-300}; t0=$(date +%s)
  until healthy && [ "$(loaded_model)" = "$MODEL" ]; do
    if [ $(( $(date +%s) - t0 )) -ge 5 ] && ! pgrep -x llama-server >/dev/null; then
      say "the server exited while loading. Last lines of the log:"; tail -5 "$LOG" >&2; exit 1
    fi
    if [ $(( $(date +%s) - t0 )) -gt "$T" ]; then say "server not ready after $T s, see $LOG"; exit 1; fi
    sleep 2
  done
  say "Qwen4 server ready after $(( $(date +%s) - t0 )) s"
fi
[ -f "$SETTINGS" ] || { say "settings file not found: $SETTINGS"; exit 1; }
unset ANTHROPIC_API_KEY      # a real key would take precedence over the local token
exec claude --settings "$SETTINGS" --dangerously-skip-permissions "$@"
