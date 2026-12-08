#!/usr/bin/env bash
# wait for the running 2-agent benchmark (pid 2802752, deadline 10 min) and its server, then build t48 (change D)
t0=$(date +%s)
while kill -0 2802752 2>/dev/null; do [ $(( $(date +%s) - t0 )) -gt 600 ] && { echo "[$(date +%T)] BUILD t48 FAILED: benchmark still running"; exit 1; }; sleep 5; done
for i in $(seq 1 120); do pgrep -x llama-server >/dev/null || break; sleep 1; done
pgrep -x llama-server >/dev/null && { echo "[$(date +%T)] BUILD t48 FAILED: a server is still up"; exit 1; }
echo "[$(date +%T)] build t48 start"
$MODELS_DIR/qwen4/opt/build_t.sh t48
echo "[$(date +%T)] $(tail -1 $MODELS_DIR/qwen4/results/build_t48.log)"
