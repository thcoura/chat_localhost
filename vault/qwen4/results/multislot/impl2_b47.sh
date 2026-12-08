#!/usr/bin/env bash
# wait for queue 1 (marker line, deadline 20 min), then build t47 (change A)
O=$MODELS_DIR/qwen4/results/multislot/impl2_q1.out; t0=$(date +%s)
until grep -q "QUEUE1 DONE" $O; do [ $(( $(date +%s) - t0 )) -gt 1200 ] && { echo "[$(date +%T)] BUILD t47 FAILED: queue 1 not done in 20 min"; exit 1; }; sleep 5; done
for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
echo "[$(date +%T)] build t47 start"
$MODELS_DIR/qwen4/opt/build_t.sh t47
echo "[$(date +%T)] $(tail -1 $MODELS_DIR/qwen4/results/build_t47.log)"
