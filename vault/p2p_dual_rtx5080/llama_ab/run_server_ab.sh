#!/usr/bin/env bash
# run_server_ab.sh: the REAL server profile (np4, unified KV, 660K ctx, q4_0 KV, YaRN) in two split modes,
# each measured with the previous agent's tool $MODELS_DIR/tests/bench_np.py:
#   S_layer  : $MODELS_DIR/serve_qwen38_np4.sh unchanged (layer split, -ts 33,31, -ot overrides)
#   S_tensor : same flags, but -sm tensor (no -ts / -ot) and GGML_CUDA_ALLREDUCE=internal
# The server was NOT running before this test; it is stopped again at the end.
set -u
D=$MODELS_DIR/p2p_dual_rtx5080/llama_ab
O=$D/S_server; mkdir -p $O
PY=python3
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
CTX=675840; NATIVE=262144; SCALE=$(python3 -c "print(round($CTX/$NATIVE, 4))")
health() { curl -sf -m 3 http://localhost:8080/health >/dev/null; }
run_one() { # name, then the command
  local name=$1; shift
  bash $D/snapshot_state.sh $O/state_before_$name.txt
  "$@" > $O/server_$name.log 2>&1 &
  local pid=$!; local ok=0
  for i in $(seq 1 300); do health && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 1; done
  echo "[$(date +%T)] $name load ok=$ok after ${i}s; VRAM: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')" >> $O/progress.txt
  if [ $ok = 1 ]; then
    timeout -s TERM 1800 $PY $MODELS_DIR/tests/bench_np.py > $O/bench_np_$name.txt 2>&1
    echo "[$(date +%T)] $name bench exit=$?" >> $O/progress.txt
  else
    grep -E ' E |error|out of memory|failed' $O/server_$name.log | tail -5 >> $O/progress.txt
  fi
  bash $D/snapshot_state.sh $O/state_after_$name.txt
  kill -TERM $pid 2>/dev/null; for i in $(seq 1 30); do kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill -0 $pid 2>/dev/null && kill -KILL $pid
  echo "[$(date +%T)] $name stopped" >> $O/progress.txt
}
pgrep -x llama-server && { echo "ABORT: llama-server already running" >> $O/progress.txt; exit 1; }
run_one S_layer env PORT=8080 $MODELS_DIR/serve_qwen38_np4.sh
run_one S_tensor env GGML_CUDA_ALLREDUCE=internal $LLAMA_UPSTREAM_DIR/build/bin/llama-server \
  -m "$M" --alias qwen3.8-27b --jinja --chat-template-file $MODELS_DIR/qwen38_template.jinja \
  -c $CTX -np 4 --kv-unified -ngl 999 -sm tensor -fa on -ctk q4_0 -ctv q4_0 \
  --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx $NATIVE \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 0.0.0.0 --port 8080
echo "[$(date +%T)] SERVER AB DONE" >> $O/progress.txt
