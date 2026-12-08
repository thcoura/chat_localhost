#!/usr/bin/env bash
# run_server_longctx.sh: long-context quality of the REAL server profile (np4, unified KV, ctx 675840,
# q4_0 KV, YaRN) in layer and tensor split.
#   needle : $MODELS_DIR/tests/needle.py (previous agent's tool, used unchanged), 64K and 256K at
#            depth 0.5, 630K at depths 0.1 / 0.5 / 0.9  (the previous baseline was layer, 630K, OK)
#   QA     : corpus/qa_corpus.py, 13 questions over the whole test document (312K tokens)
# Waits for the KL run to finish first (GPU is shared). The server is stopped at the end of each mode.
set -u
X=$MODELS_DIR/p2p_dual_rtx5080/longctx
O=$X/server; mkdir -p $O
PY=python3
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
CTX=675840; NATIVE=262144; SCALE=$(python3 -c "print(round($CTX/$NATIVE, 4))")
log() { echo "[$(date +%T)] $*" >> $O/progress.txt; }
until grep -q "KL DONE" $X/kl/progress.txt 2>/dev/null; do sleep 20; done
health() { curl -sf -m 3 http://localhost:8080/health >/dev/null; }
run_mode() {
  local name=$1; shift
  bash $MODELS_DIR/p2p_dual_rtx5080/llama_ab/snapshot_state.sh $O/state_before_$name.txt
  "$@" > $O/server_$name.log 2>&1 &
  local pid=$!; local ok=0
  for i in $(seq 1 300); do health && { ok=1; break; }; kill -0 $pid 2>/dev/null || break; sleep 1; done
  log "$name load ok=$ok after ${i}s"
  if [ $ok = 1 ]; then
    for spec in "65536 0.5" "262144 0.5" "630000 0.1" "630000 0.5" "630000 0.9"; do
      set -- $spec
      timeout -s TERM 7200 $PY $MODELS_DIR/tests/needle.py $1 $2 >> $O/needle_$name.txt 2>&1
      log "$name needle $1 $2 exit=$? $(tail -1 $O/needle_$name.txt | grep -oE 'ok=(True|False)|secs=[0-9]+' | tr '\n' ' ')"
    done
    timeout -s TERM 14400 $PY $X/corpus/qa_corpus.py $O/qa_$name.jsonl > $O/qa_$name.log 2>&1
    log "$name QA exit=$?"
  fi
  bash $MODELS_DIR/p2p_dual_rtx5080/llama_ab/snapshot_state.sh $O/state_after_$name.txt
  kill -TERM $pid 2>/dev/null; for i in $(seq 1 30); do kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill -0 $pid 2>/dev/null && kill -KILL $pid
  log "$name stopped"
}
pgrep -x llama-server && { log "ABORT: llama-server already running"; exit 1; }
run_mode layer env PORT=8080 $MODELS_DIR/serve_qwen38_np4.sh
run_mode tensor env GGML_CUDA_ALLREDUCE=internal $LLAMA_UPSTREAM_DIR/build/bin/llama-server \
  -m "$M" --alias qwen3.8-27b --jinja --chat-template-file $MODELS_DIR/qwen38_template.jinja \
  -c $CTX -np 4 --kv-unified -ngl 999 -sm tensor -fa on -ctk q4_0 -ctv q4_0 \
  --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx $NATIVE \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 0.0.0.0 --port 8080
log "SERVER LONGCTX DONE"
