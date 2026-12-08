#!/usr/bin/env bash
# run_stress.sh: full-context (~637K tokens) QA stress test, layer (baseline, the user's server profile)
# vs tensor latest (patched binary: P2P all-reduce, hybrid copy, overlap, Q8 + 1 BF16 outlier per block).
# Then the old needle test (needle.py, unchanged) on tensor latest, for continuity with the earlier runs.
# Same server flags in both modes: ctx 675840, np 4, unified KV, q4_0 KV, YaRN, same template and sampling.
set -u
S=$MODELS_DIR/p2p_dual_rtx5080/longctx/stress
O=$S/out; mkdir -p $O
PY=python3
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
PATCH=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/src/build/bin/llama-server
CTX=675840; NATIVE=262144; SCALE=$(python3 -c "print(round($CTX/$NATIVE, 4))")
log() { echo "[$(date '+%F %T')] $*" >> $O/progress.txt; }
health() { curl -sf -m 3 http://localhost:8080/health >/dev/null; }
start_server() {  # name, command...
  local name=$1; shift
  bash $MODELS_DIR/p2p_dual_rtx5080/llama_ab/snapshot_state.sh $O/state_before_$name.txt
  "$@" > $O/server_$name.log 2>&1 &
  SPID=$!; local ok=0
  for i in $(seq 1 600); do health && { ok=1; break; }; kill -0 $SPID 2>/dev/null || break; sleep 1; done
  log "$name load ok=$ok after ${i}s"; [ $ok = 1 ]
}
stop_server() {
  bash $MODELS_DIR/p2p_dual_rtx5080/llama_ab/snapshot_state.sh $O/state_after_$1.txt
  kill -TERM $SPID 2>/dev/null; for i in $(seq 1 30); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
  kill -0 $SPID 2>/dev/null && kill -KILL $SPID; log "$1 stopped"
}
pgrep -x llama-server && { log "ABORT: llama-server already running"; exit 1; }

if start_server layer env PORT=8080 $MODELS_DIR/serve_qwen38_np4.sh; then
  $PY $S/run_stress.py $O/qa_layer.jsonl >> $O/qa_layer.log 2>&1; log "layer QA exit=$?"
fi
stop_server layer

TENSOR_ENV=(GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216
            GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1)
if start_server tensor env "${TENSOR_ENV[@]}" $PATCH -m "$M" --alias qwen3.8-27b --jinja \
     --chat-template-file $MODELS_DIR/qwen38_template.jinja -c $CTX -np 4 --kv-unified -ngl 999 -sm tensor \
     -fa on -ctk q4_0 -ctv q4_0 --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx $NATIVE \
     --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 0.0.0.0 --port 8080; then
  $PY $S/run_stress.py $O/qa_tensor.jsonl >> $O/qa_tensor.log 2>&1; log "tensor QA exit=$?"
  for spec in "65536 0.5" "262144 0.5" "630000 0.1" "630000 0.5" "630000 0.9"; do
    set -- $spec
    timeout -s TERM 7200 $PY $MODELS_DIR/tests/needle.py $1 $2 >> $O/needle_tensor.txt 2>&1
    log "tensor needle $1 $2 exit=$? $(tail -1 $O/needle_tensor.txt | grep -oE 'ok=(True|False)|secs=[0-9]+' | tr '\n' ' ')"
  done
fi
stop_server tensor
log "STRESS DONE"
