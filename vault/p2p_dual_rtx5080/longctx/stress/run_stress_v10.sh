#!/usr/bin/env bash
# run_stress_v10.sh: full-context (~637K) QA of the v10 candidate (bin_v10, tensor+MTP3, events, GDN relax, ncols2=2, -b 8192),
# all 25 questions, then the 7 questions the layer run did not reach (E2..H2) on the user's layer profile. 2026-12-04
set -u
S=$MODELS_DIR/p2p_dual_rtx5080/longctx/stress; O=$S/out; mkdir -p $O; PY=python3
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1); B=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v10
CTX=675840; NATIVE=262144; SCALE=$(python3 -c "print(round($CTX/$NATIVE, 4))")
log() { echo "[$(date '+%F %T')] $*" >> $O/progress.txt; }
health() { curl -sf -m 3 http://localhost:8080/health >/dev/null; }
start_server() { local name=$1; shift; "$@" > $O/server_$name.log 2>&1 & SPID=$!; local ok=0
  for i in $(seq 1 600); do health && { ok=1; break; }; kill -0 $SPID 2>/dev/null || break; sleep 1; done
  log "$name load ok=$ok after ${i}s"; [ $ok = 1 ]; }
stop_server() { kill -TERM $SPID 2>/dev/null; for i in $(seq 1 30); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
  kill -0 $SPID 2>/dev/null && kill -KILL $SPID; log "$1 stopped"; }
pgrep -x llama-server && { log "ABORT: llama-server already running"; exit 1; }
E=(LD_LIBRARY_PATH=$B GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216
   GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32
   LLAMA_SPLIT_OVERLAP=1 GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1)
log "=== v10 stress start"
if start_server v10 env "${E[@]}" $B/llama-server -m "$M" --alias qwen3.8-27b --jinja \
     --chat-template-file $MODELS_DIR/qwen38_template.jinja -c $CTX -np 4 --kv-unified -ngl 999 -sm tensor \
     -fa on -ctk q4_0 -ctv q4_0 --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx $NATIVE \
     --spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0 -b 8192 \
     --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 127.0.0.1 --port 8080; then
  $PY $S/run_stress.py $O/qa_v10.jsonl >> $O/qa_v10.log 2>&1; log "v10 QA exit=$?"
fi
stop_server v10
if start_server layer env PORT=8080 $MODELS_DIR/serve_qwen38_np4.sh; then
  $PY $S/run_stress.py $O/qa_layer.jsonl E2,F1,F2,G1,G2,H1,H2 >> $O/qa_layer.log 2>&1; log "layer rest QA exit=$?"
fi
stop_server layer
log "STRESS V10 DONE"
