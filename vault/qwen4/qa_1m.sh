#!/usr/bin/env bash
# qa_1m.sh (2026-12-04): QA sign-off at ~976K tokens (ctx1m/context.txt) on the fork at 1M native context
# (LLAMA_KPOOL_RESERVE_SEQS=1, -ts 54,46), q4 v1 settings otherwise. Streamed to live.log.
Q=$MODELS_DIR/qwen4; L=$Q/results/qa_1m.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
env LLAMA_KPOOL_RESERVE_SEQS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 \
  LLAMA_MTP_PROMPT_WINDOW=512 BIN=${QBIN:-$Q/llama-p2p/build/bin} NMAX=1 CTX=1048576 \
  $Q/serve_qwen4.sh ${QARGS:--ub 256 -ts 54,46 --backend-sampling} --cache-ram 32768 --no-cache-idle-slots > $Q/results/server_qa_1m.log 2>&1 &
ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done
log "1M load ok=$ok mem $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
[ $ok = 1 ] && CTX_FILE=$Q/ctx1m/context.txt python3 $MODELS_DIR/p2p_dual_rtx5080/longctx/stress/run_stress_live.py $Q/results/qa_1m.jsonl 8081 >> $L 2>&1
log "qa exit=$?"
SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
log "QA 1M DONE"
