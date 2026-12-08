#!/usr/bin/env bash
# qa_b.sh (2026-12-04): 25-question stress QA at ~637K (longctx/stress/context.txt) on Qwen4 config B
# (655K, KV q4_0, -ub 256, -ts 57,43, MTP 3), streamed to live.log. Same questions, seeds and grading as v10/v14.
Q=$MODELS_DIR/qwen4; L=$Q/results/qa_b.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
CTX=655360 $Q/serve_qwen4.sh -ub 256 -ts 57,43 > $Q/results/server_qa_b.log 2>&1 &
ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done
log "B load ok=$ok mem $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
[ $ok = 1 ] && python3 $MODELS_DIR/p2p_dual_rtx5080/longctx/stress/run_stress_live.py $Q/results/qa_b.jsonl 8081 >> $L 2>&1
log "qa exit=$?"
SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
log "QA B DONE"
