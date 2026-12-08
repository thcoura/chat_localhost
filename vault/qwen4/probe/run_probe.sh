#!/usr/bin/env bash
# run_probe.sh (2026-12-04): F2/H2 variance and levers at 977K on Qwen4 q4 v2. c0 base, c1 reasoning xhigh, c2 indexer top_k 4096.
P=$MODELS_DIR/qwen4/probe; L=$P/probe.txt; C=$MODELS_DIR/qwen4/ctx1m/context.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
start(){ PORT=8081 $MODELS_DIR/serve_qwen4_exp.sh --slot-save-path $P "$@" > $P/server_$TAGS.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done; log "server $TAGS $* ok=$ok"; }
stop(){ SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP; for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done; }
TAGS=base; start
python3 $P/probe.py c0_base $C $P/probe.jsonl 2>&1 | while IFS= read -r l; do log "$l"; done
python3 $P/probe.py c1_xhigh $C $P/probe.jsonl xhigh 2>&1 | while IFS= read -r l; do log "$l"; done
stop
TAGS=topk4096; start --override-kv qwen4exp.attention.indexer.top_k=int:4096
python3 $P/probe.py c2_topk4096 $C $P/probe.jsonl 2>&1 | while IFS= read -r l; do log "$l"; done
stop
log "PROBE DONE"
