#!/usr/bin/env bash
# mtp_bench_sweep.sh (2026-12-04): MTP draft length on Qwen4 config B with the reference benchmark of llama.cpp PR #22673
# (bench/mtp-bench.py: 9 prompts by category, chat, max_tokens 192, seed 42). n-max 0 = no MTP.
Q=$MODELS_DIR/qwen4; L=$Q/results/mtp_bench.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
for N in 0 1 2 3; do
  NMAX=$N CTX=655360 $Q/serve_qwen4.sh -ub 256 -ts 57,43 > $Q/results/server_mtpb_n$N.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done
  log "n-max=$N load ok=$ok"
  [ $ok = 1 ] && python3 $Q/bench/mtp-bench.py --url http://127.0.0.1:8081 --out $Q/results/mtp_bench_n$N.json 2>&1 | while IFS= read -r l; do log "n=$N $l"; done
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "MTP BENCH DONE"
