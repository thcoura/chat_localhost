#!/usr/bin/env bash
# nmax_bench.sh (2026-12-05): MTP draft length (--spec-draft-n-max) on the PR #22673 reference benchmark
# (bench/mtp-bench.py: 9 chat prompts by category, max_tokens 192, seed 42), production flags. CFGS="n1 n2 ..." PBIN=bin
Q=$MODELS_DIR/qwen4; L=$Q/results/nmax_bench.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
for cfg in ${CFGS:-n1 n2}; do
  N=${cfg#n}
  env NOOT=1 LLAMA_MTP_DEVICE_WAIT=1 LLAMA_MTP_EARLY=1 LLAMA_KPOOL_RESERVE_SEQS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512 \
    BIN=${PBIN:-$Q/bin_q4_v18} NMAX=$N CTX=1048576 $Q/serve_qwen4.sh -ngl 999 -ub 256 -ts 54,46 --backend-sampling > $Q/results/server_nmax_$cfg.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; pgrep -x llama-server >/dev/null || break; sleep 1; done
  log "$cfg load ok=$ok"
  [ $ok = 1 ] && python3 $Q/bench/mtp-bench.py --url http://127.0.0.1:8081 --out $Q/results/nmax_bench_$cfg.json 2>&1 | while IFS= read -r l; do log "$cfg $l"; done
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "NMAX BENCH DONE"
