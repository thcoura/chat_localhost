#!/usr/bin/env bash
# frv_bench.sh (2026-12-04): acceptance and speed of the reduced MTP draft head (LLAMA_MTP_DRAFT_VOCAB) on the reference
# benchmark of llama.cpp PR #22673 (bench/mtp-bench.py: 9 chat prompts by category, max_tokens 192, seed 42), q4 v3 flags.
Q=$MODELS_DIR/qwen4; L=$Q/results/frv_bench.txt; V=$Q/opt/fr_vocab
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
for cfg in ${CFGS:-v3 frv16k}; do
  XE=(X=1); B=$Q/bin_q4_v3
  case $cfg in frv*) B=$Q/bin_wip_frv; K=${cfg#frv}; K=${K%g0}; K=${K/16k/16384}; K=${K/32k/32768}; K=${K/49k/49152}; XE=(LLAMA_MTP_DRAFT_VOCAB=$V/draft_vocab_$K.txt); [[ $cfg == *g0 ]] && XE+=(LLAMA_MTP_DRAFT_VOCAB_DEV=0);; esac
  env "${XE[@]}" LLAMA_MTP_DEVICE_WAIT=1 LLAMA_MTP_EARLY=1 LLAMA_KPOOL_RESERVE_SEQS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512 \
    BIN=$B NMAX=1 CTX=1048576 $Q/serve_qwen4.sh -ngl 999 -ub 256 -ts 54,46 --backend-sampling > $Q/results/server_frvb_$cfg.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; pgrep -x llama-server >/dev/null || break; sleep 1; done
  log "$cfg load ok=$ok mem $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ') env=${XE[*]}"
  [ $ok = 1 ] && python3 $Q/bench/mtp-bench.py --url http://127.0.0.1:8081 --out $Q/results/frv_bench_$cfg.json 2>&1 | while IFS= read -r l; do log "$cfg $l"; done
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "FRV BENCH DONE"
