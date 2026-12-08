#!/usr/bin/env bash
# prefix_bench.sh (2026-12-05): MTP draft head over a vocabulary prefix (LLAMA_MTP_DRAFT_PREFIX) on the PR #22673 reference
# benchmark (bench/mtp-bench.py: 9 chat prompts by category, max_tokens 192, seed 42), production flags. CFGS="full p124160 ..."
Q=$MODELS_DIR/qwen4; L=$Q/results/prefix_bench.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
for cfg in ${CFGS:-full p124160}; do
  XE=(X=1); case $cfg in full) ;; *x) N=${cfg#p}; N=${N%x}; XE=(LLAMA_MTP_DRAFT_PREFIX=$N LLAMA_MTP_DRAFT_VOCAB=$Q/opt/fr_prefix/draft_extra_$N.txt);; *) XE=(LLAMA_MTP_DRAFT_PREFIX=${cfg#p});; esac
  env "${XE[@]}" NOOT=1 LLAMA_MTP_DEVICE_WAIT=1 LLAMA_MTP_EARLY=1 LLAMA_KPOOL_RESERVE_SEQS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512 \
    BIN=${PBIN:-$Q/bin_wip_dp} NMAX=1 CTX=1048576 $Q/serve_qwen4.sh -ngl 999 -ub 256 -ts 54,46 --backend-sampling > $Q/results/server_prefix_$cfg.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; pgrep -x llama-server >/dev/null || break; sleep 1; done
  log "$cfg load ok=$ok env=${XE[*]}"
  [ $ok = 1 ] && python3 $Q/bench/mtp-bench.py --url http://127.0.0.1:8081 --out $Q/results/prefix_bench_$cfg.json 2>&1 | while IFS= read -r l; do log "$cfg $l"; done
  [ $ok = 1 ] && log "$cfg pt $(python3 $Q/opt/fr_prefix/pt_accept.py http://127.0.0.1:8081) mem $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
  grep -m1 "MTP draft head" $Q/results/server_prefix_$cfg.log | while IFS= read -r l; do log "$cfg $l"; done
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "PREFIX BENCH DONE"
