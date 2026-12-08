#!/usr/bin/env bash
# fork_ab.sh (2026-12-04): Qwen4 layer split, KV q4_0, MTP n-max 1, ctx 655360: upstream v1.1.1 vs our fork rebased on it
# (fused-dequant FA, positional mask, batched state, MTP prompt window). Neutral long prompts (llama.cpp source code,
# prompts/code_121k|300k.txt) + 256 tokens answering a question about that code, temp 0. Streamed to live.log.
Q=$MODELS_DIR/qwen4; L=$Q/results/pp_ab.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
for cfg in ${CFGS:-forkpp fork}; do
  case $cfg in
    upstream) B=$Q/llama-upstream/build/bin; E=(X=1);;
    forkpp) B=$Q/llama-p2p/build/bin; E=(LLAMA_KPOOL_RESERVE_SEQS=1 LLAMA_PP_ALLOW_OVERRIDES=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512);;
    fork) B=$Q/llama-p2p/build/bin; E=(LLAMA_KPOOL_RESERVE_SEQS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512);;
  esac
  env "${E[@]}" BIN=$B NMAX=1 CTX=655360 $Q/serve_qwen4.sh -ub 256 -ts 57,43 --backend-sampling > $Q/results/server_fork_$cfg.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; pgrep -x llama-server >/dev/null || break; sleep 1; done
  log "$cfg load ok=$ok mem $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
  [ $ok = 1 ] && python3 - "$cfg" 2>&1 <<'PY' | while IFS= read -r l; do log "$l"; done
import sys, hashlib; sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/live"); import live
cfg = sys.argv[1]; U = "http://127.0.0.1:8081/completion"
for P in ("code_121k", "code_300k"):
    text = open(f"$MODELS_DIR/qwen4/prompts/{P}.txt", encoding="utf-8").read()
    live.header(f"{cfg} {P}")
    try:
        d = live.complete(U, {"prompt": text, "n_predict": 256, "temperature": 0, "id_slot": 0, "cache_prompt": False}, f"{cfg} {P}")
        t = d["timings"]
        print(f"{cfg} {P} prompt_n={t['prompt_n']} pp={t['prompt_per_second']:.1f} gen_n={t['predicted_n']} tg={t['predicted_per_second']:.1f} acc={t.get('draft_n_accepted')}/{t.get('draft_n')} md5={hashlib.md5(d['content'].encode()).hexdigest()[:8]}")
    except Exception as e:
        print(f"{cfg} {P} FAILED {e!r}"); break
PY
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "PP AB DONE"
