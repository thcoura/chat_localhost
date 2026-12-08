#!/usr/bin/env bash
# kv_ab.sh (2026-12-04): KV cache f16 vs q4_0 on Qwen4 layer split, ctx 196608. 121K cold + 256 tokens answering a
# question about the text (temp 0), streamed to live.log. Hypothesis from #27796 / TurboQuant discussion / torad #105:
# the sparse attention path dequantizes the q4_0 cache every decode step.
Q=$MODELS_DIR/qwen4; L=$Q/results/tensor_ab.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
for KV in f16; do
  SM=tensor KV=$KV CTX=196608 $Q/serve_qwen4.sh > $Q/results/server_tensor_$KV.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done
  log "KV=$KV load ok=$ok mem $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
  [ $ok = 1 ] && python3 - "$KV" 2>&1 <<'PY' | while IFS= read -r l; do log "$l"; done
import sys, hashlib; sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/live"); import live
KV = sys.argv[1]; U = "http://127.0.0.1:8081/completion"
base = open("$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/p128k.txt", encoding="utf-8").read()
live.header(f"split tensor, KV {KV}: 121K frio + geração")
d = live.complete(U, {"prompt": base, "n_predict": 1, "temperature": 0, "id_slot": 0, "cache_prompt": True}, f"KV {KV} 121K frio")
t = d["timings"]; print(f"KV={KV} cold pp={t['prompt_per_second']:.1f}")
q = base + "\n\nPergunta: liste os 10 arquivos de código-fonte que aparecem no DOCUMENTO B acima e diga em uma frase o que cada um faz.\nResposta:"
d = live.complete(U, {"prompt": q, "n_predict": 256, "temperature": 0, "id_slot": 0, "cache_prompt": True}, f"KV {KV} geração")
t = d["timings"]; print(f"KV={KV} gen tg={t['predicted_per_second']:.1f} acc={t.get('draft_n_accepted')}/{t.get('draft_n')} md5={hashlib.md5(d['content'].encode()).hexdigest()[:8]}")
PY
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "TENSOR AB DONE"
