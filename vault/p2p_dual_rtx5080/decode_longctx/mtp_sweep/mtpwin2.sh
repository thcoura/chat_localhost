#!/usr/bin/env bash
# mtpwin2.sh (2026-12-04): draft prompt window W and draft KV window N, temp 0 (identical text across cfgs), streamed to live.log.
W0=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/mtp_sweep; L=$W0/win2.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
pgrep -x llama-server && { log "ABORT server running"; exit 1; }
for C in ${CFGS:-512:0 256:0 1024:0 2048:0 512:4096 512:32768}; do
  W=${C%%:*}; N=${C##*:}
  env GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=$W LLAMA_MTP_KV_WINDOW=$N PORT=8081 \
    bash $MODELS_DIR/p2p_dual_rtx5080/decode_longctx/results/getn_serve.sh --cache-ram 32768 > $W0/server_w${W}_n$N.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done
  log "W=$W N=$N load ok=$ok"
  [ $ok = 1 ] && python3 - "$W" "$N" 2>&1 <<'PY' | while IFS= read -r l; do log "$l"; done
import json, sys, hashlib, urllib.request
sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/live"); import live
W, N = sys.argv[1], sys.argv[2]
live.header(f"teste janela do rascunho MTP: prompt W={W}, KV N={N}")
def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081" + path,
        data=json.dumps(body).encode(), headers={"content-type": "application/json"}), timeout=7200))
code = open("$MODELS_DIR/p2p_dual_rtx5080/mtp/code_src.txt", encoding="utf-8").read()
for P in ("p128k", "p300k"):
    base = open(f"$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/{P}.txt", encoding="utf-8").read()
    msgs = [{"role": "user", "content": base + "\n\nResuma o documento acima em 10 tópicos detalhados."}]
    for step in ("cold", "turn"):
        if step == "turn":
            msgs = msgs + [{"role": "assistant", "content": last}, {"role": "user", "content": "<tool_output>\n" + code[:17000] + "\n</tool_output>\nExplique o código acima em detalhes."}]
        prompt = post("/apply-template", {"messages": msgs})["prompt"]
        d = live.complete("http://127.0.0.1:8081/completion", {"prompt": prompt, "n_predict": 512, "temperature": 0, "id_slot": 0, "cache_prompt": True}, f"W={W} N={N} {P} {step}")
        tm = d["timings"]; last = d["content"]; dn, da = tm.get("draft_n", 0), tm.get("draft_n_accepted", 0)
        print(f"W={W} N={N} {P} {step} prompt_n={tm['prompt_n']} pp={tm['prompt_per_second']:.1f} gen_n={tm['predicted_n']} tg={tm['predicted_per_second']:.1f} acc={da/max(dn,1):.3f} ({da}/{dn}) md5={hashlib.md5(last.encode()).hexdigest()[:8]}")
PY
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "WIN2 DONE"
