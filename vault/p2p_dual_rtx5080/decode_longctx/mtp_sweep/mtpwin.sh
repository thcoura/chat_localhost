#!/usr/bin/env bash
# mtpwin.sh (2026-12-04): LLAMA_MTP_PROMPT_WINDOW=W (draft processes only the last W tokens of each prompt batch).
# Per W: cold chat prompt + 512 generated, a ~5K tool-output turn + 512 generated, at 121K and 307K. Same binary (build/bin).
W0=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/mtp_sweep; L=$W0/win.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
pgrep -x llama-server && { log "ABORT server running"; exit 1; }
for W in ${WINS:-512 0}; do
  env GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=$W PORT=8081 bash $MODELS_DIR/p2p_dual_rtx5080/decode_longctx/results/getn_serve.sh --cache-ram 32768 > $W0/server_w$W.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done
  log "W=$W load ok=$ok"
  [ $ok = 1 ] && python3 - "$W" 2>&1 <<'PY' | while IFS= read -r l; do log "$l"; done
import json, sys, time, urllib.request
W = sys.argv[1]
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
        d = post("/completion", {"prompt": prompt, "n_predict": 512, "seed": 1, "id_slot": 0, "cache_prompt": True})
        tm = d["timings"]; last = d["content"]; dn, da = tm.get("draft_n", 0), tm.get("draft_n_accepted", 0)
        print(f"W={W} {P} {step} prompt_n={tm['prompt_n']} pp={tm['prompt_per_second']:.1f} gen_n={tm['predicted_n']} tg={tm['predicted_per_second']:.1f} acc={da/max(dn,1):.3f} ({da}/{dn})")
PY
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "WIN DONE"
