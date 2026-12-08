#!/usr/bin/env bash
# conc_ab.sh (2026-12-04): 4 simultaneous agents (np 4, kv unified), each with its own ~121K context (distinct prefix).
# Phase cold: 4 concurrent fills (n_predict 1). Then 3 rounds: each agent appends a ~5K tool output and generates 256
# (temp 0), the 4 requests concurrent. Per cfg: exp (v11) and layer (np4, upstream). Port 8081.
C=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/conc; L=$C/conc.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
pgrep -x llama-server && { log "ABORT server running"; exit 1; }
for cfg in ${CFGS:-exp layer}; do
  case $cfg in exp) S=$MODELS_DIR/serve_qwen38_exp.sh;; expb) S=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/results/getn_serve.sh; export GGML_META_GET_N=1 GGML_META_SET_N=1;; layer) S=$MODELS_DIR/serve_qwen38_np4.sh;; esac
  PORT=8081 bash $S ${XARGS:-} > $C/server_$cfg${TAG:-}.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done
  log "$cfg${TAG:-} load ok=$ok args=${XARGS:-}"
  [ $ok = 1 ] && python3 - "$cfg" 2>&1 <<'PY' | while IFS= read -r l; do log "$l"; done
import json, sys, time, threading, urllib.request
cfg = sys.argv[1]
base = open("$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/p128k.txt", encoding="utf-8").read()
code = open("$MODELS_DIR/p2p_dual_rtx5080/mtp/code_src.txt", encoding="utf-8").read()
chunks = [code[:17000], code[17000:26000] + code[:8000], code[8000:25000]]
N = 4
prompts = [f"Sessão do agente {k}. Projeto {k*7919}.\n\n" + base for k in range(N)]
def req(k, n, out):
    b = {"prompt": prompts[k], "n_predict": n, "temperature": 0, "seed": 1, "id_slot": k, "cache_prompt": True}
    t = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/completion",
        data=json.dumps(b).encode(), headers={"content-type": "application/json"}), timeout=7200))
    out[k] = (d, time.time() - t)
def rnd(n):
    out = [None]*N; th = [threading.Thread(target=req, args=(k, n, out)) for k in range(N)]
    t = time.time(); [x.start() for x in th]; [x.join() for x in th]; return out, time.time() - t
out, w = rnd(1)
pn = sum(o[0]["timings"]["prompt_n"] for o in out)
print(f"{cfg} cold N={N} prompt_tokens={pn} wall={w:.1f}s aggregate_pp={pn/w:.0f} tok/s")
for r, ch in enumerate(chunks):
    for k in range(N):
        prompts[k] += "\n\n<tool_output>\n" + ch + "\n</tool_output>\n"
    out, w = rnd(256)
    pn = sum(o[0]["timings"]["prompt_n"] for o in out); gn = sum(o[0]["timings"]["predicted_n"] for o in out)
    per = " ".join(f"[pp={o[0]['timings']['prompt_per_second']:.0f} tg={o[0]['timings']['predicted_per_second']:.1f} n={o[0]['timings']['predicted_n']} w={o[1]:.1f}]" for o in out)
    print(f"{cfg} round{r+1} wall={w:.1f}s prompt={pn} gen={gn} aggregate_gen={gn/w:.1f} tok/s {per}")
    for k in range(N):
        prompts[k] += out[k][0]["content"]
PY
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "CONC DONE"
