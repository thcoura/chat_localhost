#!/usr/bin/env bash
# lazy_ab.sh (2026-12-04): --no-cache-idle-slots with/without saving purged idle slots to the RAM prompt cache.
# 4 agents x 121K + 3 concurrent turn rounds, then a 5th 307K session overflows the unified KV (idle slots purged),
# then agent 0 returns: restore from RAM (patched) or full reprocess (base). Streamed to live/live.log.
C=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/conc; L=$C/lazy.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
pgrep -x llama-server && { log "ABORT server running"; exit 1; }
for cfg in ${CFGS:-patched base}; do
  case $cfg in patched) B=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/src/build/bin;; base) B=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v13;; esac
  sed "s#^BIN=.*#BIN=$B#" $MODELS_DIR/serve_qwen38_exp.sh > $C/serve_$cfg.sh
  PORT=8081 bash $C/serve_$cfg.sh --no-cache-idle-slots > $C/server_lazy_$cfg.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done
  log "$cfg load ok=$ok"
  [ $ok = 1 ] && python3 - "$cfg" 2>&1 <<'PY' | while IFS= read -r l; do log "$l"; done
import sys, time, threading
sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/live"); import live
cfg = sys.argv[1]; U = "http://127.0.0.1:8081/completion"
live.header(f"teste de slots ({cfg}): 4 agentes de 121K, depois um 5o de 307K estoura o KV, depois o agente 0 volta")
base = open("$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/p128k.txt", encoding="utf-8").read()
big = open("$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/p300k.txt", encoding="utf-8").read()
code = open("$MODELS_DIR/p2p_dual_rtx5080/mtp/code_src.txt", encoding="utf-8").read()
chunks = [code[:17000], code[17000:26000] + code[:8000], code[8000:25000]]
P = [f"Sessão do agente {k}. Projeto {k*7919}.\n\n" + base for k in range(4)]
def req(k, n, out):
    out[k] = live.complete(U, {"prompt": P[k], "n_predict": n, "temperature": 0, "id_slot": k, "cache_prompt": True}, f"{cfg} agente {k}")
def rnd(n):
    out = [None]*4; th = [threading.Thread(target=req, args=(k, n, out)) for k in range(4)]
    t = time.time(); [x.start() for x in th]; [x.join() for x in th]; return out, time.time() - t
out, w = rnd(1); print(f"{cfg} cold 4x121K wall={w:.1f}s")
for r, ch in enumerate(chunks):
    for k in range(4): P[k] += "\n\n<tool_output>\n" + ch + "\n</tool_output>\n"
    out, w = rnd(64)
    print(f"{cfg} round{r+1} wall={w:.1f}s prompt={sum(o['timings']['prompt_n'] for o in out)}")
    for k in range(4): P[k] += out[k]["content"]
t = time.time(); d = live.complete(U, {"prompt": "Sessão grande.\n\n" + big, "n_predict": 1, "temperature": 0, "id_slot": 3, "cache_prompt": True}, f"{cfg} 5o agente 307K no slot 3")
print(f"{cfg} big session prompt_n={d['timings']['prompt_n']} wall={time.time()-t:.1f}s")
P[0] += "\n\n<tool_output>\n" + code[:5000] + "\n</tool_output>\n"
t = time.time(); d = live.complete(U, {"prompt": P[0], "n_predict": 64, "temperature": 0, "id_slot": 0, "cache_prompt": True}, f"{cfg} agente 0 volta")
print(f"{cfg} agent0 returns prompt_n={d['timings']['prompt_n']} cache_n={d['timings'].get('cache_n')} wall={time.time()-t:.1f}s")
PY
  grep -cE "purging slot" $C/server_lazy_$cfg.log | while read n; do log "$cfg purges=$n"; done
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "LAZY DONE"
