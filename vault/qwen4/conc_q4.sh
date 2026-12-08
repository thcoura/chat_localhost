#!/usr/bin/env bash
# conc_q4.sh (2026-12-04): 4 simultaneous agents on Qwen4 q4 v1 (serve_qwen4_exp.sh), each with its own ~118K context of
# llama.cpp source (distinct header), then 3 rounds: each agent appends ~5K of other source and generates 64 (temp 0),
# the 4 requests concurrent. Same protocol as decode_longctx/conc/conc_ab.sh (Qwen3.8 v14: cold 180 s, rounds 12 s).
Q=$MODELS_DIR/qwen4; L=$Q/results/conc_q4.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
PORT=8081 $MODELS_DIR/serve_qwen4_exp.sh > $Q/results/server_conc_q4.log 2>&1 &
ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done
log "q4v1 load ok=$ok mem $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
[ $ok = 1 ] && python3 - 2>&1 <<'PY' | while IFS= read -r l; do log "$l"; done
import sys, time, threading; sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/live"); import live
U = "http://127.0.0.1:8081/completion"
base = open("$MODELS_DIR/qwen4/prompts/code_121k.txt", encoding="utf-8").read()
base = base[:base.rindex("\n\nPergunta:")]
extra = open("$MODELS_DIR/qwen4/prompts/code_300k.txt", encoding="utf-8").read()[400000:]
chunks = [extra[0:17000], extra[17000:34000], extra[34000:51000]]
P = [f"Sessão do agente {k}. Projeto {k*7919}.\n\n" + base for k in range(4)]
live.header("4 agentes simultâneos na q4 v1 (código do llama.cpp)")
def req(k, n, out):
    out[k] = live.complete(U, {"prompt": P[k], "n_predict": n, "temperature": 0, "id_slot": k, "cache_prompt": True}, f"agente {k}")
def rnd(n):
    out = [None]*4; th = [threading.Thread(target=req, args=(k, n, out)) for k in range(4)]
    t = time.time(); [x.start() for x in th]; [x.join() for x in th]; return out, time.time() - t
out, w = rnd(1); print(f"cold 4 agents prompt={sum(o['timings']['prompt_n'] for o in out)} wall={w:.1f}s")
for r, ch in enumerate(chunks):
    for k in range(4): P[k] += "\n\n<tool_output>\n" + ch + "\n</tool_output>\nResuma o trecho acima em uma frase.\n"
    out, w = rnd(64)
    print(f"round{r+1} wall={w:.1f}s prompt={sum(o['timings']['prompt_n'] for o in out)} gen={sum(o['timings']['predicted_n'] for o in out)}")
    for k in range(4): P[k] += out[k]["content"]
PY
SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
log "CONC Q4 DONE"
