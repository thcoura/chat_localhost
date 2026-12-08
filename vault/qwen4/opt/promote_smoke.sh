#!/usr/bin/env bash
# Smoke test of the production script as it is, on port 8081: load, switches in the process environment, greedy md5
# of the short prompt, 4 simultaneous chats, one chat with a small reasoning budget (forced message), clean exit.
Q=$MODELS_DIR/qwen4; L=$Q/results/promote_smoke.txt; SL=$Q/results/server_promote_smoke.log
echo "--- promote smoke $(date '+%F %T')" >> $L
pgrep -x llama-server >/dev/null && { echo "a llama-server is running, not started" >> $L; exit 1; }
PORT=8081 $MODELS_DIR/serve_qwen4_exp.sh > $SL 2>&1 &
ok=0; for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; pgrep -x llama-server >/dev/null || [ $i -lt 5 ] || break; sleep 1; done
SP=$(pgrep -x llama-server | head -1)
echo "[$(date +%T)] load ok=$ok after ${i}s pid=$SP exe=$(readlink /proc/$SP/exe | sed 's#.*/qwen4/##') mem $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ') $(head -1 $SL | cut -c1-90)" >> $L
[ $ok = 1 ] || { echo "LOAD FAILED" >> $L; tail -5 $SL | cut -c1-200 >> $L; exit 1; }
echo "switches in the process: $(tr '\0' '\n' < /proc/$SP/environ | grep -c '^GGML_SCHED_INPUT_PACK=1\|^GGML_BACKEND_SYNC_SKIP_IDLE=1\|^LLAMA_PLE_PREFETCH_SKIP_SMALL=16\|^LLAMA_HOST_READ_EVENT_SMALL_UBATCH=16\|^LLAMA_RBUDGET_CANDIDATES=1\|^GGML_CUDA_GDN_PROLOGUE=1\|^GGML_CUDA_SSM_CONV_STATE=1\|^LLAMA_DECODE_PREP=1\|^LLAMA_SERVER_CTX_GUARD=1') of 9, threads line: $(grep -o 'n_threads = [0-9]*' $SL | head -1)" >> $L
python3 - >> $L 2>&1 <<'PY'
import json, urllib.request, hashlib, threading, time
B="http://127.0.0.1:8081"
def post(path, body, timeout=600):
    return json.load(urllib.request.urlopen(urllib.request.Request(B+path, data=json.dumps(body).encode(), headers={"content-type":"application/json"}), timeout=timeout))
t=open("$MODELS_DIR/qwen4/prompts/prompt_20k.txt", encoding="utf-8").read()
d=post("/completion", {"prompt":t,"id_slot":0,"cache_prompt":False,"temperature":0,"n_predict":48})
print("greedy short prompt: md5", hashlib.md5(d["content"].encode()).hexdigest()[:8], "(reference 12294fd2) tg %.0f tok/s" % d["timings"]["predicted_per_second"])
d=post("/completion", {"prompt":t,"id_slot":0,"cache_prompt":False,"n_predict":200,"seed":7})
print("default sampling: %.0f tok/s, draft accepted %s of %s" % (d["timings"]["predicted_per_second"], d["timings"].get("draft_n_accepted"), d["timings"].get("draft_n")))
out={}
def chat(i):
    a=17+i
    r=post("/v1/chat/completions", {"messages":[{"role":"user","content":f"What is {a} times 23? Reply with the number only."}], "max_tokens":2000, "temperature":0})
    out[i]=(a*23, (r["choices"][0]["message"].get("content") or "").strip()[:40])
th=[threading.Thread(target=chat, args=(i,)) for i in range(4)]
[x.start() for x in th]; [x.join() for x in th]
print("4 simultaneous chats:", " | ".join(f"expected {out[i][0]} got {out[i][1]!r}" for i in range(4)), "| all correct:", all(str(out[i][0]) in out[i][1] for i in range(4)))
CUE="\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"
r=post("/v1/chat/completions", {"messages":[{"role":"user","content":"Find the number of ordered pairs (a,b) of positive integers with a+b=1000 such that neither a nor b has a zero digit. Think carefully."}], "max_tokens":1500, "temperature":0, "reasoning_effort":"high", "reasoning_budget_tokens":200, "reasoning_budget_message":CUE})
m=r["choices"][0]["message"]; rc=m.get("reasoning_content") or ""
print("chat with a reasoning budget of 200: forced message present:", "Considering the limited time by the user" in rc, "| answer non-empty:", bool((m.get("content") or "").strip()), "| completion tokens", r["usage"]["completion_tokens"], "| finish", r["choices"][0]["finish_reason"])
PY
echo "[$(date +%T)] mem after $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ') error lines=$(grep -c ' E \|CUDA error\|GGML_ASSERT\|out of memory' $SL) candidates path in use: $(grep -c 'not compatible with reasoning budget' $SL) budget warnings" >> $L
kill -INT $SP; for i in $(seq 1 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done
echo "[$(date +%T)] exit after ${i}s, server left: $(pgrep -x llama-server | wc -l), last lines:" >> $L; tail -3 $SL | cut -c1-160 >> $L
echo "[$(date +%T)] SMOKE DONE" >> $L
