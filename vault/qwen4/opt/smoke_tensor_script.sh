#!/usr/bin/env bash
# smoke test of ~/models/serve_qwen4_tensor.sh as it is (port 8081): load, 121K prompt, 64 tokens
Q=$MODELS_DIR/qwen4; L=$Q/results/smoke_tensor.txt
pgrep -x llama-server >/dev/null && { echo "[$(date +%T)] a llama-server is running, not started" >> $L; exit 1; }
PORT=8081 $MODELS_DIR/serve_qwen4_tensor.sh > $Q/results/server_smoke_tensor.log 2>&1 &
ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; pgrep -x llama-server >/dev/null || [ $i -lt 5 ] || break; sleep 1; done
echo "[$(date +%T)] load ok=$ok mem $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ') $(head -1 $Q/results/server_smoke_tensor.log | cut -c1-80)" >> $L
[ $ok = 1 ] && python3 - <<'PY' >> $L 2>&1
import json, urllib.request, hashlib, time
t=open("$MODELS_DIR/qwen4/prompts/code_121k.txt", encoding="utf-8").read()
d=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/completion", data=json.dumps({"prompt":t,"n_predict":64,"temperature":0,"id_slot":0,"cache_prompt":False}).encode(), headers={"content-type":"application/json"}), timeout=1800))
tm=d.get("timings",{}); print(time.strftime("[%H:%M:%S]"), "smoke 121K prompt_n", tm.get("prompt_n"), "pp %.1f tg %.1f" % (tm.get("prompt_per_second",0), tm.get("predicted_per_second",0)), "md5", hashlib.md5(d.get("content","").encode()).hexdigest()[:8])
PY
echo "[$(date +%T)] mem after $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ') errors=$(grep -ciE 'CUDA error|GGML_ASSERT|out of memory' $Q/results/server_smoke_tensor.log)" >> $L
SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
echo "[$(date +%T)] SMOKE DONE" >> $L
