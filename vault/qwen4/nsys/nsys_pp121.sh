#!/usr/bin/env bash
# nsys_pp121.sh (2026-12-05): profile of one cold 121K prompt (n_predict 1) on the tensor full config
N=$MODELS_DIR/qwen4/nsys; export TMPDIR=$N/.tmp; mkdir -p $TMPDIR; L=$N/prod_gen.txt
env LLAMA_KPOOL_RESERVE_SEQS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512 \
  BIN=$PBIN NMAX=1 CTX=1048576 \
  nsys profile -f true -o $N/$PNAME --trace=cuda,osrt --cuda-graph-trace=node --sample=cpu --cpuctxsw=none \
  $MODELS_DIR/qwen4/serve_qwen4.sh ${PARGS} > $N/server_pp121.log 2>&1 &
for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && break; sleep 1; done
echo "[$(date +%T)] pp121 up load=$(cut -d' ' -f1 /proc/loadavg)" >> $L
python3 - <<'PY' >> $L 2>&1
import json, urllib.request, time
U="http://127.0.0.1:8081/completion"
t=open("$MODELS_DIR/qwen4/prompts/code_121k.txt", encoding="utf-8").read(); t0=time.time()
d=json.load(urllib.request.urlopen(urllib.request.Request(U, data=json.dumps({"prompt":t,"n_predict":1,"temperature":0,"id_slot":0,"cache_prompt":False}).encode(), headers={"content-type":"application/json"}), timeout=3600))
print("pp121", d["timings"]["prompt_per_second"], round(time.time()-t0,1))
PY
SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
wait
nsys export -t sqlite -f true -o $N/$PNAME.sqlite $N/$PNAME.nsys-rep > /dev/null 2>&1
rm -rf $TMPDIR; echo "[$(date +%T)] NSYS PP121 DONE" >> $L
