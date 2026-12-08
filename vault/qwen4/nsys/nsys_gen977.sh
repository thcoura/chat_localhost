#!/usr/bin/env bash
# nsys_gen977.sh (2026-12-06): generation at full context under nsys. One cold ~977K prompt with NPRED generated
# tokens on the tensor config; one collection window of WSEC seconds, WAIT seconds after the prefill ends.
# Usage: PBIN=<bin dir> PNAME=<name> [PARGS=...] [XENV="A=1 B=2"] [NMAX=1] nsys/nsys_gen977.sh ; then nsys/lat_analyze.py
N=$MODELS_DIR/qwen4/nsys; Q=$MODELS_DIR/qwen4; export TMPDIR=$N/.tmp; mkdir -p $TMPDIR; L=$N/prod_gen.txt
WSEC=${WSEC:-2}; WAIT=${WAIT:-2}; NPRED=${NPRED:-1500}; SL=$N/server_gen977.log
T5=(LLAMA_KPOOL_NEW_CHUNK=4096 NOOT=1 SM=tensor LLAMA_MTP_N_CTX=65536 LLAMA_MTP_KV_WINDOW=16384 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=0 GGML_CUDA_AR_BF16_ASYNC=1 LLAMA_SPLIT_OVERLAP=1 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 LLAMA_KV_PAD_GEOM=16 LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1)
F=(LLAMA_KPOOL_RESERVE_SEQS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512)
pgrep -x llama-server >/dev/null && { echo "[$(date +%T)] gen977: a llama-server is already running" >> $L; exit 1; }
env "${F[@]}" "${T5[@]}" $XENV BIN=$PBIN NMAX=${NMAX:-1} CTX=1048576 \
  nsys launch --session-new=gen977 --trace=cuda --cuda-graph-trace=node \
  $Q/serve_qwen4.sh ${PARGS:--ub 512 --backend-sampling} > $SL 2>&1 &
for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && break; sleep 1; done
echo "[$(date +%T)] gen977 $PNAME up load=$(cut -d' ' -f1 /proc/loadavg)" >> $L
NPRED=$NPRED PNAME=$PNAME python3 - <<'PY' >> $L 2>&1 &
import json, urllib.request, time, os, hashlib
U="http://127.0.0.1:8081/completion"
t=open("$MODELS_DIR/qwen4/ctx1m/context.txt", encoding="utf-8").read()
d=json.load(urllib.request.urlopen(urllib.request.Request(U, data=json.dumps({"prompt":t,"n_predict":int(os.environ["NPRED"]),"temperature":0,"id_slot":0,"cache_prompt":False}).encode(), headers={"content-type":"application/json"}), timeout=3600))
tm=d["timings"]; print("gen977", os.environ["PNAME"], "prompt_n", tm["prompt_n"], "pp", round(tm["prompt_per_second"],1), "gen_n", tm["predicted_n"], "tg", round(tm["predicted_per_second"],1), "md5", hashlib.md5(d["content"].encode()).hexdigest()[:8])
PY
PY_PID=$!
while kill -0 $PY_PID 2>/dev/null; do n=$(grep -E 'progress =' $SL | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/'); [ -n "$n" ] && [ "$n" -ge 977000 ] && break; sleep 0.5; done
sleep $WAIT
if kill -0 $PY_PID 2>/dev/null; then
  nsys start --session=gen977 -f true -o $N/${PNAME}_gen --sample=none --cpuctxsw=none >> $L 2>&1
  ( for i in $(seq 1 $WSEC); do echo "[$(date +%T)] gen977 $PNAME window: $(nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits | tr -d ' ' | tr '\n' ' ')" >> $L; sleep 1; done ) &
  sleep $WSEC
  nsys stop --session=gen977 >> $L 2>&1
fi
wait $PY_PID
SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
nsys shutdown --session=gen977 >> $L 2>&1
wait
[ -f $N/${PNAME}_gen.nsys-rep ] && nsys export -t sqlite -f true -o $N/${PNAME}_gen.sqlite $N/${PNAME}_gen.nsys-rep > /dev/null 2>&1
rmdir $TMPDIR 2>/dev/null; echo "[$(date +%T)] NSYS GEN977 $PNAME DONE" >> $L
