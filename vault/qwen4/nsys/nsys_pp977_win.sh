#!/usr/bin/env bash
# nsys_pp977_win.sh (2026-12-05): one cold ~977K prompt (ctx1m/context.txt, n_predict 1) on the tensor config, with
# two nsys collection windows (WIN1/WIN2 tokens of progress, WSEC seconds each) and 1 Hz per-GPU utilization/power.
# Usage: PBIN=<bin dir> PNAME=<name> [PARGS=...] <tensor env> nsys_pp977_win.sh
# GTRACE=graph: one record per CUDA graph launch instead of per node (far less overhead on the launches).
# NPRED: tokens to generate (default 1). A window in the generation: WIN1 near the prompt size, WDELAY seconds later.
N=$MODELS_DIR/qwen4/nsys; Q=$MODELS_DIR/qwen4; export TMPDIR=$N/.tmp; mkdir -p $TMPDIR; L=$N/prod_gen.txt
WIN1=${WIN1:-150000}; WIN2=${WIN2:-900000}; WSEC=${WSEC:-3}; SL=$N/server_pp977.log; G=$Q/results/gpu_mon_$PNAME.log
env LLAMA_KPOOL_RESERVE_SEQS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512 \
  BIN=$PBIN NMAX=1 CTX=1048576 \
  nsys launch --session-new=pp977 --trace=cuda --cuda-graph-trace=${GTRACE:-node} \
  $MODELS_DIR/qwen4/serve_qwen4.sh ${PARGS} > $SL 2>&1 &
for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && break; sleep 1; done
echo "[$(date +%T)] pp977 up load=$(cut -d' ' -f1 /proc/loadavg)" >> $L
( : > $G; while pgrep -x llama-server >/dev/null; do
    echo "$(date +%T) $(grep -E 'progress =' $SL | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/') $(nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits | tr -d ' ' | tr '\n' ' ')" >> $G; sleep 1; done ) &
python3 - <<'PY' >> $L 2>&1 &
import json, urllib.request, time, os
U="http://127.0.0.1:8081/completion"
t=open("$MODELS_DIR/qwen4/ctx1m/context.txt", encoding="utf-8").read(); t0=time.time()
d=json.load(urllib.request.urlopen(urllib.request.Request(U, data=json.dumps({"prompt":t,"n_predict":int(os.environ.get("NPRED","1")),"temperature":0,"id_slot":0,"cache_prompt":False}).encode(), headers={"content-type":"application/json"}), timeout=3600))
print("pp977", d["timings"]["prompt_n"], d["timings"]["prompt_per_second"], round(time.time()-t0,1))
PY
PY_PID=$!
for W in $WIN1 $WIN2; do
  while kill -0 $PY_PID 2>/dev/null; do
    n=$(grep -E 'progress =' $SL | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/'); [ -n "$n" ] && [ "$n" -ge "$W" ] && break; sleep 0.5; done
  kill -0 $PY_PID 2>/dev/null || break
  sleep ${WDELAY:-0}   # WDELAY: seconds between reaching the window's token count and the collection (generation windows)
  nsys start --session=pp977 -f true -o $N/${PNAME}_w$W --sample=none --cpuctxsw=none >> $L 2>&1
  sleep $WSEC
  nsys stop --session=pp977 >> $L 2>&1
  echo "[$(date +%T)] window $W collected (n_tokens at start $n)" >> $L
done
wait $PY_PID
SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
nsys shutdown --session=pp977 >> $L 2>&1
wait
for W in $WIN1 $WIN2; do [ -f $N/${PNAME}_w$W.nsys-rep ] && nsys export -t sqlite -f true -o $N/${PNAME}_w$W.sqlite $N/${PNAME}_w$W.nsys-rep > /dev/null 2>&1; done
rmdir $TMPDIR 2>/dev/null; echo "[$(date +%T)] NSYS PP977 DONE" >> $L
