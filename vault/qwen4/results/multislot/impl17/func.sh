#!/usr/bin/env bash
# short functional check: test server on 8081 (UB=512 LANES=4, small context), one temp-0 request (md5) and 4
# concurrent requests, then SIGINT. usage: func.sh LABEL [ENV=VALUE ...]
set -u
D=$MODELS_DIR/qwen4/results/multislot/impl17; LABEL=$1; shift
SLOG=$D/func_$LABEL.server.log; OUT=$D/func_$LABEL.out; DONE=$D/func_$LABEL.done
for f in $SLOG $OUT $DONE; do [ -e $f ] && { echo "REFUSED: $f exists"; exit 1; }; done
pgrep -x llama-server >/dev/null && { echo "REFUSED: llama-server running" > $DONE; exit 1; }
say() { echo "[$(date +%T)] $*" >> $OUT; }
STATUS=FAILED; trap 'echo "$STATUS $(date +%T)" > $DONE' EXIT
nohup env BIN=$MODELS_DIR/qwen4/bin_wip_t88_ur PORT=8081 UB=512 LANES=4 CTX=65536 \
  LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1 LLAMA_KPOOL_SLOT_DIAG=1 LLAMA_DECODE_PREP=1 \
  LLAMA_KPOOL_DEVTAB_BATCH=1 GGML_SCHED_INPUT_PACK=1 GGML_BACKEND_SYNC_SKIP_IDLE=1 LLAMA_PLE_PREFETCH_SKIP_SMALL=16 \
  LLAMA_HOST_READ_EVENT_SMALL_UBATCH=16 "$@" $MODELS_DIR/serve_qwen4_tensor.sh > $SLOG 2>&1 &
SPID=$!; say "server pid $SPID env: $*"
up=0; t0=$(date +%s)
while [ $(( $(date +%s) - t0 )) -lt 180 ]; do
  kill -0 $SPID 2>/dev/null || { say "server died"; break; }
  [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:8081/health)" = 200 ] && { up=1; break; }
  sleep 2
done
stop() { kill -INT $SPID 2>/dev/null; for i in $(seq 1 120); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
  kill -0 $SPID 2>/dev/null && say "WARNING server alive 120 s after SIGINT" || say "server stopped"; }
[ $up = 1 ] || { say "not healthy"; stop; exit 1; }
say "healthy after $(( $(date +%s) - t0 )) s"
P='Write a detailed technical explanation of how a hash table with open addressing works, including insertion, lookup, deletion with tombstones, load factor and resizing. Use numbered sections.'
req() { curl -s -m 120 http://127.0.0.1:8081/completion -H 'Content-Type: application/json' \
  -d "{\"prompt\": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$P $1"), \"n_predict\": 256, \"temperature\": 0, \"cache_prompt\": false}"; }
r=$(req ""); echo "$r" | python3 -c 'import json,sys,hashlib; d=json.load(sys.stdin); t=d["content"]; print("single md5", hashlib.md5(t.encode()).hexdigest()[:8], "n", d["timings"]["predicted_n"], "tps %.1f" % d["timings"]["predicted_per_second"])' >> $OUT 2>&1
CP=""; for k in 1 2 3 4; do req "(variant $k)" > $D/func_$LABEL.c$k.json & CP="$CP $!"; done; wait $CP
for k in 1 2 3 4; do python3 -c 'import json,sys,hashlib; d=json.load(open(sys.argv[1])); t=d["content"]; print("concurrent", sys.argv[2], "md5", hashlib.md5(t.encode()).hexdigest()[:8], "n", d["timings"]["predicted_n"], "tps %.1f" % d["timings"]["predicted_per_second"])' $D/func_$LABEL.c$k.json $k >> $OUT 2>&1; done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader >> $OUT
stop
STATUS=OK
