#!/usr/bin/env bash
# leak_full_run.sh B... : implementation15 copy (LARGS = extra server args) of the implementation12 copy of leak_full_run7.sh (LBIN, LEXTRA), outputs leakfull15_*. One fresh test server per B variant (1, 2), base binary t64_ur
# with the recommended multi-agent set, the same request sequence (leak_full.py) in each server.
set -u
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot; BIN=${LBIN:?}
say() { echo "[$(date +%T)] $*"; }
for B in "$@"; do
  if pgrep -x llama-server > /dev/null; then say "REFUSED: a llama-server exists"; exit 1; fi
  SLOG=$D/leakfull15_server_b$B.log; OUT=$D/leakfull15_b$B.json; GPU=$D/leakfull15_b$B.gpu.csv
  [ -e $OUT ] && { say "REFUSED: $OUT exists"; exit 1; }
  SINCE=$(date '+%Y-%m-%d %H:%M:%S')
  nohup env BIN=$BIN PORT=8081 UB=512 LANES=4 \
    LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1 LLAMA_LANE_MIXED=1 \
    LLAMA_MTP_PROMPT_TAIL_SEQ=1 LLAMA_MIXED_ASYNC=1 GGML_CUDA_AR_KERNEL_GPU_WAIT=1 LLAMA_SERVER_PROMPT_ORDER=1 \
    LLAMA_SERVER_CTX_GUARD=1 LLAMA_SERVER_GEN_PROMPT_UB=1 ${LEXTRA:-} \
    $MODELS_DIR/serve_qwen4_tensor.sh ${LARGS:-} > $SLOG 2>&1 &
  SPID=$!
  say "b$B: server pid $SPID"
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,power.draw,memory.used --format=csv,noheader -l 1 > $GPU 2>&1 &
  GPID=$!
  up=0; t0=$(date +%s)
  while [ $(( $(date +%s) - t0 )) -lt 180 ]; do
    kill -0 $SPID 2>/dev/null || { say "FAILED: server died at start"; tail -5 $SLOG; kill $GPID; exit 1; }
    [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:8081/health)" = 200 ] && { up=1; break; }
    sleep 1
  done
  [ $up = 1 ] || { say "FAILED: no health in 180 s"; kill -INT $SPID; kill $GPID; exit 1; }
  say "b$B: health ok after $(( $(date +%s) - t0 )) s, comm $(cat /proc/$SPID/comm)"
  python3 -u $D/leak_full.py $OUT --b $B
  rc=$?
  say "b$B: client exit $rc"
  grep -E "print_timing.*(prompt eval|eval time|draft acc)" $SLOG | cut -c1-200 | tail -12
  kill -INT $SPID
  for i in $(seq 1 120); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
  kill $GPID 2>/dev/null
  kill -0 $SPID 2>/dev/null && { say "WARNING: server $SPID alive 120 s after SIGINT"; exit 1; }
  say "b$B: server stopped"
  x=$(journalctl -k --since "$SINCE" --no-pager 2>/dev/null | grep -c "NVRM: Xid")
  [ "${x:-0}" -gt 0 ] && { say "ANOMALY: Xid lines: $x"; exit 1; }
  [ $rc = 0 ] || exit 1
  sleep 3
done
say "LEAK FULL RUN DONE"
