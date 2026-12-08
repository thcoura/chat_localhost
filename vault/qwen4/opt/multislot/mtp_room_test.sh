#!/usr/bin/env bash
# MTP draft room and draft-state restore test (mtp_room_test.py) on the candidate launch line (serve_qwen4_multi.sh)
# with another binary. The candidate script is not changed: a copy with BIN replaced (and XSED applied) goes to the
# results directory. One fresh server, ~1.5 min. Usage:
#   TBIN=$MODELS_DIR/qwen4/bin_wip_t71_ur TAG=t71 [XSED='s/LLAMA_MTP_MERGE_MAX_SEQS=1/LLAMA_MTP_MERGE_MAX_SEQS=0/'] \
#   [GENPROMPTUB=0] bash opt/multislot/mtp_room_test.sh
# Output: results/multislot/impl10/room_<TAG>.{out,jsonl,server.log,gpu.csv}, last line of .out = RESULT ... ; also
# appended to results/state_func.txt.
Q=$MODELS_DIR/qwen4; D=$Q/results/multislot/impl10; mkdir -p $D
TAG=${TAG:?}; TBIN=${TBIN:?}; PORT=8081
OUT=$D/room_$TAG.out; SL=$D/room_$TAG.server.log; L=$D/serve_room_$TAG.sh
pgrep -x llama-server >/dev/null && { echo "a server is already running, not started" >> $OUT; exit 1; }
sed -e "s#^BIN=.*#BIN=$TBIN#" ${XSED:+-e "$XSED"} $MODELS_DIR/serve_qwen4_multi.sh > $L
echo "[$(date +%T)] room test $TAG bin=$TBIN xsed=[${XSED:-}] genpromptub=${GENPROMPTUB:-1}" >> $OUT
diff $MODELS_DIR/serve_qwen4_multi.sh $L >> $OUT
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,power.draw,memory.used --format=csv,noheader -l 1 > $D/room_$TAG.gpu.csv 2>&1 &
GP=$!
PORT=$PORT bash $L > $SL 2>&1 &
SP=$!
ok=0; for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:$PORT/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
if [ $ok = 1 ]; then
  timeout 900 python3 $Q/opt/multislot/mtp_room_test.py $PORT $D/room_$TAG.jsonl >> $OUT 2>&1
else
  echo "RESULT FAIL server did not load" >> $OUT
fi
SPID=$(pgrep -x llama-server | head -1)
[ -n "$SPID" ] && kill -INT $SPID
for i in $(seq 1 90); do pgrep -x llama-server >/dev/null || break; sleep 1; done
kill $GP 2>/dev/null
{
  echo "server log counts:"
  for p in "failed to process speculative batch" "spec +process: llama_process" "spec +draft: llama_process" "failed to find a memory slot" \
           "state_read_meta: failed to find" "failed to load prompt from cache" "purging slot" "draft context full" "draft state" "GGML_ASSERT"; do
    printf "  %-40s %s\n" "$p" "$(grep -cE "$p" $SL)"
  done
  echo "  Xid since start: $(journalctl -k --since "-20 min" --no-pager 2>/dev/null | grep -c 'NVRM: Xid')"
  echo "  server still running after SIGINT: $(pgrep -x llama-server | wc -l)"
} >> $OUT
{ echo "--- mtp_room_test $TAG $(date '+%F %T') $(basename $TBIN) xsed=[${XSED:-}]"; grep RESULT $OUT | tail -1; } >> $Q/results/state_func.txt
echo "ROOM TEST DONE $TAG $(date +%T)" >> $OUT
