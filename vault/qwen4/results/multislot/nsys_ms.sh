#!/usr/bin/env bash
# light nsys trace (cuda, --cuda-graph-trace=graph) of the baseline test server on 8081: one 2 s window at N=1 and
# one at N=4 (2000-token generations, window opens 4 s after the requests are released, i.e. after the prefill).
# The server is started under "nsys launch" (collection only inside the windows) and stopped with SIGINT.
D=$MODELS_DIR/qwen4/results/multislot; export TMPDIR=$D/.nsys_tmp; mkdir -p $TMPDIR
SL=$D/server_nsys.log; say() { echo "[$(date +%T)] $*"; }
pgrep -x llama-server > /dev/null && { say "REFUSED: llama-server exists"; exit 1; }
nohup nsys launch --session-new=msl --trace=cuda --cuda-graph-trace=graph \
  env PORT=8081 UB=512 LANES=4 $MODELS_DIR/serve_qwen4_tensor.sh > $SL 2>&1 &
t0=$(date +%s); up=0
while [ $(( $(date +%s) - t0 )) -lt 150 ]; do
  [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:8081/health)" = 200 ] && { up=1; break; }
  sleep 2
done
SP=$(pgrep -x llama-server); say "server pid ${SP:-none} up=$up"
[ $up = 1 ] || { say "FAILED to start"; tail -5 $SL; [ -n "$SP" ] && kill -INT $SP; exit 1; }
for n in 1 4; do
  MK=$D/nsys_n$n.marker; rm -f $MK
  taskset -c 16-31 python3 -u $MODELS_DIR/qwen4/opt/multislot/ms_bench.py $D/nsys_bench_n$n.jsonl --port 8081 \
    --server-pid $SP --label nsys_n$n --n $n --npredict 2000 --no-solo --marker $MK > $D/nsys_bench_n$n.out 2>&1 &
  BP=$!
  t1=$(date +%s); until [ -f $MK ]; do kill -0 $BP 2>/dev/null || break; [ $(( $(date +%s) - t1 )) -gt 60 ] && break; sleep 0.5; done
  [ -f $MK ] || { say "FAILED: no marker for N=$n"; break; }
  sleep 4
  nsys start --session=msl -f true -o $D/nsys_ms_n$n --sample=none --cpuctxsw=none
  sleep 2
  nsys stop --session=msl
  say "window N=$n collected; GPU: $(nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader | tr '\n' ' ')"
  t1=$(date +%s); while kill -0 $BP 2>/dev/null; do [ $(( $(date +%s) - t1 )) -gt 120 ] && { say "bench N=$n still running after 120 s"; break; }; sleep 1; done
  tail -3 $D/nsys_bench_n$n.out
done
kill -INT $SP
for i in $(seq 1 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done
kill -0 $SP 2>/dev/null && say "WARNING: server $SP alive 60 s after SIGINT (no SIGKILL)" || say "server stopped"
nsys shutdown --session=msl 2>/dev/null
for n in 1 4; do
  [ -f $D/nsys_ms_n$n.nsys-rep ] && nsys export -t sqlite -f true -o $D/nsys_ms_n$n.sqlite $D/nsys_ms_n$n.nsys-rep > /dev/null 2>&1
  [ -f $D/nsys_ms_n$n.sqlite ] && python3 $MODELS_DIR/qwen4/nsys/gen_cycle.py $D/nsys_ms_n$n.sqlite > $D/nsys_ms_n$n.txt 2>&1
done
rmdir $TMPDIR 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
say "NSYS_MS_END"
