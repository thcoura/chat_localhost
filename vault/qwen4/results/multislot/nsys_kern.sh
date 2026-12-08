#!/usr/bin/env bash
# item 3: SHORT node-level nsys trace (--cuda-graph-trace=node) of the test server on 8081, one 0.6 s window at N=1
# and one at N=4 (2000-token generations, window 5 s after release), only to rank kernels by time per step.
# Node tracing distorts launch cost and gaps: use the result only for kernel time shares.
# env: BIN (binaries), XENV (extra environment for the server)
D=$MODELS_DIR/qwen4/results/multislot; export TMPDIR=$D/.nsys_tmp; mkdir -p $TMPDIR
SL=$D/server_nsys_kern.log; say() { echo "[$(date +%T)] $*"; }
pgrep -x llama-server > /dev/null && { say "REFUSED: llama-server exists"; exit 1; }
nohup nsys launch --session-new=mslk --trace=cuda --cuda-graph-trace=node \
  env PORT=8081 UB=512 LANES=4 BIN=${BIN:?} $XENV $MODELS_DIR/serve_qwen4_tensor.sh > $SL 2>&1 &
t0=$(date +%s); up=0
while [ $(( $(date +%s) - t0 )) -lt 150 ]; do
  [ "$(curl -s -o /dev/null -m 3 -w '%{http_code}' http://127.0.0.1:8081/health)" = 200 ] && { up=1; break; }
  sleep 2
done
SP=$(pgrep -x llama-server); say "server pid ${SP:-none} up=$up"
[ $up = 1 ] || { say "FAILED to start"; tail -5 $SL; [ -n "$SP" ] && kill -INT $SP; exit 1; }
ndec() { curl -s -m 3 http://127.0.0.1:8081/slots | python3 -c "import json,sys; print(sum(s['next_token'][0]['n_decoded'] for s in json.load(sys.stdin) if s.get('is_processing')))"; }
for n in 1 4; do
  MK=$D/nsys_kern_n$n.marker; rm -f $MK
  taskset -c 16-31 python3 -u $MODELS_DIR/qwen4/opt/multislot/ms_bench.py $D/nsys_kern_bench_n$n.jsonl --port 8081 \
    --server-pid $SP --label nsys_kern_n$n --n $n --npredict 2000 --no-solo --marker $MK > $D/nsys_kern_bench_n$n.out 2>&1 &
  BP=$!
  t1=$(date +%s); until [ -f $MK ]; do kill -0 $BP 2>/dev/null || break; [ $(( $(date +%s) - t1 )) -gt 60 ] && break; sleep 0.5; done
  [ -f $MK ] || { say "FAILED: no marker for N=$n"; break; }
  sleep 5
  d0=$(ndec); w0=$(date +%s.%N)
  nsys start --session=mslk -f true -o $D/nsys_kern_n$n --sample=none --cpuctxsw=none
  sleep 0.6
  nsys stop --session=mslk
  w1=$(date +%s.%N); d1=$(ndec)
  say "window N=$n collected; tokens decoded during start..stop: $d0 -> $d1 in $(echo "$w1 - $w0" | bc) s; GPU: $(nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader | tr '\n' ' ')"
  t1=$(date +%s); while kill -0 $BP 2>/dev/null; do [ $(( $(date +%s) - t1 )) -gt 120 ] && { say "bench N=$n still running after 120 s"; break; }; sleep 1; done
  tail -2 $D/nsys_kern_bench_n$n.out
done
kill -INT $SP
for i in $(seq 1 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done
kill -0 $SP 2>/dev/null && say "WARNING: server $SP alive 60 s after SIGINT (no SIGKILL)" || say "server stopped"
nsys shutdown --session=mslk 2>/dev/null
for n in 1 4; do
  [ -f $D/nsys_kern_n$n.nsys-rep ] && nsys export -t sqlite -f true -o $D/nsys_kern_n$n.sqlite $D/nsys_kern_n$n.nsys-rep > /dev/null 2>&1
done
rmdir $TMPDIR 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
say "NSYS_KERN_END"
