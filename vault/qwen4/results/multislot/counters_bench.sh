#!/usr/bin/env bash
# counters run (debug switches on the server, speed numbers NOT valid): N=1 then N=4, 600 tokens, completion endpoint.
# The server log windows are delimited by the MARK lines written here (wall clock) and by the slot launch/release lines.
# usage: counters_bench.sh LABEL SERVER_PID
D=$MODELS_DIR/qwen4/results/multislot; L=$1; P=$2
B="taskset -c 16-31 python3 -u $MODELS_DIR/qwen4/opt/multislot/ms_bench.py"
for n in 1 4; do
  echo "MARK start N=$n $(date +%s.%N)"
  $B $D/cnt_${L}_n$n.jsonl --port 8081 --server-pid $P --label cnt_${L}_n$n --n $n --npredict 600 --no-solo > $D/cnt_${L}_n$n.out 2>&1
  echo "MARK end N=$n $(date +%s.%N) exit=$?"
  sleep 3
done
echo COUNTERS_END
