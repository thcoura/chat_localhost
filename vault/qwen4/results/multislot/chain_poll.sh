#!/usr/bin/env bash
# Does GPU status polling by other processes stall the server main thread? Short context, long generation round,
# production script. Run a: quiet. Run b: three fast pollers (100 ms) pinned away from the server's CPUs.
Q=$MODELS_DIR/qwen4; cd $Q/results/multislot
FA="--round2 --total 60000 --npredict 64 --npredict2 3000 --progress --stagger1 0.5 --stagger2 0.02 --ids2"
run() { # label
  (taskset -c 20-31 nohup python3 cpu14_mon.py cpu14_$1.txt > cpu14_$1.err 2>&1 &)
  SERVE=$MODELS_DIR/serve_qwen4_exp.sh FULL_ARGS="$FA" bash $Q/opt/multislot/ms_full_run.sh $1 4 > full_$1_n4.out 2>&1
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 2; done; sleep 3
}
run pollA
PIDS=""
for k in 1 2 3; do taskset -c 20-31 nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,power.draw,utilization.gpu,temperature.gpu --format=csv,noheader -lms 100 > /dev/null 2>&1 & PIDS="$PIDS $!"; done
echo "pollers:$PIDS" > chain_poll.pollers
run pollB
kill $PIDS 2>/dev/null; sleep 1
echo "CHAIN DONE $(date +%T) pollers left: $(for p in $PIDS; do kill -0 $p 2>/dev/null && echo $p; done | wc -l)" > chain_poll.done
