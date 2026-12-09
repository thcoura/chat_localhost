#!/usr/bin/env bash
# Sensitivity of the generation step to a small periodic task on the main thread's CPU, with and without the spin
# switch. Disturbance: a process pinned to CPU 14 that burns ~3 ms every 100 ms (about 3 % of the CPU).
Q=$MODELS_DIR/qwen4; cd $Q/results/multislot
FA="--round2 --total 60000 --npredict 64 --npredict2 3000 --progress --stagger1 0.5 --stagger2 0.02 --ids2"
run() { # label env...
  local L=$1; shift
  (taskset -c 20-31 nohup python3 cpu14_mon.py cpu14_$L.txt > cpu14_$L.err 2>&1 &)
  SERVE=$Q/results/multislot/serve_prod_bin.sh FULL_ARGS="$FA" bash $Q/opt/multislot/ms_full_run.sh $L 4 "$@" > full_${L}_n4.out 2>&1
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 2; done; sleep 3
}
taskset -c 14 python3 -c "
import time
while True:
    t=time.perf_counter()
    while time.perf_counter()-t<0.003: pass
    time.sleep(0.097)
" & DP=$!
echo "disturbance pid $DP" > chain_dist.pid
run dA1 BIN=$Q/bin_q4_m88
run dS1 BIN=$Q/bin_wip_t93_ur GGML_CUDA_SCHEDULE_SPIN=1
run dA2 BIN=$Q/bin_q4_m88
run dS2 BIN=$Q/bin_wip_t93_ur GGML_CUDA_SCHEDULE_SPIN=1
kill $DP; sleep 1
echo "CHAIN DONE $(date +%T) disturbance alive: $(kill -0 $DP 2>/dev/null && echo yes || echo no)" > chain_dist.done
