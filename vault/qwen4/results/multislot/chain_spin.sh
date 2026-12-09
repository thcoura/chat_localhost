#!/usr/bin/env bash
# Intermittent slow mode of the server main thread: 8 short runs on the production script copy, alternating the
# production binary (A) and the test binary with GGML_CUDA_SCHEDULE_SPIN=1 (S). Short context, long generation round.
Q=$MODELS_DIR/qwen4; cd $Q/results/multislot
FA="--round2 --total 60000 --npredict 64 --npredict2 3000 --progress --stagger1 0.5 --stagger2 0.02 --ids2"
run() { # label env...
  local L=$1; shift
  (taskset -c 20-31 nohup python3 cpu14_mon.py cpu14_$L.txt > cpu14_$L.err 2>&1 &)
  SERVE=$Q/results/multislot/serve_prod_bin.sh FULL_ARGS="$FA" bash $Q/opt/multislot/ms_full_run.sh $L 4 "$@" > full_${L}_n4.out 2>&1
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 2; done; sleep 3
}
for k in 1 2 3 4; do
  run spA$k BIN=$Q/bin_q4_m88
  run spS$k BIN=$Q/bin_wip_t93_ur GGML_CUDA_SCHEDULE_SPIN=1
done
echo "CHAIN DONE $(date +%T)" > chain_spin.done
