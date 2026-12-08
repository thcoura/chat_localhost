#!/usr/bin/env bash
# change 2 A/B: t45_ur with LLAMA_MTP_MERGE_MAX_SEQS=1 (change 1), without and with LLAMA_RBUDGET_CANDIDATES=1.
# Fresh server each, same sequence: ms_bench chat with reasoning budget 28672 (solos, N=1, N=4), then budget_func.py
# (budget 300 with the forced message), then SIGINT.
M=$MODELS_DIR/qwen4/opt/multislot; D=$MODELS_DIR/qwen4/results/multislot; B=$MODELS_DIR/qwen4/bin_wip_t46_ur
export BENCH_ARGS="--endpoint chat --budget 28672 --n 1,4 --npredict 2000 --save-text"
for v in check; do
  X=""; X="LLAMA_RBUDGET_CANDIDATES=1 LLAMA_RBUDGET_CANDIDATES_CHECK=1"
  KEEP=1 $M/ms_run.sh c2_$v BIN=$B LLAMA_MTP_MERGE_MAX_SEQS=1 $X -- || { echo "ms_run c2_$v failed"; }
  SP=$(pgrep -x llama-server)
  if [ -n "$SP" ]; then
    taskset -c 16-31 python3 -u $M/budget_func.py $D/budget_func_c2_$v.jsonl --port 8081
    echo "launches in server log: $(grep -c launch_slot_ $D/server_c2_$v.log)"
    kill -INT $SP
    for i in $(seq 1 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done
    kill -0 $SP 2>/dev/null && echo "WARNING: server $SP alive 60 s after SIGINT" || echo "server stopped"
  fi
  sleep 5
done
echo "C2 CHECK DONE $(date +%T)"
