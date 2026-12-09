#!/usr/bin/env bash
# Is the slow mode the server main thread faulting model pages back from disk? Short context, production binary.
# e1: model files dropped from the page cache before the server starts. e2: the same, server with --no-mmap.
Q=$MODELS_DIR/qwen4; cd $Q/results/multislot
FA="--round2 --total 60000 --npredict 64 --npredict2 3000 --progress --stagger1 0.5 --stagger2 0.02 --ids2"
run() { local L=$1; shift
  echo "$L cache before: $(python3 evict.py)" >> chain_ev.log
  (taskset -c 20-31 nohup python3 cpu14_mon.py cpu14_$L.txt > cpu14_$L.err 2>&1 &)
  SERVE=$Q/results/multislot/serve_prod_bin.sh FULL_ARGS="$FA" bash $Q/opt/multislot/ms_full_run.sh $L 4 BIN=$Q/bin_q4_m88 "$@" > full_${L}_n4.out 2>&1
  echo "$L cache after: $(fincore $MODELS_DIR/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/*.gguf | awk '{print $1}' | tail -2 | tr '\n' ' ')" >> chain_ev.log
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 2; done; sleep 3; }
run e1
run e2 -- --no-mmap
echo "CHAIN DONE $(date +%T)" > chain_ev.done
