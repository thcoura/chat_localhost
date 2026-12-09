#!/usr/bin/env bash
# The per-layer embedding tensor is read from the mapped file on demand by default (--lazy-mode auto). Test
# --lazy-mode off (kept resident): l1 with the model files dropped from the page cache first, l2 right after it (warm).
Q=$MODELS_DIR/qwen4; cd $Q/results/multislot
FA="--round2 --total 60000 --npredict 64 --npredict2 3000 --progress --stagger1 0.5 --stagger2 0.02 --ids2"
run() { local L=$1 EV=$2; shift 2
  [ "$EV" = 1 ] && echo "$L cache before: $(python3 evict.py)" >> chain_lz.log
  (taskset -c 20-31 nohup python3 cpu14_mon.py cpu14_$L.txt > cpu14_$L.err 2>&1 &)
  SERVE=$Q/results/multislot/serve_prod_bin.sh FULL_ARGS="$FA" bash $Q/opt/multislot/ms_full_run.sh $L 4 BIN=$Q/bin_q4_m88 "$@" > full_${L}_n4.out 2>&1
  echo "$L cache after: $(fincore $MODELS_DIR/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/*.gguf | awk '{print $1}' | tail -2 | tr '\n' ' ')" >> chain_lz.log
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 2; done; sleep 3; }
run l1 1 -- --lazy-mode off
run l2 0 -- --lazy-mode off
echo "CHAIN DONE $(date +%T)" > chain_lz.done
