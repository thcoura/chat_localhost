#!/usr/bin/env bash
# Try to provoke the slow mode of the server main thread with the production binary, short context:
# q: quiet; f: a storm of short-lived processes on CPUs 16-31 (what an active agent tool loop does);
# c: CPUs 16-31 saturated (the benchmark client lives there).
Q=$MODELS_DIR/qwen4; cd $Q/results/multislot
FA="--round2 --total 60000 --npredict 64 --npredict2 3000 --progress --stagger1 0.5 --stagger2 0.02 --ids2"
run() { local L=$1; shift
  (taskset -c 20-31 nohup python3 cpu14_mon.py cpu14_$L.txt > cpu14_$L.err 2>&1 &)
  SERVE=$Q/results/multislot/serve_prod_bin.sh FULL_ARGS="$FA" bash $Q/opt/multislot/ms_full_run.sh $L 4 BIN=$Q/bin_q4_m88 > full_${L}_n4.out 2>&1
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 2; done; sleep 3; }
run pq
P=""; for k in 1 2 3 4; do taskset -c 16-31 bash -c 'while true; do /bin/true; /usr/bin/env true; done' & P="$P $!"; done
run pf; kill $P 2>/dev/null; sleep 1
P=""; for k in $(seq 1 16); do taskset -c 16-31 python3 -c "while True: pass" & P="$P $!"; done
run pc; kill $P 2>/dev/null; sleep 1
echo "CHAIN DONE $(date +%T) left: $(for x in $P; do kill -0 $x 2>/dev/null && echo $x; done | wc -l)" > chain_prov.done
