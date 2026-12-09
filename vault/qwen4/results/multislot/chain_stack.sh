#!/usr/bin/env bash
# One provoked short run (CPUs 16-31 saturated) on the production binary, with the kernel stacks of the server main
# thread sampled while it sleeps.
Q=$MODELS_DIR/qwen4; cd $Q/results/multislot
FA="--round2 --total 60000 --npredict 64 --npredict2 3000 --progress --stagger1 0.5 --stagger2 0.02 --ids2"
(sudo -n taskset -c 2-5 python3 $Q/results/multislot/stack_mon.py $Q/results/multislot/stack_ps.txt > stack_ps.err 2>&1 &)
(taskset -c 2-5 nohup python3 cpu14_mon.py cpu14_ps.txt > cpu14_ps.err 2>&1 &)
P=""; for k in $(seq 1 16); do taskset -c 16-31 python3 -c "
import time
while True: pass  # hog
" & P="$P $!"; done
SERVE=$Q/results/multislot/serve_prod_bin.sh FULL_ARGS="$FA" bash $Q/opt/multislot/ms_full_run.sh ps 4 BIN=$Q/bin_q4_m88 > full_ps_n4.out 2>&1
kill $P 2>/dev/null; sleep 2
echo "CHAIN DONE $(date +%T) hogs left: $(for x in $P; do kill -0 $x 2>/dev/null && echo $x; done | wc -l)" > chain_stack.done
