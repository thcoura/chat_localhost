#!/usr/bin/env bash
# Same GPU state for both runs (GPU0 after the reset of 18:28: factory clocks, 360 W limit). Production script as is,
# then the same script with the all-reduce GPU wait off. Stops the chain if the first run does not end cleanly.
Q=$MODELS_DIR/qwen4; cd $Q/results/multislot
FA="--round2 --save-text --progress --stagger1 2 --stagger2 0.02 --ids2"
SERVE=$Q/results/multislot/serve_prod_var.sh FULL_ARGS="$FA" bash $Q/opt/multislot/ms_full_run.sh y1prod 4 > full_y1prod_n4.out 2>&1
grep -q "done marker: OK" full_y1prod_n4.out || { echo "CHAIN STOPPED after y1prod $(date +%T)" > chain_y.done; exit 1; }
for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 2; done
SERVE=$Q/results/multislot/serve_prod_var.sh FULL_ARGS="$FA" bash $Q/opt/multislot/ms_full_run.sh y2nowait 4 ARGPUWAIT=0 > full_y2nowait_n4.out 2>&1
echo "CHAIN DONE $(date +%T)" > chain_y.done
