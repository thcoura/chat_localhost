#!/usr/bin/env bash
# Two regimes of the goal repeated on the production script as it is (m88): 4 agents arriving together with the
# question check, then 3 agents generating while a 4th arrives. One run each, fresh server each.
Q=$MODELS_DIR/qwen4; cd $Q/results/multislot
export SERVE=$MODELS_DIR/serve_qwen4_exp.sh
CLIENT=$Q/opt/multislot/ms_qa.py FULL_ARGS="--round2 --save-text --progress --stagger1 2 --stagger2 0.02 --ids2 --npredict2 400" bash $Q/opt/multislot/ms_full_run.sh p88qa 4 > full_p88qa_n4.out 2>&1
for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 2; done
CLIENT=$Q/opt/multislot/ms_arrive.py FULL_ARGS="--save-text" bash $Q/opt/multislot/ms_full_run.sh p88arr 4 > full_p88arr_n4.out 2>&1
echo "CHAIN DONE $(date +%T)" > chain_p88.done
