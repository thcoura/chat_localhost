#!/usr/bin/env bash
# AIME queue on the running server: 1 Hz per-GPU sampler, evaluation, counterfactual continuations, summary,
# then the test server is stopped (SIGINT). usage: queue.sh RUN_ID SERVER_PID
set -u
cd $MODELS_DIR/qwen4
ID=$1; SPID=$2; R=results/reason_eval
echo "[$(date +%T)] QUEUE START id=$ID pid=$$ server=$SPID"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,power.draw,memory.used --format=csv,noheader,nounits -l 1 >> $R/gpu_$ID.csv 2>&1 &
GPID=$!; echo $GPID > $R/$ID.gpulog.pid
taskset -c 16-31 python3 -u opt/reason_eval/run_eval.py $R/aime_$ID.jsonl ${EVAL_ARGS:-} >> $R/eval_$ID.log 2>&1
echo "[$(date +%T)] eval exit=$?"
if [ -f opt/reason_eval/cf.py ]; then
  taskset -c 16-31 python3 -u opt/reason_eval/cf.py $R/aime_$ID.jsonl $R/cf_$ID.jsonl >> $R/cf_$ID.log 2>&1
  echo "[$(date +%T)] continuation exit=$?"
fi
kill $GPID 2>/dev/null
if [ -f opt/reason_eval/analyze.py ]; then
  python3 opt/reason_eval/analyze.py $ID > $R/summary_$ID.txt 2>&1
  echo "[$(date +%T)] analyze exit=$?"
fi
kill -INT $SPID 2>/dev/null
for i in $(seq 1 60); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
kill -0 $SPID 2>/dev/null && echo "[$(date +%T)] WARNING server $SPID still alive after SIGINT" || echo "[$(date +%T)] server stopped"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,gpu_recovery_action --format=csv,noheader | tr '\n' ' '; echo
echo "[$(date +%T)] QUEUE DONE id=$ID" | tee $R/$ID.done
