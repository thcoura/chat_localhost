#!/usr/bin/env bash
# waits for the matrix (PID $1), then power bench, then incremental bench with the new cfgs
while kill -0 $1 2>/dev/null; do sleep 10; done
sleep 5
cd $MODELS_DIR/p2p_dual_rtx5080/decode_longctx
bash power/power_bench.sh > power/power_bench.out 2>&1
echo "[$(date '+%F %T')] === INCR v7: layer / layer_pm / tensor_pm_so / tensor_mtp3_pm_so ===" >> results/incr_ab.txt
CFGS="layer layer_pm tensor_pm_so tensor_mtp3_pm_so" bash incr_ab.sh
echo QUEUE DONE
