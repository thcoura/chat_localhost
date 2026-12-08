#!/usr/bin/env bash
# run_chain.sh: B2 under the STOCK driver, then B3 under the P2P driver again (reproducibility of B1).
# Stops at the first failed driver switch, so no block runs in an unknown driver state.
set -u
D=$MODELS_DIR/p2p_dual_rtx5080/llama_ab
A=$MODELS_DIR/p2p_dual_rtx5080/cuda_tests/arbench
log=$D/chain.log
echo "[$(date +%T)] switch -> stock" >> $log
$MODELS_DIR/p2p_dual_rtx5080/config/switch_driver.sh stock >> $log 2>&1
grep -q 'RegistryDwords: ""' /proc/driver/nvidia/params || { echo "ABORT: driver not stock" >> $log; exit 1; }
$D/run_block_v2.sh B2_stock
$D/run_ppl.sh B2_stock
timeout -s TERM 300 $A 0 > $D/B2_stock/arbench_host_only.txt 2>&1
echo "[$(date +%T)] switch -> p2p" >> $log
$MODELS_DIR/p2p_dual_rtx5080/config/switch_driver.sh p2p >> $log 2>&1
grep -q 'ForceP2P=0x11' /proc/driver/nvidia/params || { echo "ABORT: driver not p2p" >> $log; exit 1; }
[ "$(cat /sys/module/nvidia_uvm/parameters/uvm_perf_thrashing_enable)" = 0 ] || { echo "ABORT: uvm thrashing not 0" >> $log; exit 1; }
$D/run_block_v2.sh B3_p2p
$D/run_ppl.sh B3_p2p
timeout -s TERM 500 $A > $D/B3_p2p/arbench.txt 2>&1
echo "[$(date +%T)] CHAIN DONE" >> $log
