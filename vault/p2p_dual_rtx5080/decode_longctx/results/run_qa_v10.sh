#!/usr/bin/env bash
# QA v10 queue (2026-12-04): incremental 121K/307K/637K (layer_pm base, tensor_mtp3_pm_so base, v10), then 637K stress QA
cd $MODELS_DIR/p2p_dual_rtx5080/decode_longctx
echo "[$(date '+%F %T')] === QA v10 incr (bin_v10) pl=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader | tr '\n' ' ')" >> results/incr_ab.txt
LD_LIBRARY_PATH=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v10 BIN=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v10 \
  CFGS="layer_pm tensor_mtp3_pm_so tensor_mtp3_v10" ./incr_ab.sh
$MODELS_DIR/p2p_dual_rtx5080/longctx/stress/run_stress_v10.sh
