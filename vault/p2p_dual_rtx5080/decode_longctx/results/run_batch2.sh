#!/usr/bin/env bash
# clean repeat of the -b sweep (no concurrent build), bin_v10, same session (2026-12-04)
cd $MODELS_DIR/p2p_dual_rtx5080/decode_longctx
export LD_LIBRARY_PATH=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v10 BIN=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v10
echo "=== batch sweep 2 clean (bin_v10)" >> results/decode_ab2.txt
B=tensor_fa_mtp3_pm_so_g2_ev_dw_gr
CFGS="${B}_b8192 ${B}_b16384 ${B} ${B}_b8192" PROMPTS="p128k p300k" ./decode_ab5.sh
