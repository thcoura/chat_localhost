#!/usr/bin/env bash
# A/B FA D=256 variant 1 (256 threads, no spill) vs variant 0 (bin_v9ev), both with meta events, same session (2026-12-03)
cd $MODELS_DIR/p2p_dual_rtx5080/decode_longctx
C="tensor_fa_pm_so_g2 tensor_fa_mtp3_pm_so_g2_ev_dw"
echo "=== fa256 variant 1 (src/build/bin)" >> results/decode_ab2.txt
CFGS="$C" PROMPTS="p128k p300k" ./decode_ab5.sh
echo "=== fa256 variant 0 (bin_v9ev)" >> results/decode_ab2.txt
LD_LIBRARY_PATH=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v9ev BIN=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v9ev CFGS="$C" PROMPTS="p128k p300k" ./decode_ab5.sh
