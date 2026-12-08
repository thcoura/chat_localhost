#!/usr/bin/env bash
# A/B q4_0 dequant chunked mapping (src/build/bin) vs bin_v10, same session (2026-12-04)
cd $MODELS_DIR/p2p_dual_rtx5080/decode_longctx
C="tensor_fa_pm_so_g2_gr tensor_fa_mtp3_pm_so_g2_ev_dw_gr"
echo "=== q4_0 dequant chunked (src/build/bin)" >> results/decode_ab2.txt
CFGS="$C" PROMPTS="p128k p300k" ./decode_ab5.sh
echo "=== q4_0 dequant old (bin_v10)" >> results/decode_ab2.txt
LD_LIBRARY_PATH=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v10 BIN=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v10 CFGS="$C" PROMPTS="p128k p300k" ./decode_ab5.sh
