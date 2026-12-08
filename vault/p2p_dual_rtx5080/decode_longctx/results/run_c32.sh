#!/usr/bin/env bash
# A/B FA tile capped at 32 columns (GGML_CUDA_FATTN_MAX_NCOLS=32), src/build/bin, same session with layer base (2026-12-04)
cd $MODELS_DIR/p2p_dual_rtx5080/decode_longctx
echo "=== c32 A/B + layer base (src/build/bin) $(date '+%F %T') pl=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader | tr '\n' ' ')" >> results/decode_ab2.txt
CFGS="layer tensor_fa_pm_so_g2_gr_c32 tensor_fa_pm_so_g2_gr tensor_fa_mtp3_pm_so_g2_ev_dw_gr_b8192_c32 tensor_fa_mtp3_pm_so_g2_ev_dw_gr_b8192" PROMPTS="p128k p300k" ./decode_ab6.sh
