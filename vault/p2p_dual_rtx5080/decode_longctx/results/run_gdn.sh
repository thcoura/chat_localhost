#!/usr/bin/env bash
# A/B chunked GDN on the -sm tensor shard (GGML_CUDA_GDN_MMA_RELAX=1), same session, then KLD (2026-12-04)
cd $MODELS_DIR/p2p_dual_rtx5080/decode_longctx
echo "=== gdn relax A/B (src/build/bin)" >> results/decode_ab2.txt
CFGS="tensor_fa_pm_so_g2_gr tensor_fa_pm_so_g2 tensor_fa_mtp3_pm_so_g2_ev_dw_gr tensor_fa_mtp3_pm_so_g2_ev_dw" PROMPTS="p128k p300k" ./decode_ab5.sh
