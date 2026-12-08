#!/usr/bin/env bash
# A/B GGML_META_FAST_HOST_INPUT=1 (async upload of the CPU token embeddings to the meta backend), src/build/bin, 2026-12-04
cd $MODELS_DIR/p2p_dual_rtx5080/decode_longctx
echo "=== fast host input A/B (src/build/bin) $(date '+%F %T')" >> results/decode_ab2.txt
M=tensor_fa_mtp3_pm_so_g2_ev_dw_gr_b8192; T=tensor_fa_pm_so_g2_gr
CFGS="layer $M ${M}_fh $T ${T}_fh ${M}_fh $M" PROMPTS="p128k p300k" ./decode_ab6.sh
