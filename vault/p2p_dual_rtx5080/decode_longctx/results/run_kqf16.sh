#!/usr/bin/env bash
# A/B KQ two-level FP16 accumulation (GGML_CUDA_FA_KQ_F16ACC=4, src/build/bin) vs bin_v10, same session, then KLD (2026-12-04)
cd $MODELS_DIR/p2p_dual_rtx5080/decode_longctx
C="tensor_fa_pm_so_g2_gr tensor_fa_mtp3_pm_so_g2_ev_dw_gr"
echo "=== kq f16acc=4 (src/build/bin)" >> results/decode_ab2.txt
CFGS="$C" PROMPTS="p128k p300k" ./decode_ab5.sh
echo "=== kq f32 base (bin_v10)" >> results/decode_ab2.txt
LD_LIBRARY_PATH=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v10 BIN=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v10 CFGS="$C" PROMPTS="p128k p300k" ./decode_ab5.sh
cd $MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/results_gdn
sed -e '/^run /d' -e '/^log "KL GDN DONE"/d' run_kl_gdn.sh > run_kl_kqf16.sh
cat >> run_kl_kqf16.sh <<'EOS'
run tensor_g2_gr_kqf16 32768 2 "-sm tensor" "${TENV[@]}" GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_CUDA_GDN_MMA_RELAX=1
run tensor_g2_gr_kqf16 131072 1 "-sm tensor" "${TENV[@]}" GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_CUDA_GDN_MMA_RELAX=1
log "KL KQF16 DONE"
EOS
bash run_kl_kqf16.sh
