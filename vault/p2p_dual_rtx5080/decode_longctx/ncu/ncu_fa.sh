#!/usr/bin/env bash
# ncu_fa.sh (2026-12-04): Nsight Compute of one prefill FA kernel (D=256, K/V q4_0 fused, ncols2=2, ub 512, depth 64K),
# single GPU (GPU0), llama-bench of bin_v10. Answers what limits the FA MMA kernel (tensor pipe, stalls, spills).
D=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/ncu; B=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v10
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
export TMPDIR=$D/.tmp; mkdir -p $TMPDIR
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$B GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 GGML_CUDA_DISABLE_GRAPHS=1 \
  /usr/local/cuda-13.5/bin/ncu --kernel-name regex:flash_attn_ext_f16 --launch-skip 2030 --launch-count 1 --set full \
  -f -o $D/fa_d256_q4_ub512_d64k \
  $B/llama-bench -m "$M" -ngl 999 -fa 1 -ctk q4_0 -ctv q4_0 -p 512 -n 0 -d 65536 -r 1 > $D/ncu_fa.log 2>&1
echo "exit $?" >> $D/ncu_fa.log
/usr/local/cuda-13.5/bin/ncu -i $D/fa_d256_q4_ub512_d64k.ncu-rep --page details --print-units base > $D/fa_details.txt 2>&1
rm -rf $TMPDIR
