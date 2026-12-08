#!/usr/bin/env bash
# ncu_mmq.sh (2026-12-04): Nsight Compute of prefill MMQ kernels for the i-quants (IQ3_S=21, IQ4_XS=23), ub 512, GPU0, bin_v10.
D=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/ncu; B=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v10
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
export TMPDIR=$D/.tmp; mkdir -p $TMPDIR
for T in 21 23 12; do
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$B GGML_CUDA_DISABLE_GRAPHS=1 \
  /usr/local/cuda-13.5/bin/ncu --kernel-name-base demangled --kernel-name "regex:mul_mat_q<\(ggml_type\)$T, \(int\)128, \(bool\)0" \
  --launch-skip 40 --launch-count 1 --set full -f -o $D/mmq_t$T \
  $B/llama-bench -m "$M" -ngl 999 -fa 1 -ctk q4_0 -ctv q4_0 -p 2048 -n 0 -r 1 > $D/ncu_mmq_t$T.log 2>&1
/usr/local/cuda-13.5/bin/ncu -i $D/mmq_t$T.ncu-rep --page details --print-units base > $D/mmq_t${T}_details.txt 2>&1
done
rm -rf $TMPDIR
