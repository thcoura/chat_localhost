#!/usr/bin/env bash
# run_kl_n128.sh (2026-12-04): KL against the layer reference, current build (v13 env), with and without
# GGML_CUDA_FATTN_NCOLS128=1 (FA tile of 128 columns: ncols1 64 x ncols2 2). Same protocol as results_g2.
set -u
D=$(cd "$(dirname "$0")" && pwd); X=$MODELS_DIR/p2p_dual_rtx5080/longctx
P=$D/../src/build/bin/llama-perplexity
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
SCALE=$(python3 -c "print(round(675840/262144, 4))")
COMMON=(-m "$M" -ngl 999 -fa on -ctk q4_0 -ctv q4_0 -f $X/corpus/documento_a.tex --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144)
TENV=(GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32
      GGML_CUDA_AR_Q8_OUTLIERS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1 GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_META_EVENTS=1 GGML_CUDA_GDN_MMA_RELAX=1)
log() { echo "[$(date +%T)] $*" >> $D/kl_progress.txt; }
run() { local name=$1 C=$2 N=$3 SPLIT=$4; shift 4
  env "$@" timeout -s TERM 3600 $P "${COMMON[@]}" $SPLIT -c $C --chunks $N \
    --kl-divergence-base $X/kl/base_L_c${C}.bin --kl-divergence > $D/kl_${name}_c${C}.out 2> $D/kl_${name}_c${C}.err
  log "$name c=$C exit=$? $(grep -hE 'Mean +KLD|Same top p|Mean PPL\(Q\)|Maximum KLD|RMS Δp' $D/kl_${name}_c${C}.err $D/kl_${name}_c${C}.out | tr -s ' ' | tr '\n' '|')"; }
run tensor      32768 2 "-sm tensor" "${TENV[@]}"
run tensor_n128 32768 2 "-sm tensor" "${TENV[@]}" GGML_CUDA_FATTN_NCOLS128=1
run tensor      131072 1 "-sm tensor" "${TENV[@]}"
run tensor_n128 131072 1 "-sm tensor" "${TENV[@]}" GGML_CUDA_FATTN_NCOLS128=1
log "KL N128 DONE"
