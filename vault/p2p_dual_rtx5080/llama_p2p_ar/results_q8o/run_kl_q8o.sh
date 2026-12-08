#!/usr/bin/env bash
# run_kl_q8o.sh: KL against the layer reference (protocol of longctx/run_kl.sh) for
#   fp32  : FP32 wire (GGML_CUDA_AR_BF16_THRESHOLD=0), to size the share of the BF16 wire in the tensor divergence
#   q8o1  : Q8 block 32 + 1 BF16 outlier per block        q8o2 : Q8 block 32 + 2 BF16 outliers per block
set -u
D=$(cd "$(dirname "$0")" && pwd); X=$MODELS_DIR/p2p_dual_rtx5080/longctx
P=$D/../src/build/bin/llama-perplexity
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
SCALE=$(python3 -c "print(round(675840/262144, 4))")
COMMON=(-m "$M" -ngl 999 -fa on -ctk q4_0 -ctv q4_0 -f $X/corpus/documento_a.tex --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144 -sm tensor)
BASEENV=(GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216)
log() { echo "[$(date +%T)] $*" >> $D/kl_progress.txt; }
run() { local name=$1 C=$2 N=$3; shift 3
  env "${BASEENV[@]}" "$@" timeout -s TERM 3600 $P "${COMMON[@]}" -c $C --chunks $N \
    --kl-divergence-base $X/kl/base_L_c${C}.bin --kl-divergence > $D/kl_${name}_c${C}.out 2> $D/kl_${name}_c${C}.err
  log "$name c=$C exit=$? $(grep -hE 'Mean +KLD|Same top p|Mean PPL\(Q\)|Maximum KLD|RMS Δp' $D/kl_${name}_c${C}.err $D/kl_${name}_c${C}.out | tr -s ' ' | tr '\n' '|')"; }
run fp32 32768 2 GGML_CUDA_AR_BF16_THRESHOLD=0
run q8o1 32768 2 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1
run q8o2 32768 2 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=2
run fp32 131072 1 GGML_CUDA_AR_BF16_THRESHOLD=0
run q8o1 131072 1 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1
log "KL Q8O DONE"
