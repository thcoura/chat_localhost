#!/usr/bin/env bash
# run_kl_q8.sh: KL of the patched tensor split against the layer reference (same bases and protocol as
# longctx/run_kl.sh: test document text, YaRN as the server, q4_0 KV). Configs:
#   v3_bf16 : P2P=7 (hybrid copy) + overlap 4, BF16 wire (control: must match the earlier T_int numbers)
#   q8_32   : same + Q8 wire, block 32       q8_128 : same + Q8 wire, block 128
set -u
D=$(cd "$(dirname "$0")" && pwd); X=$MODELS_DIR/p2p_dual_rtx5080/longctx
P=$D/../src/build/bin/llama-perplexity
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
SCALE=$(python3 -c "print(round(675840/262144, 4))")
COMMON=(-m "$M" -ngl 999 -fa on -ctk q4_0 -ctv q4_0 -f $X/corpus/documento_a.tex --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144 -sm tensor)
BASEENV=(GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216)
log() { echo "[$(date +%T)] $*" >> $D/kl_progress.txt; }
run() { local name=$1 C=$2 N=$3 qb=$4
  env "${BASEENV[@]}" GGML_CUDA_AR_Q8_BLOCK=$qb timeout -s TERM 3600 $P "${COMMON[@]}" -c $C --chunks $N \
    --kl-divergence-base $X/kl/base_L_c${C}.bin --kl-divergence > $D/kl_${name}_c${C}.out 2> $D/kl_${name}_c${C}.err
  log "$name c=$C exit=$? $(grep -hE 'Mean +KLD|Same top p|Mean PPL\(Q\)|Maximum KLD|99.9%  KLD|RMS Δp' $D/kl_${name}_c${C}.err $D/kl_${name}_c${C}.out | tr -s ' ' | tr '\n' '|')"; }
run v3_bf16 32768 2 0
run q8_32   32768 2 32
run q8_128  32768 2 128
run q8_32   131072 1 32
run v3_bf16 131072 1 0
log "KL Q8 DONE"
