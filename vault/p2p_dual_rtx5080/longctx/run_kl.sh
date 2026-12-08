#!/usr/bin/env bash
# run_kl.sh: KL-divergence of the tensor split (T_int, T_nccl) against the layer split (L, reference),
# on the test document copy (corpus/documento_a.tex, 312K tokens), at 32K and 128K context.
#
# How it works: llama-perplexity evaluates each chunk of n_ctx tokens and scores the second half.
#   1. L run with --kl-divergence-base FILE: saves the full next-token distribution of every scored token.
#   2. T run with --kl-divergence-base FILE --kl-divergence: same tokens, prints KL(L || T), the fraction of
#      positions where both pick the same top token, and the PPL of each.
# Rope: same YaRN scaling as the server (ctx 675840 over native 262144), so the model is tested as served.
# The base files are large (n_vocab 248320 x 2 bytes per scored token) and are kept in kl/base_*.bin.
set -u
X=$MODELS_DIR/p2p_dual_rtx5080/longctx
O=$X/kl; mkdir -p $O
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
P=$LLAMA_UPSTREAM_DIR/build/bin/llama-perplexity
TXT=$X/corpus/documento_a.tex
SCALE=$(python3 -c "print(round(675840/262144, 4))")
ROPE=(--rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144)
COMMON=(-m "$M" -ngl 999 -fa on -ctk q4_0 -ctv q4_0 -f $TXT "${ROPE[@]}")
LAYER=(-sm layer -ts 33,31 -ot 'blk\.34\.=CUDA0,blk\.(35|37)\.ffn_.*=CUDA0')
log() { echo "[$(date +%T)] $*" >> $O/progress.txt; }
for spec in "32768 2" "131072 1"; do
  set -- $spec; C=$1; N=$2; BASE=$O/base_L_c${C}.bin
  bash $MODELS_DIR/p2p_dual_rtx5080/llama_ab/snapshot_state.sh $O/state_before_c${C}.txt
  timeout -s TERM 3600 $P "${COMMON[@]}" "${LAYER[@]}" -c $C --chunks $N --kl-divergence-base $BASE > $O/L_c${C}.out 2> $O/L_c${C}.err
  log "L c=$C exit=$? base=$(du -h $BASE 2>/dev/null | cut -f1) $(grep -h 'Final estimate' $O/L_c${C}.err | tail -1)"
  for cfg in T_int T_nccl; do
    [ $cfg = T_int ] && E=(env GGML_CUDA_ALLREDUCE=internal) || E=(env X=1)
    timeout -s TERM 3600 "${E[@]}" $P "${COMMON[@]}" -sm tensor -c $C --chunks $N --kl-divergence-base $BASE --kl-divergence > $O/${cfg}_c${C}.out 2> $O/${cfg}_c${C}.err
    log "$cfg c=$C exit=$? $(grep -hE 'Mean +KLD|Same top p|Mean PPL\(Q\)' $O/${cfg}_c${C}.err $O/${cfg}_c${C}.out | tr -s ' ' | tr '\n' '|')"
  done
done
log "KL DONE"
