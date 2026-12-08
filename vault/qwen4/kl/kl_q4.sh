#!/usr/bin/env bash
# kl_q4.sh (2026-12-04): KLD of our fork (fused-dequant FA, positional mask) vs upstream v1.1.1 on Qwen4-35B-A3B,
# wikitext-2 test (official get-wikitext-2.sh), KV q4_0, layer split. Base logits from upstream, then fork compared.
K=$MODELS_DIR/qwen4/kl; L=$K/kl_progress.txt
M=$MODELS_DIR/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
COMMON=(-m $M -ngl 999 -sm layer -ts 57,43 -fa on -ctk q4_0 -ctv q4_0 -ot per_layer_token_embd=CPU -f $K/wikitext-2-raw/wiki.test.raw)
log(){ echo "[$(date +%T)] $*" | tee -a $L; }
for C in 32768 131072; do
  N=$([ $C = 32768 ] && echo 4 || echo 2)
  LD_LIBRARY_PATH=$K/../llama-upstream/build/bin $K/../llama-upstream/build/bin/llama-perplexity "${COMMON[@]}" -c $C --chunks $N \
    --kl-divergence-base $K/base_up_c$C.bin > $K/up_c$C.out 2> $K/up_c$C.err
  log "upstream base c=$C exit=$? $(grep -hE 'Final estimate|PPL =' $K/up_c$C.err $K/up_c$C.out | tail -1)"
  env GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 LD_LIBRARY_PATH=$K/../llama-p2p/build/bin \
    $K/../llama-p2p/build/bin/llama-perplexity "${COMMON[@]}" -c $C --chunks $N --kl-divergence-base $K/base_up_c$C.bin --kl-divergence \
    > $K/fork_c$C.out 2> $K/fork_c$C.err
  log "fork c=$C exit=$? $(grep -hE 'Mean +KLD|Same top p|Mean PPL\(Q\)/PPL|Maximum KLD' $K/fork_c$C.err $K/fork_c$C.out | tr -s ' ' | tr '\n' '|')"
done
log "KL Q4 DONE"
