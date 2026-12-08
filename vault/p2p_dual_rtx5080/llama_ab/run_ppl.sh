#!/usr/bin/env bash
# run_ppl.sh <block_dir>: perplexity of L, T_nccl, T_int on the fixed corpus (ppl_corpus.txt, sha256 in ppl_corpus.sha256).
# 40 chunks x 1024 tokens. A real data-corruption bug would blow perplexity up; FP summation-order differences
# move it only in the last digits.
set -u
D=$MODELS_DIR/p2p_dual_rtx5080/llama_ab
B=$D/$1; mkdir -p "$B"
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
P=$LLAMA_UPSTREAM_DIR/build/bin/llama-perplexity
COMMON=(-m "$M" -ngl 999 -fa on -ctk q4_0 -ctv q4_0 -f $D/ppl_corpus.txt -c 1024 --chunks 40)
run() { local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env "${envs[@]}" timeout -s TERM 900 "$P" "${COMMON[@]}" "$@" > "$B/ppl_$name.out" 2> "$B/ppl_$name.err"
  echo "[$(date +%T)] ppl $name exit=$? $(grep -hE 'Final estimate' "$B/ppl_$name.err" "$B/ppl_$name.out" | tail -1)" >> "$B/progress.txt"; }
run L      X=1 -- -sm layer -ts 33,31 -ot 'blk\.34\.=CUDA0,blk\.(35|37)\.ffn_.*=CUDA0'
run T_nccl X=1 -- -sm tensor
run T_int  GGML_CUDA_ALLREDUCE=internal -- -sm tensor
