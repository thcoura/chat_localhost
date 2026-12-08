#!/usr/bin/env bash
# run_block.sh <label>: one measurement block under the CURRENT driver state.
#   bench order: L (layer, exact server split), T_nccl (tensor, NCCL all-reduce), T_int (tensor, internal all-reduce), L again (drift check)
#   each: llama-bench pp512 + tg128 at depth 0 and 32768, 5 repetitions, JSON output
#   correctness: deterministic 96-token completion per config, compared byte-for-byte against L
set -u
D=$MODELS_DIR/p2p_dual_rtx5080/llama_ab
L=$D/$1; mkdir -p "$L"
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
BENCH=$LLAMA_UPSTREAM_DIR/build/bin/llama-bench
COMP=$LLAMA_UPSTREAM_DIR/build/bin/llama-completion
COMMON=(-m "$M" -ngl 999 -fa 1 -ctk q4_0 -ctv q4_0)
LAYER=(-sm layer -ts 33/31 -ot 'blk\.34\.=CUDA0;blk\.(35|37)\.ffn_.*=CUDA0')
TENSOR=(-sm tensor)
PROMPT="Explain in three sentences how PCIe peer-to-peer writes differ from reads."

bash $D/snapshot_state.sh "$L/state_before.txt"
run_bench() { # name, env..., -- args...
  local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  echo "[$(date +%T)] bench $name" >> "$L/progress.txt"
  env "${envs[@]}" NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT NCCL_DEBUG_FILE="$L/nccl_$name.%p.log" timeout -s TERM 1200 "$BENCH" "${COMMON[@]}" "$@" -p 512 -n 128 -d 0,32768 -r 5 -o json > "$L/bench_$name.json" 2> "$L/bench_$name.err"
  echo "  exit=$? $(cat "$L"/nccl_$name.*.log 2>/dev/null | grep -hoE 'via [A-Za-z0-9/]+' | sort -u | tr '\n' ' ')" >> "$L/progress.txt"
}
run_comp() {
  local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env "${envs[@]}" timeout -s TERM 600 "$COMP" -m "$M" -ngl 999 -fa on -ctk q4_0 -ctv q4_0 -c 4096 --temp 0 --seed 1 -n 96 -no-cnv -p "$PROMPT" "$@" > "$L/out_$name.txt" 2> "$L/out_$name.err"
  echo "[$(date +%T)] completion $name exit=$? bytes=$(wc -c < "$L/out_$name.txt")" >> "$L/progress.txt"
}
run_bench L        X=1 -- "${LAYER[@]}"
run_bench T_nccl   X=1 -- "${TENSOR[@]}"
run_bench T_int    GGML_CUDA_ALLREDUCE=internal -- "${TENSOR[@]}"
run_bench L_again  X=1 -- "${LAYER[@]}"
run_comp L      X=1 -- -sm layer -ts 33,31 -ot 'blk\.34\.=CUDA0,blk\.(35|37)\.ffn_.*=CUDA0'
run_comp T_nccl X=1 -- -sm tensor
run_comp T_int  GGML_CUDA_ALLREDUCE=internal -- -sm tensor
for n in T_nccl T_int; do cmp -s "$L/out_L.txt" "$L/out_$n.txt" && r=IDENTICAL || r=DIFFERENT; echo "output $n vs L: $r" >> "$L/progress.txt"; done
bash $D/snapshot_state.sh "$L/state_after.txt"
echo "[$(date +%T)] BLOCK DONE" >> "$L/progress.txt"
