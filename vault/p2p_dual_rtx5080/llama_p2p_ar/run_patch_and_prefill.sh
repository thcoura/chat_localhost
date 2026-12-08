#!/usr/bin/env bash
# run_patch_and_prefill.sh: (1) correctness and speed of the P2P all-reduce patch, (2) prefill tuning.
# Waits for the long-context server run to finish (GPU is shared).
#
# Binaries:  ORIG = $LLAMA_UPSTREAM_DIR/build/bin (untouched)   PATCH = ./src/build/bin (same commit + patch)
# Configs (all -sm tensor, internal all-reduce):
#   orig_int   : original binary
#   patch_off  : patched binary, GGML_CUDA_AR_P2P unset   (must equal orig_int)
#   patch_p1   : GGML_CUDA_AR_P2P=1  chunked kernel by peer writes (decode-sized all-reduces)
#   patch_p2   : GGML_CUDA_AR_P2P=2  copy-engine path by one peer copy (prefill-sized all-reduces)
#   patch_p3   : GGML_CUDA_AR_P2P=3  both
# Correctness: deterministic completion (must be byte-identical to orig_int: the patch changes no arithmetic)
#              + perplexity on ../llama_ab/ppl_corpus.txt.
# Prefill tuning: ubatch 512/1024/2048 x {L, T_nccl, orig_int, patch_p3} on pp4096, and the internal
#              all-reduce copy threshold (GGML_CUDA_AR_COPY_THRESHOLD) 256 KiB / 1 MiB (default) / 4 MiB.
set -u
H=$MODELS_DIR/p2p_dual_rtx5080
D=$H/llama_p2p_ar; O=$D/results; mkdir -p $O
ORIG=$LLAMA_UPSTREAM_DIR/build/bin; PATCH=$D/src/build/bin
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
PROMPT="Explain in three sentences how PCIe peer-to-peer writes differ from reads."
LAYER_B=(-sm layer -ts 33/31 -ot 'blk\.34\.=CUDA0;blk\.(35|37)\.ffn_.*=CUDA0')
log() { echo "[$(date +%T)] $*" >> $O/progress.txt; }
until grep -q "SERVER LONGCTX DONE" $H/longctx/server/progress.txt 2>/dev/null; do sleep 30; done
bash $H/llama_ab/snapshot_state.sh $O/state_before.txt

cfg_env() { case $1 in orig_int|patch_off) echo "GGML_CUDA_ALLREDUCE=internal";; patch_p1) echo "GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=1";;
  patch_p2) echo "GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=2";; patch_p3) echo "GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=3";; esac; }
cfg_bin() { [ $1 = orig_int ] && echo $ORIG || echo $PATCH; }

# 1. correctness
for c in orig_int patch_off patch_p1 patch_p2 patch_p3; do
  env $(cfg_env $c) timeout -s TERM 600 $(cfg_bin $c)/llama-completion -m "$M" -ngl 999 -fa on -ctk q4_0 -ctv q4_0 -c 4096 \
    --temp 0 --seed 1 -n 96 -no-cnv -sm tensor -p "$PROMPT" > $O/out_$c.txt 2> $O/out_$c.err
  log "completion $c exit=$? md5=$(md5sum < $O/out_$c.txt | cut -c1-8) $(grep -o 'AllReduce P2P mode.*' $O/out_$c.err | head -1)"
done
for c in patch_off patch_p1 patch_p2 patch_p3; do cmp -s $O/out_orig_int.txt $O/out_$c.txt && r=IDENTICAL || r=DIFFERENT; log "output $c vs orig_int: $r"; done
for c in orig_int patch_p3; do
  env $(cfg_env $c) timeout -s TERM 900 $(cfg_bin $c)/llama-perplexity -m "$M" -ngl 999 -fa on -ctk q4_0 -ctv q4_0 -sm tensor \
    -f $H/llama_ab/ppl_corpus.txt -c 1024 --chunks 40 > $O/ppl_$c.out 2> $O/ppl_$c.err
  log "ppl $c exit=$? $(grep -h 'Final estimate' $O/ppl_$c.err | tail -1 | grep -oE 'PPL = .*')"
done

# 2. speed, same protocol as llama_ab (pp512 + tg128, depth 0 and 32768, 5 reps)
for c in orig_int patch_off patch_p1 patch_p2 patch_p3; do
  env $(cfg_env $c) timeout -s TERM 1200 $(cfg_bin $c)/llama-bench -m "$M" -ngl 999 -fa 1 -ctk q4_0 -ctv q4_0 -sm tensor \
    -p 512 -n 128 -d 0,32768 -r 5 -o json > $O/bench_$c.json 2> $O/bench_$c.err
  log "bench $c exit=$?"
done

# 3. where the time goes with P2P on (decode), for comparison with llama_ab/nsys (orig internal)
env $(cfg_env patch_p1) timeout -s TERM 900 nsys profile -t cuda --cuda-graph-trace=node -o $O/nsys_patch_p1_decode -f true \
  $PATCH/llama-completion -m "$M" -ngl 999 -fa on -ctk q4_0 -ctv q4_0 -c 4096 --temp 0 --seed 1 -n 128 -no-cnv -sm tensor -p "$PROMPT" \
  > $O/nsys_patch_p1_decode.out 2> $O/nsys_patch_p1_decode.err
nsys stats -r cuda_gpu_kern_sum --format csv -o $O/nsys_patch_p1 $O/nsys_patch_p1_decode.nsys-rep > /dev/null 2>&1
log "nsys patch_p1 done"

# 4. prefill tuning on pp4096 (depth 0), ubatch sweep
run_pp() { local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  env "${envs[@]}" timeout -s TERM 1800 "$@" -m "$M" -ngl 999 -fa 1 -ctk q4_0 -ctv q4_0 -p 4096 -n 0 -b 4096 -ub 512,1024,2048 -r 3 -o json \
    > $O/pp_$name.json 2> $O/pp_$name.err; log "pp $name exit=$?"; }
run_pp L        X=1 -- $ORIG/llama-bench "${LAYER_B[@]}"
run_pp T_nccl   X=1 -- $ORIG/llama-bench -sm tensor
run_pp orig_int GGML_CUDA_ALLREDUCE=internal -- $ORIG/llama-bench -sm tensor
run_pp patch_p3 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=3 -- $PATCH/llama-bench -sm tensor
run_pp patch_p2 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=2 -- $PATCH/llama-bench -sm tensor
for th in 262144 4194304; do
  run_pp orig_int_thr$th GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_COPY_THRESHOLD=$th -- $ORIG/llama-bench -sm tensor
done
bash $H/llama_ab/snapshot_state.sh $O/state_after.txt
log "PATCH AND PREFILL DONE"
