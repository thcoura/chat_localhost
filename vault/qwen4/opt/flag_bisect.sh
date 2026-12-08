#!/usr/bin/env bash
# which optimization makes the chunked selection differ from the single pass at layer 16? overlap off, pairs of runs
Q=$MODELS_DIR/qwen4; D=$Q/results; : > $D/flag_bisect.txt
C="GGML_CUDA_TOP_K_SAMPLE=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DUMP_NAME=linear_attn_out GGML_META_AR_OVERLAP=1"
run() { # label, extra env
  CTX=400000 PROMPT=$Q/prompts/prompt_20k.txt PNAME=fb_s PBIN=$Q/bin_wip_t10 NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="$C $2 GGML_CUDA_DUMP_FILE=$D/fb_s.bin" $Q/opt/pp977.sh
  CTX=400000 PROMPT=$Q/prompts/prompt_20k.txt PNAME=fb_c PBIN=$Q/bin_wip_t10 NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="$C $2 LLAMA_QSA_SEL_CHUNK=256 GGML_CUDA_DUMP_FILE=$D/fb_c.bin" $Q/opt/pp977.sh
  echo "== $1: $(python3 $Q/opt/dump_bisect.py $D/fb_s.bin $D/fb_c.bin | grep -E 'tensors that differ|DIFF' | head -2 | tr '\n' ' ' | cut -c1-230)" >> $D/flag_bisect.txt
}
run "q8 dedup and producers off" "GGML_CUDA_Q8_DEDUP=0 GGML_CUDA_Q8_PRODUCERS=0"
run "scale_silu off" "GGML_CUDA_SCALE_SILU=0"
run "fast host input off" "GGML_META_FAST_HOST_INPUT=0"
run "lane reuse off" "LLAMA_LANE_REUSE=0"
run "lanes off" "LLAMA_SPLIT_OVERLAP=0"
echo "[$(date +%T)] FLAG BISECT DONE" >> $D/pp977.txt
