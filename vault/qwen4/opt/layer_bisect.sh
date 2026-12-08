#!/usr/bin/env bash
# first tensor of layers 15/16 that differs between single-pass and chunked selection (first full ubatch, overlap off)
Q=$MODELS_DIR/qwen4; D=$Q/results
( cd $Q/llama-p2p && cmake --build build --target llama-server -j 8 > build_t11.log 2>&1; echo "EXIT $?" >> build_t11.log )
grep -q "EXIT 0" $Q/llama-p2p/build_t11.log || { echo "[$(date +%T)] BUILD FAILED" >> $D/pp977.txt; exit 1; }
[ -e $Q/bin_wip_t11 ] || cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t11
C="GGML_CUDA_TOP_K_SAMPLE=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DUMP_NAME=${DNAMES:--15,-16} GGML_CUDA_DUMP_MAX=2 GGML_META_AR_OVERLAP=1 LLAMA_SPLIT_OVERLAP=0"
CTX=400000 PROMPT=$Q/prompts/prompt_20k.txt PNAME=lb_s PBIN=$Q/bin_wip_t11 NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="$C GGML_CUDA_DUMP_FILE=$D/lb_s.bin" $Q/opt/pp977.sh
CTX=400000 PROMPT=$Q/prompts/prompt_20k.txt PNAME=lb_c PBIN=$Q/bin_wip_t11 NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="$C LLAMA_QSA_SEL_CHUNK=256 GGML_CUDA_DUMP_FILE=$D/lb_c.bin" $Q/opt/pp977.sh
ls -la $D/lb_s.bin $D/lb_c.bin | awk '{print $5,$9}' > $D/layer_bisect.txt
python3 $Q/opt/dump_bisect.py $D/lb_s.bin $D/lb_c.bin >> $D/layer_bisect.txt 2>&1
echo "[$(date +%T)] LAYER BISECT DONE" >> $D/pp977.txt
