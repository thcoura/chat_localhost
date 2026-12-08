#!/usr/bin/env bash
# layer 15 tensors of device 1 (the peer shard), single-pass against chunked selection, first full ubatch, overlap off
Q=$MODELS_DIR/qwen4; D=$Q/results
( cd $Q/llama-p2p && cmake --build build --target llama-server -j 8 > build_t12.log 2>&1; echo "EXIT $?" >> build_t12.log )
grep -q "EXIT 0" $Q/llama-p2p/build_t12.log || { echo "[$(date +%T)] BUILD FAILED" >> $D/pp977.txt; exit 1; }
[ -e $Q/bin_wip_t12 ] || cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t12
C="GGML_CUDA_TOP_K_SAMPLE=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DUMP_NAME=-15 GGML_CUDA_DUMP_MAX=2 GGML_CUDA_DUMP_DEV=1 GGML_META_AR_OVERLAP=1 LLAMA_SPLIT_OVERLAP=0"
CTX=400000 PROMPT=$Q/prompts/prompt_20k.txt PNAME=d1_s PBIN=$Q/bin_wip_t12 NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="$C GGML_CUDA_DUMP_FILE=$D/d1_s.bin" $Q/opt/pp977.sh
CTX=400000 PROMPT=$Q/prompts/prompt_20k.txt PNAME=d1_c PBIN=$Q/bin_wip_t12 NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="$C LLAMA_QSA_SEL_CHUNK=256 GGML_CUDA_DUMP_FILE=$D/d1_c.bin" $Q/opt/pp977.sh
python3 $Q/opt/dump_bisect.py $D/d1_s.bin $D/d1_c.bin > $D/dev1_bisect.txt 2>&1
echo "[$(date +%T)] DEV1 BISECT DONE" >> $D/pp977.txt
