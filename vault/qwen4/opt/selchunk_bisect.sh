#!/usr/bin/env bash
# first tensor that differs between single-pass and chunked selection: short prompt, every ubatch, -ub 512, ctx 400K
Q=$MODELS_DIR/qwen4; D=$Q/results
C="GGML_CUDA_TOP_K_SAMPLE=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DUMP_NAME=${DNAMES:-indexer_q,kqv_out,hc_combine,linear_attn_out}"
CTX=400000 PROMPT=$Q/prompts/prompt_20k.txt PNAME=bis_single PBIN=$Q/bin_wip_t10 NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="$C $XA GGML_CUDA_DUMP_FILE=$D/bis_single.bin" $Q/opt/pp977.sh
CTX=400000 PROMPT=$Q/prompts/prompt_20k.txt PNAME=bis_chunk  PBIN=$Q/bin_wip_t10 NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="$C $XB LLAMA_QSA_SEL_CHUNK=256 GGML_CUDA_DUMP_FILE=$D/bis_chunk.bin" $Q/opt/pp977.sh
python3 $Q/opt/dump_bisect.py $D/bis_single.bin $D/bis_chunk.bin > $D/selchunk_bisect.txt 2>&1
echo "[$(date +%T)] BISECT DONE" >> $D/pp977.txt
