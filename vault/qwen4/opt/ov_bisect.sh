#!/usr/bin/env bash
# which mode is right at layer 16? reference without the all-reduce overlap (whole [2048, 512] tensors), single and chunked
Q=$MODELS_DIR/qwen4; D=$Q/results
C="GGML_CUDA_TOP_K_SAMPLE=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DUMP_NAME=linear_attn_out,indexer_q GGML_META_AR_OVERLAP=1"
CTX=400000 PROMPT=$Q/prompts/prompt_20k.txt PNAME=bis_noov_single PBIN=$Q/bin_wip_t10 NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="$C GGML_CUDA_DUMP_FILE=$D/bis_noov_single.bin" $Q/opt/pp977.sh
CTX=400000 PROMPT=$Q/prompts/prompt_20k.txt PNAME=bis_noov_chunk  PBIN=$Q/bin_wip_t10 NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="$C LLAMA_QSA_SEL_CHUNK=256 GGML_CUDA_DUMP_FILE=$D/bis_noov_chunk.bin" $Q/opt/pp977.sh
echo "[$(date +%T)] OV BISECT DONE" >> $D/pp977.txt
