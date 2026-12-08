#!/usr/bin/env bash
# what does the draft (MTP) catch-up cost in the prefill? t7, 300K prompt, ctx 400K: with the draft context and without
Q=$MODELS_DIR/qwen4; B=$Q/bin_wip_t16
X="GGML_CUDA_TOP_K_SAMPLE=1 GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128"
CTX=400000 PROMPT=$Q/prompts/code_300k.txt PNAME=mtp_on  PBIN=$B NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="$X" $Q/opt/pp977.sh
NMAX=0 CTX=400000 PROMPT=$Q/prompts/code_300k.txt PNAME=mtp_off PBIN=$B NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="$X" $Q/opt/pp977.sh
echo "[$(date +%T)] MTP COST DONE" >> $Q/results/pp977.txt
