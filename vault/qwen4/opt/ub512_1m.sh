#!/usr/bin/env bash
# -ub 512 at 1M context: 977K prefill with the selection in chunks and a shorter CUDA graph eviction period
Q=$MODELS_DIR/qwen4
( cd $Q/llama-p2p && cmake --build build --target llama-server -j 8 > build_t9.log 2>&1; echo "EXIT $?" >> build_t9.log )
grep -q "EXIT 0" $Q/llama-p2p/build_t9.log || { echo "[$(date +%T)] BUILD FAILED" >> $Q/results/pp977.txt; exit 1; }
[ -e $Q/bin_wip_t9 ] || cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t9
PNAME=ub512_c256_ev1s PBIN=$Q/bin_wip_t9 NPRED=64 PARGS="-ub 512 --backend-sampling" XENV="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_QSA_SEL_CHUNK=256 GGML_CUDA_GRAPH_EVICT_MS=1000" $Q/opt/pp977.sh
grep -q "ub512_c256_ev1s prompt_n" $Q/results/pp977.txt || PNAME=ub512_c128_ev1s PBIN=$Q/bin_wip_t9 NPRED=64 PARGS="-ub 512 --backend-sampling" XENV="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_QSA_SEL_CHUNK=128 GGML_CUDA_GRAPH_EVICT_MS=1000" $Q/opt/pp977.sh
echo "[$(date +%T)] UB512 1M DONE" >> $Q/results/pp977.txt
