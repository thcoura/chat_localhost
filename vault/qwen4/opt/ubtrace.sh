#!/usr/bin/env bash
# per-ubatch host timeline of t7 on the 300K prompt (ctx 400K): which ubatches are slow and in which step
Q=$MODELS_DIR/qwen4; D=$Q/results
until grep -q "COPY2D TEST DONE" $D/perf_1m.txt; do sleep 3; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
( cd $Q/llama-p2p && cmake --build build --target llama-server -j 8 > build_t16.log 2>&1; echo "EXIT $?" >> build_t16.log )
grep -q "EXIT 0" $Q/llama-p2p/build_t16.log || { echo "[$(date +%T)] BUILD FAILED" >> $D/pp977.txt; exit 1; }
[ -e $Q/bin_wip_t16 ] || cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t16
CTX=400000 PROMPT=$Q/prompts/code_300k.txt PNAME=ubt PBIN=$Q/bin_wip_t16 NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="GGML_CUDA_TOP_K_SAMPLE=1 GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_UBATCH_TRACE=1" $Q/opt/pp977.sh
grep "UBT " $D/server_pp977_ubt.log | sed 's/.*UBT /UBT /' > $D/ubtrace.txt
echo "[$(date +%T)] UBTRACE DONE lines=$(wc -l < $D/ubtrace.txt)" >> $D/pp977.txt
