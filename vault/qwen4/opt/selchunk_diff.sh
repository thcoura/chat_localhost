#!/usr/bin/env bash
# where does the chunked selection differ from the single pass? dumps of the picks and row lists, -ub 512, ctx 400K, 300K prompt
Q=$MODELS_DIR/qwen4; D=$Q/results
until grep -q "DETERMINISM DONE" $D/perf_1m.txt; do sleep 3; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
( cd $Q/llama-p2p && cmake --build build --target llama-server -j 8 > build_t10.log 2>&1; echo "EXIT $?" >> build_t10.log )
grep -q "EXIT 0" $Q/llama-p2p/build_t10.log || { echo "[$(date +%T)] BUILD FAILED" >> $D/pp977.txt; exit 1; }
[ -e $Q/bin_wip_t10 ] || cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t10
C="GGML_CUDA_TOP_K_SAMPLE=1 GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DUMP_NAME=indexer_top_k,indexer_sel_rows GGML_CUDA_DUMP_EVERY=40"
CTX=400000 PROMPT=$Q/prompts/code_300k.txt PNAME=dump_single PBIN=$Q/bin_wip_t10 NPRED=8 PARGS="-ub 512 --backend-sampling" XENV="$C GGML_CUDA_DUMP_FILE=$D/dump_single.bin" $Q/opt/pp977.sh
CTX=400000 PROMPT=$Q/prompts/code_300k.txt PNAME=dump_chunk PBIN=$Q/bin_wip_t10 NPRED=8 PARGS="-ub 512 --backend-sampling" XENV="$C LLAMA_QSA_SEL_CHUNK=256 GGML_CUDA_DUMP_FILE=$D/dump_chunk.bin" $Q/opt/pp977.sh
ls -la $D/dump_single.bin $D/dump_chunk.bin | awk '{print $5,$9}' > $D/selchunk_diff.txt
python3 $Q/opt/dump_compare.py $D/dump_single.bin $D/dump_chunk.bin >> $D/selchunk_diff.txt 2>&1
echo "[$(date +%T)] SELCHUNK DIFF DONE" >> $D/pp977.txt
