#!/usr/bin/env bash
# which call sites issue the small device-to-device memcpy nodes (16384 B, ~700 per ubatch)? short prompt, t7
Q=$MODELS_DIR/qwen4; D=$Q/results
until grep -q "CRASH HUNT DONE" $D/pp977.txt; do sleep 3; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
( cd $Q/llama-p2p && cmake --build build --target llama-server -j 8 > build_t14.log 2>&1; echo "EXIT $?" >> build_t14.log )
grep -q "EXIT 0" $Q/llama-p2p/build_t14.log || { echo "[$(date +%T)] BUILD FAILED" >> $D/pp977.txt; exit 1; }
[ -e $Q/bin_wip_t14 ] || cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t14
CTX=400000 PROMPT=$Q/prompts/prompt_20k.txt PNAME=d2d PBIN=$Q/bin_wip_t14 NPRED=4 PARGS="-ub 512 --backend-sampling" XENV="GGML_CUDA_TOP_K_SAMPLE=1 GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 GGML_CUDA_D2D_TRACE=1" $Q/opt/pp977.sh
grep "D2D_TRACE" $D/server_pp977_d2d.log | sort | uniq -c | sort -rn | head -40 > $D/d2d_trace.txt
echo "[$(date +%T)] D2D TRACE DONE lines=$(wc -l < $D/d2d_trace.txt)" >> $D/pp977.txt
