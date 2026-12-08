#!/usr/bin/env bash
# second QA of -ub 512 without overlap: chunk 64 (other rounding), after the fix of the small remainder chunk
Q=$MODELS_DIR/qwen4
( cd $Q/llama-p2p && cmake --build build --target llama-server -j 8 > build_t13.log 2>&1; echo "EXIT $?" >> build_t13.log )
grep -q "EXIT 0" $Q/llama-p2p/build_t13.log || { echo "BUILD FAILED" >> $Q/results/qa_1m.txt; exit 1; }
[ -e $Q/bin_wip_t13 ] || cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t13
cd $Q; echo "--- QA 977K TENSOR t7c2 (-ub 512, sel chunk 64, AR overlap off, remainder fix) bin_wip_t13 $(date +%T)" >> results/qa_1m.txt
env LLAMA_KPOOL_NEW_CHUNK=4096 NOOT=1 SM=tensor LLAMA_MTP_N_CTX=65536 LLAMA_MTP_KV_WINDOW=16384 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=1 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=0 GGML_CUDA_AR_BF16_ASYNC=1 LLAMA_SPLIT_OVERLAP=1 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 LLAMA_KV_PAD_GEOM=16 LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_QSA_SEL_CHUNK=64 GGML_CUDA_GRAPH_EVICT_MS=1000 QBIN=$Q/bin_wip_t13 QARGS="-ub 512 --backend-sampling" ./qa_1m.sh > results/qa_t7c2.out 2>&1
