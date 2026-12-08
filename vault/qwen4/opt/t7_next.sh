#!/usr/bin/env bash
# after t7: potential of -ub 1024 (context 400K, where it fits) and a windowed profile of t7 at 600K / 900K
Q=$MODELS_DIR/qwen4; B=$Q/bin_wip_t13
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 GGML_CUDA_GRAPH_EVICT_MS=1000"
echo "--- TENSOR t7 -ub 1024 vs 512 at 400K ctx $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/perf_1m.txt
echo "# ctx 400K -ub 512 (t7)" >> $Q/results/perf_1m.txt;  CTX=400000 CFGS=tnsx PBIN=$B XENV="$X" XARGS="-ub 512" $Q/perf_1m.sh
echo "# ctx 400K -ub 1024" >> $Q/results/perf_1m.txt;      CTX=400000 CFGS=tnsx PBIN=$B XENV="$X" XARGS="-ub 1024" $Q/perf_1m.sh
echo "UB1024 TEST DONE" >> $Q/results/perf_1m.txt
env LLAMA_KPOOL_NEW_CHUNK=4096 NOOT=1 SM=tensor LLAMA_MTP_N_CTX=65536 LLAMA_MTP_KV_WINDOW=16384 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=0 LLAMA_SPLIT_OVERLAP=1 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 LLAMA_KV_PAD_GEOM=16 $X \
  WIN1=600000 WIN2=900000 PBIN=$B PNAME=tpp977_t7 PARGS="-ub 512 --backend-sampling" $Q/nsys/nsys_pp977_win.sh
echo "T7 PROFILE DONE" >> $Q/results/perf_1m.txt
