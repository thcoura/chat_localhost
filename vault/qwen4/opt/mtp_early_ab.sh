#!/usr/bin/env bash
# LLAMA_MTP_EARLY off/on (tensor t3 + scale_silu), waits for the running nsys profile
Q=$MODELS_DIR/qwen4
until tail -1 $Q/nsys/prod_gen.txt | grep -q "NSYS PROD DONE"; do sleep 5; done
T0="LLAMA_KPOOL_NEW_CHUNK=4096,NOOT=1,SM=tensor,LLAMA_MTP_N_CTX=65536,LLAMA_MTP_KV_WINDOW=16384,GGML_CUDA_ALLREDUCE=internal,GGML_CUDA_AR_P2P=7,GGML_META_AR_OVERLAP=4,GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216,GGML_CUDA_AR_Q8_BLOCK=0,LLAMA_SPLIT_OVERLAP=1,GGML_META_EVENTS=1,LLAMA_MTP_DEVICE_WAIT=1,GGML_CUDA_GDN_MMA_RELAX=1,LLAMA_TNS_TOPK=64,GGML_CUDA_Q8_DEDUP=1,GGML_CUDA_Q8_PRODUCERS=1,LLAMA_KV_PAD_GEOM=16,GGML_META_FAST_HOST_INPUT=1,GGML_CUDA_SCALE_SILU=1"
B=$Q/bin_wip_scsilu
echo "--- TENSOR t3+scsilu LLAMA_MTP_EARLY off/on ABAB 32K $(date +%T) load=$(cut -d' ' -f1 /proc/loadavg)" >> $Q/results/tg_ab.txt
cd $Q; TGARGS="-ub 256 --backend-sampling" BINS="me0=$B@$T0 me1=$B@$T0,LLAMA_MTP_EARLY=1 me0b=$B@$T0 me1b=$B@$T0,LLAMA_MTP_EARLY=1" ./tg_ab.sh > $Q/results/mtpearly.out 2>&1
echo "MTP EARLY AB DONE" >> $Q/results/mtpearly.out
