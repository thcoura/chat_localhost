#!/usr/bin/env bash
# perf record of llama-server main thread during tensor decode (candidates + producers), 32K
Q=$MODELS_DIR/qwen4
T0="LLAMA_KPOOL_NEW_CHUNK=4096,NOOT=1,SM=tensor,LLAMA_MTP_N_CTX=65536,LLAMA_MTP_KV_WINDOW=16384,GGML_CUDA_ALLREDUCE=internal,GGML_CUDA_AR_P2P=7,GGML_META_AR_OVERLAP=4,GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216,GGML_CUDA_AR_Q8_BLOCK=0,LLAMA_SPLIT_OVERLAP=1,GGML_META_EVENTS=1,LLAMA_MTP_DEVICE_WAIT=1,GGML_CUDA_GDN_MMA_RELAX=1,LLAMA_TNS_TOPK=64,GGML_CUDA_Q8_DEDUP=1,GGML_CUDA_Q8_PRODUCERS=1,LLAMA_KV_PAD_GEOM=16"
B=$Q/bin_wip_slotc
( cd $Q; TGARGS="-ub 256 --backend-sampling" BINS="perf=$B@$T0" ./tg_ab.sh > $Q/opt/perf/tg.out 2>&1 ) &
# wait for generation phase: first "tg" request after load (prompt processing ~10 s)
for i in $(seq 1 120); do grep -q "load ok=1" $Q/opt/perf/tg.out 2>/dev/null && break; sleep 1; done
P=$(pgrep -x llama-server | head -1)
perf record -F 999 -g -p $P -o $Q/opt/perf/gen2.data -- sleep 40 > $Q/opt/perf/record.log 2>&1
wait
echo PERF DONE
