#!/usr/bin/env bash
# build t30 (split scoring of the indexer between the two devices, LLAMA_QSA_SPLIT_INDEXER=1): output check at context
# 400K against t27/t29 (md5 5438c7a8 / 71cd8bd5), 2 lanes, -ub 512. Off first (the build itself), then on.
Q=$MODELS_DIR/qwen4; D=$Q/results; L=$D/perf_1m.txt
for p in $(ps -eo pid,args | grep -E "bash .*opt/goal_mq3.sh|opt/pp977.sh|qwen4/perf_1m.sh" | grep -v grep | awk '{print $1}'); do kill $p; done
SP=$(pgrep -x llama-server); [ -n "$SP" ] && kill -INT $SP; for i in $(seq 1 40); do pgrep -x llama-server >/dev/null || break; sleep 1; done
echo "[$(date +%T)] GMQ3 stopped by the split scoring test: $(cat $D/goal_soak.txt 2>/dev/null | cut -d: -f4-)" >> $D/pp977.txt
rm -rf $Q/bin_wip_t30 $Q/bin_wip_t30_ur; cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t30
BASE=$Q/bin_wip_t30 $Q/opt/build_mmq_variant.sh ur -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1 > $D/build_mmq_ur_t30.log 2>&1
grep -q "VARIANT ur BUILD DONE" $D/build_mmq_ur_t30.log || { echo "SPLIT TEST: variant build failed" >> $L; exit 1; }
B=$Q/bin_wip_t30_ur
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
S="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64"
CD="CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory CUDA_COREDUMP_FILE=$Q/prompts/gpucore/gpucore_%p_%t"
echo "--- split scoring of the indexer (build t30 ur) $(date +%T), reference md5 5438c7a8 / 71cd8bd5" >> $L
for e in ${SPLITS:-"LLAMA_QSA_SPLIT_INDEXER=0" "LLAMA_QSA_SPLIT_INDEXER=1"}; do
  echo "# split: $e, 2 lanes, -ub 512 ctx 400K load=$(cut -d' ' -f1 /proc/loadavg)" >> $L
  CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U $S $CD $e $XTRA" XARGS="-ub 512" $Q/perf_1m.sh
  cp $D/server_perf_tnsx.log $D/server_split_${e##*=}.log
done
echo "SPLIT TEST DONE gpu: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,gpu_recovery_action --format=csv,noheader | tr '\n' ';')" >> $L
