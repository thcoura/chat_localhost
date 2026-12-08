#!/usr/bin/env bash
# build t29 (bounded spin in the all-reduce kernel, GGML_CUDA_AR_SPIN_MAX; internal top-k split ops): output check at
# context 400K against t27 (md5 5438c7a8 / 71cd8bd5), then one forced timeout (spin bound of 1 poll) to see the fault
# path: clean process exit, core dump, GPU usable afterwards. Then the queue of clean measurements on the new build.
Q=$MODELS_DIR/qwen4; D=$Q/results; L=$D/perf_1m.txt
rm -rf $Q/bin_wip_t29 $Q/bin_wip_t29_ur; cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t29
BASE=$Q/bin_wip_t29 $Q/opt/build_mmq_variant.sh ur -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1 > $D/build_mmq_ur_t29.log 2>&1
grep -q "VARIANT ur BUILD DONE" $D/build_mmq_ur_t29.log || { echo "ARSPIN TEST: variant build failed" >> $L; exit 1; }
B=$Q/bin_wip_t29_ur
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
S="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64"
CD="CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory CUDA_COREDUMP_FILE=$Q/prompts/gpucore/gpucore_%p_%t"
echo "--- all-reduce spin bound (build t29 ur) $(date +%T) after the GPU0 reset, t27 md5 5438c7a8 / 71cd8bd5" >> $L
echo "# arspin: default bound, 2 lanes, -ub 512 ctx 400K load=$(cut -d' ' -f1 /proc/loadavg)" >> $L
CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U $S" XARGS="-ub 512" $Q/perf_1m.sh
echo "# arspin: forced timeout (GGML_CUDA_AR_SPIN_MAX=1), 2 lanes, -ub 512 ctx 400K" >> $L
x0=$(journalctl -k --since "-1 min" --no-pager 2>/dev/null | grep -c "Xid")
CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U $S $CD GGML_CUDA_AR_SPIN_MAX=1" XARGS="-ub 512" $Q/perf_1m.sh
sleep 5
echo "ARSPIN forced: server log: $(grep -m1 -o 'CUDA error:.*' $D/server_perf_tnsx.log | cut -c1-80) | xid: $(journalctl -k --since '-3 min' --no-pager 2>/dev/null | grep -o 'Xid ([^)]*): [0-9]*' | sort | uniq -c | tr '\n' ';') | dump: $(ls -t $Q/prompts/gpucore/ | head -1) | gpu: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,gpu_recovery_action --format=csv,noheader | tr '\n' ';')" >> $L
echo "# arspin: default bound again after the forced fault, 2 lanes, -ub 512 ctx 400K" >> $L
CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U $S" XARGS="-ub 512" $Q/perf_1m.sh
echo "ARSPIN TEST DONE gpu: $(nvidia-smi --query-gpu=utilization.gpu,memory.used,gpu_recovery_action --format=csv,noheader | tr '\n' ';')" >> $L
