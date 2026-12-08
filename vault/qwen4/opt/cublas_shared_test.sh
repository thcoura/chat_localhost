#!/usr/bin/env bash
# Shared cuBLAS handle (GGML_CUDA_CUBLAS_SHARED=1, build t27): md5 at context 400K, VRAM at 1M with 2 and 3 lanes
# (with the 8 MiB workspace and the MTP ubatch at 64), then the 977K prefill with 3 lanes if they fit.
Q=$MODELS_DIR/qwen4; D=$Q/results; L=$D/pp977.txt
until grep -q "BUILD EXIT" $D/build_t27.log; do sleep 5; done
grep -q "BUILD EXIT 0" $D/build_t27.log || { echo "CUBLAS SHARED TEST: build failed" >> $D/perf_1m.txt; exit 1; }
# stop the soak queue between runs
for p in $(ps -eo pid,args | grep -E "bash opt/goal_mq2.sh|opt/pp977.sh|qwen4/perf_1m.sh" | grep -v grep | awk '{print $1}'); do kill $p; done
SP=$(pgrep -x llama-server); [ -n "$SP" ] && kill -INT $SP; for i in $(seq 1 40); do pgrep -x llama-server >/dev/null || break; sleep 1; done
echo "[$(date +%T)] GMQ2 stopped by the cuBLAS test: $(cat $D/goal_soak.txt 2>/dev/null | cut -d: -f4-)" >> $L
rm -rf $Q/bin_wip_t27 $Q/bin_wip_t27_ur; cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t27
BASE=$Q/bin_wip_t27 $Q/opt/build_mmq_variant.sh ur -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1 > $D/build_mmq_ur_t27.log 2>&1
grep -q "VARIANT ur BUILD DONE" $D/build_mmq_ur_t27.log || { echo "CUBLAS SHARED TEST: variant build failed" >> $D/perf_1m.txt; exit 1; }
B=$Q/bin_wip_t27_ur
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
C="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
CD="CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory CUDA_COREDUMP_SHOW_PROGRESS=1 CUDA_COREDUMP_FILE=$Q/prompts/gpucore/gpucore_%p_%t"
S1="GGML_CUDA_CUBLAS_SHARED=1"; S2="GGML_CUDA_CUBLAS_SHARED=1 GGML_CUDA_CUBLAS_WORKSPACE_MB=8 LLAMA_MTP_N_UBATCH=64"
echo "--- shared cuBLAS handle (build t27 ur) $(date +%T), ref md5 5438c7a8 / 71cd8bd5" >> $D/perf_1m.txt
for e in "$S1" "$S2" "$S2 LLAMA_SPLIT_LANES=3"; do
  echo "# cublas: $e, -ub 512 ctx 400K load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt
  CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U $e" XARGS="-ub 512" $Q/perf_1m.sh
done
PBIN=$B PNAME=t27_base $Q/opt/vram_probe.sh
PBIN=$B PNAME=t27_shared XENV="$S1" $Q/opt/vram_probe.sh
PBIN=$B PNAME=t27_shared_ws8_mtp64 XENV="$S2" $Q/opt/vram_probe.sh
PBIN=$B PNAME=t27_shared_ws8_mtp64_3lanes XENV="$S2 LLAMA_SPLIT_LANES=3" $Q/opt/vram_probe.sh
if tail -1 $D/vram_probe.txt | grep -q "3lanes: at "; then
  echo "[$(date +%T)] CB lanes3_977 start load $(cut -d' ' -f1 /proc/loadavg)" >> $L
  PNAME=cb_lanes3_977 PBIN=$B NPRED=512 PARGS="-ub 512 --backend-sampling" XENV="$C $U $CD $S2 LLAMA_SPLIT_LANES=3" $Q/opt/pp977.sh
  tail -3 $L | grep -q "cb_lanes3_977 FAILED" && echo "[$(date +%T)] CB lanes3_977 failed at $(grep 'progress =' $D/server_pp977_cb_lanes3_977.log | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/') tokens, VRAM $(tail -1 $D/gpu_mon_pp977_cb_lanes3_977.log | awk '{print $3,$4}'): $(grep -iE 'CUDA error:|in function' $D/server_pp977_cb_lanes3_977.log | tail -2 | sed 's/.*E //; s#/ho[m]e/[^ ]*/##' | tr '\n' ' ' | cut -c1-200)" >> $L
  PNAME=cb_lanes2_977 PBIN=$B NPRED=512 PARGS="-ub 512 --backend-sampling" XENV="$C $U $CD $S2" $Q/opt/pp977.sh
fi
echo "CUBLAS SHARED TEST DONE" >> $D/perf_1m.txt
(GBIN=$Q/bin_wip_t24_ur MAXSOAK=40 nohup $Q/opt/goal_mq2.sh > $D/goal_mq2.out 2>&1 &)
