#!/usr/bin/env bash
# N lanes of the split overlap (LLAMA_SPLIT_LANES, build t22, variant ur): md5 and speed with 2, 3 and 4 lanes at
# context 400K (121K / 300K prompts, -ub 512), then the 977K prefill with 3 lanes (VRAM, tok/s, watts per GPU)
Q=$MODELS_DIR/qwen4; D=$Q/results; B=$Q/bin_wip_t22_ur; L=$D/pp977.txt
until grep -q "VARIANT ur BUILD DONE\|FAILED\|NOT REPLACED" $D/build_mmq_ur_t22.log 2>/dev/null; do sleep 3; done
grep -q "VARIANT ur BUILD DONE" $D/build_mmq_ur_t22.log || { echo "LANES TEST: variant build failed" >> $D/perf_1m.txt; exit 1; }
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
C="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
CD="CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory CUDA_COREDUMP_SHOW_PROGRESS=1 CUDA_COREDUMP_FILE=$Q/prompts/gpucore/gpucore_%p_%t"
echo "--- lanes test (build t22 ur) $(date +%T), ref md5 5438c7a8 / 71cd8bd5" >> $D/perf_1m.txt
for n in ${LANES:-2 3 4}; do
  echo "# lanes $n -ub 512 ctx 400K load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt
  CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U LLAMA_SPLIT_LANES=$n" XARGS="-ub 512" $Q/perf_1m.sh
done
echo "LANES 400K DONE" >> $D/perf_1m.txt
for n in ${LANES977:-3}; do
  echo "[$(date +%T)] LT lanes${n}_977 start load $(cut -d' ' -f1 /proc/loadavg)" >> $L
  PNAME=lt_lanes${n}_977 PBIN=$B NPRED=512 PARGS="-ub 512 --backend-sampling" XENV="$C $U $CD LLAMA_SPLIT_LANES=$n" $Q/opt/pp977.sh
  tail -3 $L | grep -q "lt_lanes${n}_977 FAILED" && echo "[$(date +%T)] LT lanes${n}_977 failed: $(grep -iE 'CUDA error:|in function|GGML_ASSERT|Error PC' $D/server_pp977_lt_lanes${n}_977.log | tail -2 | sed 's/.*E //' | tr '\n' ' ' | cut -c1-220)" >> $L
done
echo "[$(date +%T)] LANES TEST DONE" >> $L
