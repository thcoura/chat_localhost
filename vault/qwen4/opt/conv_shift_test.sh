#!/usr/bin/env bash
# PLE conv without im2col and cuBLAS (LLAMA_PLE_CONV_SHIFT=1, build t25): md5 at context 400K, then VRAM at 1M with
# 2 and 3 lanes (with the MTP ubatch at 64), then the 977K prefill with 3 lanes if it fits
Q=$MODELS_DIR/qwen4; D=$Q/results; L=$D/pp977.txt
until grep -q "IM2COL TEST DONE\|variant build failed" $D/perf_1m.txt $D/im2col_test.txt; do sleep 4; done
until grep -q "BUILD EXIT" $D/build_t25.log; do sleep 4; done
grep -q "BUILD EXIT 0" $D/build_t25.log || { echo "CONV SHIFT TEST: build failed" >> $D/perf_1m.txt; exit 1; }
rm -rf $Q/bin_wip_t25 $Q/bin_wip_t25_ur; cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t25
BASE=$Q/bin_wip_t25 $Q/opt/build_mmq_variant.sh ur -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1 > $D/build_mmq_ur_t25.log 2>&1
grep -q "VARIANT ur BUILD DONE" $D/build_mmq_ur_t25.log || { echo "CONV SHIFT TEST: variant build failed" >> $D/perf_1m.txt; exit 1; }
B=$Q/bin_wip_t25_ur
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
C="GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
CD="CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1 CUDA_ENABLE_LIGHTWEIGHT_COREDUMP=1 CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory CUDA_COREDUMP_SHOW_PROGRESS=1 CUDA_COREDUMP_FILE=$Q/prompts/gpucore/gpucore_%p_%t"
echo "--- PLE conv shift (build t25 ur) $(date +%T), ref md5 5438c7a8 / 71cd8bd5" >> $D/perf_1m.txt
echo "# conv shift 1, 2 lanes, -ub 512 ctx 400K load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt
CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U LLAMA_PLE_CONV_SHIFT=1" XARGS="-ub 512" $Q/perf_1m.sh
PBIN=$B PNAME=shift_2lanes XENV="LLAMA_PLE_CONV_SHIFT=1" $Q/opt/vram_probe.sh
PBIN=$B PNAME=shift_mtp64_2lanes XENV="LLAMA_PLE_CONV_SHIFT=1 LLAMA_MTP_N_UBATCH=64" $Q/opt/vram_probe.sh
PBIN=$B PNAME=shift_mtp64_3lanes XENV="LLAMA_PLE_CONV_SHIFT=1 LLAMA_MTP_N_UBATCH=64 LLAMA_SPLIT_LANES=3" $Q/opt/vram_probe.sh
if tail -1 $D/vram_probe.txt | grep -q "shift_mtp64_3lanes: at "; then
  echo "[$(date +%T)] CS lanes3_977 start load $(cut -d' ' -f1 /proc/loadavg)" >> $L
  PNAME=cs_lanes3_977 PBIN=$B NPRED=512 PARGS="-ub 512 --backend-sampling" XENV="$C $U $CD LLAMA_PLE_CONV_SHIFT=1 LLAMA_MTP_N_UBATCH=64 LLAMA_SPLIT_LANES=3" $Q/opt/pp977.sh
  tail -3 $L | grep -q "cs_lanes3_977 FAILED" && echo "[$(date +%T)] CS lanes3_977 failed at $(grep 'progress =' $D/server_pp977_cs_lanes3_977.log | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/') tokens: $(grep -iE 'CUDA error:|in function' $D/server_pp977_cs_lanes3_977.log | tail -2 | sed 's/.*E //; s#/ho[m]e/[^ ]*/##' | tr '\n' ' ' | cut -c1-200)" >> $L
  echo "[$(date +%T)] CS ref2_977 start" >> $L
  PNAME=cs_lanes2_977 PBIN=$B NPRED=512 PARGS="-ub 512 --backend-sampling" XENV="$C $U $CD LLAMA_PLE_CONV_SHIFT=1 LLAMA_MTP_N_UBATCH=64" $Q/opt/pp977.sh
fi
echo "CONV SHIFT TEST DONE" >> $D/perf_1m.txt
