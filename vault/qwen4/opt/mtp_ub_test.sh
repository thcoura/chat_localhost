#!/usr/bin/env bash
# LLAMA_MTP_N_UBATCH: VRAM freed and generation (speed, md5) at 121K / 300K with context 400K, then VRAM at 1M
Q=$MODELS_DIR/qwen4; D=$Q/results
until grep -q "BUILD EXIT" $D/build_t23.log; do sleep 4; done
grep -q "BUILD EXIT 0" $D/build_t23.log || { echo "MTP UB TEST: build failed" >> $D/perf_1m.txt; exit 1; }
rm -rf $Q/bin_wip_t23 $Q/bin_wip_t23_ur; cp -a $Q/llama-p2p/build/bin $Q/bin_wip_t23
BASE=$Q/bin_wip_t23 $Q/opt/build_mmq_variant.sh ur -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1 > $D/build_mmq_ur_t23.log 2>&1
grep -q "VARIANT ur BUILD DONE" $D/build_mmq_ur_t23.log || { echo "MTP UB TEST: variant build failed" >> $D/perf_1m.txt; exit 1; }
B=$Q/bin_wip_t23_ur
X="LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
echo "--- MTP ubatch (build t23 ur) $(date +%T), ref md5 5438c7a8 / 71cd8bd5" >> $D/perf_1m.txt
for m in 512 64 16; do
  echo "# mtp ubatch $m, 2 lanes, -ub 512 ctx 400K load=$(cut -d' ' -f1 /proc/loadavg)" >> $D/perf_1m.txt
  CTX=400000 CFGS=tnsx PBIN=$B XENV="$X $U LLAMA_MTP_N_UBATCH=$m" XARGS="-ub 512" $Q/perf_1m.sh
done
for m in 64 16; do PBIN=$B PNAME=mtpub$m XENV="LLAMA_MTP_N_UBATCH=$m" $Q/opt/vram_probe.sh; done
for m in 64 16; do PBIN=$B PNAME=mtpub${m}_3lanes XENV="LLAMA_MTP_N_UBATCH=$m LLAMA_SPLIT_LANES=3" $Q/opt/vram_probe.sh; done
echo "MTP UB TEST DONE" >> $D/perf_1m.txt
