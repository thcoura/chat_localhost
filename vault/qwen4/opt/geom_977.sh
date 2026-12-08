#!/usr/bin/env bash
# KV_PAD_GEOM 16 (t7 reference) / 4 / 2 on the 977K prefill, per-GPU power and VRAM peak, md5 of 64 tokens
Q=$MODELS_DIR/qwen4; B=$Q/bin_wip_t13
until grep -q "GEOM TEST DONE" $Q/results/perf_1m.txt; do sleep 3; done
until ! pgrep -x llama-server >/dev/null; do sleep 2; done
X="GGML_CUDA_TOP_K_SAMPLE=1 GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 GGML_CUDA_GRAPH_EVICT_MS=1000"
for g in 16 4 2; do
  PNAME=t7_geom$g PBIN=$B NPRED=64 PARGS="-ub 512 --backend-sampling" XENV="$X LLAMA_KV_PAD_GEOM=$g" $Q/opt/pp977.sh
done
echo "[$(date +%T)] GEOM 977 DONE" >> $Q/results/pp977.txt
