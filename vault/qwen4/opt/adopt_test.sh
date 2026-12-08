#!/usr/bin/env bash
# GGML_CUDA_GRAPH_ADOPT_MS (a re-captured graph updates the executables of its previous shape in place instead of
# instantiating new ones) at 977K, tensor t13, 3 lanes: on (AMS ms, default 50) and off, same binary. Same output required.
Q=$MODELS_DIR/qwen4
for a in ${AMS:-50 0}; do
  SBIN=${SBIN:-$Q/bin_wip_t38_ur} RUNS="l3_s1x" SFX=_adopt$a XE="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=$a ${XE2:-}" $Q/opt/split977.sh
done
echo "[$(date +%T)] ADOPT TEST DONE" >> $Q/results/pp977.txt
