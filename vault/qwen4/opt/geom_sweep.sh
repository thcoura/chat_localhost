#!/usr/bin/env bash
# geometric padding step of the KV / pool counts (LLAMA_KV_PAD_GEOM=D: the counts change once every n/D tokens) at 977K,
# tensor t13, 3 lanes. Every change re-captures the CUDA graphs of the 3 lanes one after the other (the progress log
# shows one slow 8192-token span per change, ~14 % slower). Smaller D = fewer changes, more masked padding.
Q=$MODELS_DIR/qwen4
for g in ${GS:-8 4}; do
  SBIN=${SBIN:-$Q/bin_wip_t37_ur} RUNS="l3_s1x" SFX=_geom$g XE="LLAMA_TNS_LAZY_LOGITS=1 LLAMA_KV_PAD_GEOM=$g" $Q/opt/split977.sh
done
echo "[$(date +%T)] GEOM SWEEP DONE" >> $Q/results/pp977.txt
