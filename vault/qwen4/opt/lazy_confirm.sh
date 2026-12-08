#!/usr/bin/env bash
# confirmation of LLAMA_TNS_LAZY_LOGITS=1 with the final build at 977K, 3 lanes, split scoring: 3000 generated tokens
# (md5 cc7e71c4) and 512 (md5 1c3d8e64).
Q=$MODELS_DIR/qwen4
SBIN=${SBIN:-$Q/bin_wip_t37_ur} RUNS="l3_s1x" SFX=_lazy3000 NGEN=3000 XE="LLAMA_TNS_LAZY_LOGITS=1" $Q/opt/split977.sh
SBIN=${SBIN:-$Q/bin_wip_t37_ur} RUNS="l3_s1x" SFX=_lazy512 NGEN=512 XE="LLAMA_TNS_LAZY_LOGITS=1" $Q/opt/split977.sh
echo "[$(date +%T)] LAZY CONFIRM DONE" >> $Q/results/pp977.txt
