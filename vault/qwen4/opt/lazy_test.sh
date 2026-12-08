#!/usr/bin/env bash
# LLAMA_TNS_LAZY_LOGITS=1 (the whole-vocabulary logits stay on the devices unless someone reads them) at 977K, 3 lanes,
# split scoring, NGEN generated tokens: on, then off, same binary. The output must be identical (md5).
Q=$MODELS_DIR/qwen4
SBIN=${SBIN:-$Q/bin_wip_t37_ur} RUNS="l3_s1x" SFX=_lazy1 NGEN=${NGEN:-3000} XE="LLAMA_TNS_LAZY_LOGITS=1" $Q/opt/split977.sh
SBIN=${SBIN:-$Q/bin_wip_t37_ur} RUNS="l3_s1x" SFX=_lazy0 NGEN=${NGEN:-3000} $Q/opt/split977.sh
echo "[$(date +%T)] LAZY TEST DONE" >> $Q/results/pp977.txt
