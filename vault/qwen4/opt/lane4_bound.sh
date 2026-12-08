#!/usr/bin/env bash
# what would a 4th lane give at 977K? It does not fit next to the MTP context, so both runs go without MTP (NMX=0,
# ~400 MiB less per GPU): 3 lanes against 4 lanes, split scoring. Prefill speed only (generation has no drafts here).
Q=$MODELS_DIR/qwen4
SBIN=${SBIN:-$Q/bin_wip_t35_ur} RUNS="l3_s1x" SFX=_l4nomtp NMX=0 XE="LLAMA_SPLIT_LANES=4" $Q/opt/split977.sh
SBIN=${SBIN:-$Q/bin_wip_t35_ur} RUNS="l3_s1x" SFX=_l3nomtp NMX=0 $Q/opt/split977.sh
echo "[$(date +%T)] LANE4 BOUND DONE" >> $Q/results/pp977.txt
