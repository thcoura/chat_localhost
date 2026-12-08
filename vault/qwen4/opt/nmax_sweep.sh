#!/usr/bin/env bash
# draft tokens per step (MTP n-max) in tensor mode at 977K, 3 lanes, split scoring, NGEN generated tokens: in tensor
# mode a generation step is a long chain of small kernels whose cost barely depends on the batch, so a 2nd/3rd draft
# token may pay here although it did not in layer mode (32K). Output must stay identical (drafts are verified).
Q=$MODELS_DIR/qwen4
for n in ${NMS:-2 3 1}; do
  SBIN=${SBIN:-$Q/bin_wip_t35_ur} RUNS="l3_s1x" SFX=_n$n NMX=$n NGEN=${NGEN:-3000} $Q/opt/split977.sh
done
echo "[$(date +%T)] NMAX SWEEP DONE" >> $Q/results/pp977.txt
