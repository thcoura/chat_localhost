#!/usr/bin/env bash
# host batch size (-b) at 977K, split scoring: the lanes drain at the end of every decode call (one per batch), which
# shows as a ~20 ms gap on both GPUs every batch in the profile. BRUN: the split977 case (default 2 lanes), BS: sizes.
Q=$MODELS_DIR/qwen4
for b in ${BS:-8192 16384}; do
  SBIN=${SBIN:-$Q/bin_wip_t35_ur} RUNS="${BRUN:-l2_s1x}" SFX=_b$b PA="-ub 512 -b $b --backend-sampling" $Q/opt/split977.sh
done
echo "[$(date +%T)] BATCH SWEEP DONE" >> $Q/results/pp977.txt
