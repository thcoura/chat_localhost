#!/usr/bin/env bash
# share of every split weight per device (-ts a,b) in tensor mode at 977K: the profile shows GPU0 waiting for the data
# of GPU1 more than the reverse. TSS: list of splits; BRUN: the split977 case (default 2 lanes: VRAM margin).
Q=$MODELS_DIR/qwen4
for t in ${TSS:-51,49 49,51}; do
  SBIN=${SBIN:-$Q/bin_wip_t35_ur} RUNS="${BRUN:-l2_s1x}" SFX=_ts${t/,/_} PA="-ub 512 -ts $t --backend-sampling" $Q/opt/split977.sh
done
echo "[$(date +%T)] TS SWEEP DONE" >> $Q/results/pp977.txt
