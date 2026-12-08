#!/usr/bin/env bash
# host batch size as a multiple of lanes x ubatch at 977K, tensor t13 (3 lanes, -ub 512). The default -b 4096 is 8
# ubatches: with 3 lanes every batch ends with a round of only 2 lanes (one lane sits out about one ubatch per batch,
# seen in the all-reduce copies per lane stream of the profile). 4608 = 9 ubatches, 6144 = 12, 3072 = 6.
Q=$MODELS_DIR/qwen4
for b in ${BS:-4608 6144}; do
  SBIN=${SBIN:-$Q/bin_wip_t37_ur} RUNS="l3_s1x" SFX=_b$b XE="LLAMA_TNS_LAZY_LOGITS=1" PA="-ub 512 -b $b --backend-sampling" $Q/opt/split977.sh
done
echo "[$(date +%T)] BATCH3 SWEEP DONE" >> $Q/results/pp977.txt
