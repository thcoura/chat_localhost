#!/usr/bin/env bash
# debug: the dump of opt/split_dump.sh for device 0 and then device 1, files dump_<mode>_dev<d>.bin
Q=$MODELS_DIR/qwen4; P=$Q/prompts/dump
for d in 0 1; do
  DDEV=$d $Q/opt/split_dump.sh
  mv $P/dump_0.bin $P/dump_0_dev$d.bin; mv $P/dump_1.bin $P/dump_1_dev$d.bin
done
echo "SPLIT DUMP2 DONE" >> $Q/results/perf_1m.txt
