#!/usr/bin/env bash
# power ceiling, second part: combined loads on one GPU (two or three processes of prompts/pwr/pwr at once: FP32 FMA
# in registers together with the memory-bound pass and the int8 dot products), to see whether anything draws more
# than the FMA load alone with the current clocks and the 400 W limit.
Q=$MODELS_DIR/qwen4; O=$Q/results/power_ceiling.txt; P=$Q/prompts/pwr
pgrep -x llama-server >/dev/null && { echo "a server is running, not started" >> $O; exit 1; }
echo "--- power ceiling, combined loads $(date '+%F %T'): limit $(nvidia-smi --query-gpu=power.limit --format=csv,noheader | tr '\n' ' ')" >> $O
for combo in "0 1" "0 2" "0 1 2" "0 0"; do
  for d in 0 1; do
    f=$P/power_c_$(echo $combo | tr -d ' ')_$d.txt; : > $f
    (for i in $(seq 1 ${SECS:-12}); do nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu --format=csv,noheader,nounits | tr '\n' ' ' >> $f; echo >> $f; sleep 1; done) &
    for m in $combo; do $P/pwr $d $m ${SECS:-12} > /dev/null 2>&1 & done
    wait
    awk -v d=$d -v c="$combo" -F'[ ,]+' 'NR>3 {n++; u+=$(1+3*d); w+=$(2+3*d); t=$(3+3*d); if ($(2+3*d) > mx) mx=$(2+3*d)} END {printf "GPU%d modes %-6s at once: util %3.0f%%  mean %3.0f W  peak %3.0f W  temp %d C\n", d, c, u/n, w/n, mx, t}' $f >> $O
  done
done
echo "POWER CEILING2 DONE $(date +%T)" >> $O
