#!/usr/bin/env bash
# what do dense loads draw on one GPU with the current clocks and power limit? prompts/pwr/pwr (mode 0: FP32 FMA in
# registers on every SM, 1: memory-bound saxpy over 4 GiB, 2: int8 dot products over 1 GiB), each on each GPU for SECS
# seconds, with 1 Hz power and utilization. To compare with the ~350 W per GPU of the 977K prefill at 96 % busy time.
Q=$MODELS_DIR/qwen4; O=$Q/results/power_ceiling.txt; P=$Q/prompts/pwr
pgrep -x llama-server >/dev/null && { echo "a server is running, not started" >> $O; exit 1; }
echo "--- power ceiling $(date '+%F %T'): limit $(nvidia-smi --query-gpu=power.limit --format=csv,noheader | tr '\n' ' ')" >> $O
for m in 0 1 2; do
  for d in 0 1; do
    : > $P/power_${m}_$d.txt
    (for i in $(seq 1 ${SECS:-12}); do nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits | tr '\n' ' ' >> $P/power_${m}_$d.txt; echo >> $P/power_${m}_$d.txt; sleep 1; done) &
    r=$($P/pwr $d $m ${SECS:-12} 2>&1 | tail -1)
    wait
    awk -v d=$d -v m=$m -v r="$r" -F'[ ,]+' 'NR>3 {n++; u+=$(1+2*d); w+=$(2+2*d); if ($(2+2*d) > mx) mx=$(2+2*d)} END {split("FP32 FMA in registers,memory-bound saxpy,int8 dot products", nm, ","); printf "GPU%d %-24s util %3.0f%%  mean %3.0f W  peak %3.0f W   (%s)\n", d, nm[m+1], u/n, w/n, mx, r}' $P/power_${m}_$d.txt >> $O
  done
done
echo "POWER CEILING DONE $(date +%T)" >> $O
