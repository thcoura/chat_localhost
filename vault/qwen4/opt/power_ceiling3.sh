#!/usr/bin/env bash
# power ceiling, third part: other register-only loads (3: FP32 FMA mixed with integer multiply, shift and popcount,
# 4: FP64 FMA, 5: FP32 FMA with 4x the blocks and 1024 threads per block), one process per GPU, 100 % utilization.
Q=$MODELS_DIR/qwen4; O=$Q/results/power_ceiling.txt; P=$Q/prompts/pwr
pgrep -x llama-server >/dev/null && { echo "a server is running, not started" >> $O; exit 1; }
echo "--- power ceiling, other register-only loads $(date '+%F %T')" >> $O
for m in 3 4 5 0; do
  for d in 0 1; do
    f=$P/power_r_${m}_$d.txt; : > $f
    (for i in $(seq 1 ${SECS:-12}); do nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader,nounits | tr '\n' ' ' >> $f; echo >> $f; sleep 1; done) &
    r=$($P/pwr $d $m ${SECS:-12} 2>&1 | tail -1)
    wait
    awk -v d=$d -v m=$m -v r="$r" -F'[ ,]+' 'NR>3 {n++; u+=$(1+2*d); w+=$(2+2*d); if ($(2+2*d) > mx) mx=$(2+2*d)} END {split("FP32 FMA,saxpy,int8 dot,FP32 FMA + integer ops,FP64 FMA,FP32 FMA x4 blocks x1024 threads", nm, ","); printf "GPU%d %-36s util %3.0f%%  mean %3.0f W  peak %3.0f W   (%s)\n", d, nm[m+1], u/n, w/n, mx, r}' $f >> $O
  done
done
echo "POWER CEILING3 DONE $(date +%T)" >> $O
