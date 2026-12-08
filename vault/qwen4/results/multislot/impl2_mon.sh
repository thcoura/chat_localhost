#!/usr/bin/env bash
# event stream for a queue: new lines of the queue output, anomalies (Xid, GPU idle > 60 s with a server up,
# swap growth, queue process gone without its DONE line). usage: impl2_mon.sh QUEUE_OUT QUEUE_PID
OUT=$1; QP=$2; SINCE=$(date '+%Y-%m-%d %H:%M:%S'); n0=0; idle=0; SW0=$(free -m | awk '/Swap/{print $3}')
while true; do
  n=$(wc -l < $OUT)
  [ $n -gt $n0 ] && { sed -n "$((n0+1)),${n}p" $OUT; n0=$n; }
  grep -q "QUEUE.* DONE\|queue stopped\|BUILD.*\(DONE\|FAILED\)" $OUT && exit 0
  x=$(journalctl -k --since "$SINCE" --no-pager 2>/dev/null | grep -c "NVRM: Xid"); [ "$x" -gt 0 ] && { echo "ANOMALY: $x Xid lines"; exit 1; }
  kill -0 $QP 2>/dev/null || { echo "ANOMALY: queue pid $QP gone without DONE line"; tail -3 $OUT; exit 1; }
  if pgrep -x llama-server >/dev/null; then
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | sort -n | tail -1)
    if [ "${u:-0}" -lt 3 ]; then idle=$((idle+20)); else idle=0; fi
    [ $idle -ge 80 ] && { echo "ANOMALY: GPUs idle ${idle}s with a server up: $(nvidia-smi --query-gpu=index,utilization.gpu,power.draw,memory.used --format=csv,noheader | tr '\n' ';')"; idle=0; }
  else idle=0; fi
  sw=$(free -m | awk '/Swap/{print $3}'); [ $((sw - SW0)) -gt 512 ] && { echo "ANOMALY: swap grew to ${sw} MiB"; SW0=$sw; }
  sleep 20
done
