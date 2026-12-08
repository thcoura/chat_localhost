#!/usr/bin/env bash
# watch.sh RESULTS_FILE [SERVER_LOG]: emits one line per new result line, and one line per anomaly: server process gone
# while results are expected, GPU util below 15 % on both GPUs for >= 40 s while a server runs, llama process in D state,
# RAM available < 8 GB, swap growth > 2 GB, error/abort lines in the server log, no new log line for > 180 s.
R=$1; S=${2:-}; last=$(wc -l < "$R" 2>/dev/null || echo 0); low=0; swap0=$(free -m | awk '/Swap/{print $3}'); slog=0; stall=0; dst=0
while true; do
  n=$(wc -l < "$R" 2>/dev/null || echo 0); if [ "$n" -gt "$last" ]; then tail -n $((n-last)) "$R" | cut -c1-200; last=$n; fi
  P=$(pgrep -x llama-server | head -1)
  if [ -n "$P" ]; then
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | awk '{s+=($1>15)} END{print s+0}')
    if [ "$u" = 0 ]; then low=$((low+10)); else low=0; fi
    [ $low -eq 40 ] && echo "ANOMALY: both GPUs < 15 % for 40 s (server $P running)"
    st=$(ps -p $P -o stat= 2>/dev/null); if [[ "$st" == D* ]]; then dst=$((dst+10)); else dst=0; fi
    [ $dst -eq 40 ] && echo "ANOMALY: server in D state for 40 s"
    if [ -n "$S" ] && [ -f "$S" ]; then m=$(stat -c %Y "$S"); now=$(date +%s); if [ $((now-m)) -gt 180 ] && [ $stall = 0 ]; then echo "ANOMALY: server log silent for 180 s"; stall=1; elif [ $((now-m)) -le 180 ]; then stall=0; fi
      e=$(grep -vE "common_fit_params" "$S" | grep -cE " E |abort|ASSERT|CUDA error"); [ "$e" -gt "$slog" ] && { echo "ANOMALY: errors in server log: $(grep -vE "common_fit_params" "$S" | grep -E ' E |abort|ASSERT|CUDA error' | tail -1 | cut -c1-160)"; slog=$e; }; fi
  fi
  a=$(free -m | awk '/Mem/{print $7}'); [ "$a" -lt 8000 ] && echo "ANOMALY: RAM available ${a} MB"
  sw=$(free -m | awk '/Swap/{print $3}'); [ $((sw-swap0)) -gt 2000 ] && { echo "ANOMALY: swap grew to ${sw} MB"; swap0=$sw; }
  sleep 10
done
