#!/usr/bin/env bash
# snapshot_state.sh <outfile>: record everything that can change a llama.cpp measurement on this box.
out=$1
{
  echo "### date: $(date -Is)  uptime: $(uptime -p)"
  echo "### kernel: $(uname -r)"
  echo "### driver: $(head -1 /proc/driver/nvidia/version)"
  echo "### nvidia RegistryDwords: $(grep RegistryDwords: /proc/driver/nvidia/params)"
  echo "### nvidia_uvm uvm_perf_thrashing_enable: $(cat /sys/module/nvidia_uvm/parameters/uvm_perf_thrashing_enable 2>/dev/null)"
  echo "### /etc/modprobe.d/nvidia-p2p.conf present: $([ -f /etc/modprobe.d/nvidia-p2p.conf ] && echo yes || echo no)"
  echo "### p2p topo (read):"; nvidia-smi topo -p2p r | sed -n 2,3p
  echo "### GPU state:"
  nvidia-smi --query-gpu=index,pstate,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,clocks.max.sm,clocks.max.mem,utilization.gpu,memory.used,fan.speed,pcie.link.gen.current,pcie.link.width.current --format=csv
  echo "### clock offsets / locks (power.py gpu --status, filtered):"
  python3 $TOOLS_DIR/power.py gpu --status 2>/dev/null | grep -iE 'offset|lock|limit' | head -12
  echo "### GPU compute processes:"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  echo "### CPU governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)  loadavg: $(cat /proc/loadavg)"
  echo "### cooling guard pid: $(cat /tmp/power_cooling_guard.pid 2>/dev/null)"
  echo "### llama.cpp: $(git -C $LLAMA_UPSTREAM_DIR log -1 --format='%h %cd') dirty=$(git -C $LLAMA_UPSTREAM_DIR status --short | grep -v '^??' | wc -l)"
  echo "### NCCL lib: $(ls -l /usr/lib/x86_64-linux-gnu/libnccl.so* 2>/dev/null | awk '{print $NF}' | tr '\n' ' ')"
  echo "### CUDA: $(/usr/local/cuda/bin/nvcc --version | tail -1)"
} > "$out" 2>&1
