#!/usr/bin/env bash
# switch_driver.sh stock|p2p : reload the NVIDIA driver in the requested state and verify it.
#   stock : /etc/modprobe.d/nvidia-p2p.conf moved aside (driver + nvidia_uvm defaults)
#   p2p   : the saved config (rtx-p2p keys + uvm_perf_thrashing_enable=0) installed again
# Uses config/reload.sh (refuses if a foreign process holds the GPU; restores persistenced, pnow GPU profile, cooling guard).
set -u
W=$MODELS_DIR/p2p_dual_rtx5080
CONF=/etc/modprobe.d/nvidia-p2p.conf
SAVED=$W/config/nvidia-p2p.conf
# refuse BEFORE touching /etc if a foreign process holds the GPU (reload.sh would refuse anyway)
GP=$(cat /tmp/power_cooling_guard.pid 2>/dev/null)
OTHERS=$(sudo fuser /dev/nvidia* 2>/dev/null | tr -s ' ' '\n' | grep -E '^[0-9]+$' | sort -u | while read p; do c=$(cat /proc/$p/comm); [ "$p" = "$GP" ] || [ "$c" = nvidia-persiste ] || echo "$p:$c"; done)
[ -n "$OTHERS" ] && { echo "ERRO: GPU em uso por: $OTHERS (nada foi alterado)"; exit 1; }
case ${1:-} in
  stock) [ -f $CONF ] && sudo mv $CONF $W/config/etc_moved_aside_nvidia-p2p.conf ;;
  p2p)   sudo install -m 0644 $SAVED $CONF ;;
  *) echo "usage: $0 stock|p2p"; exit 2 ;;
esac
sudo $W/config/reload.sh 2>&1 | grep -E 'ERRO|TOTAL|started' ; rc=${PIPESTATUS[0]}
echo "reload rc=$rc"
echo "RegistryDwords: $(grep RegistryDwords: /proc/driver/nvidia/params)"
echo "uvm_perf_thrashing_enable=$(cat /sys/module/nvidia_uvm/parameters/uvm_perf_thrashing_enable)"
echo "topo p2p r: $(nvidia-smi topo -p2p r | sed -n 2p)"
$W/cuda_tests/p2p 2>&1 | sed -n 4p
