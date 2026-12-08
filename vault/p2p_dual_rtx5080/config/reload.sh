#!/usr/bin/env bash
# Reload nvidia with /etc/modprobe.d/nvidia-p2p.conf, preserving cooling guard + persistenced.
# Refuses to start if any process other than persistenced/guard holds /dev/nvidia*.
set -u
PY=python3
GP=$(cat /tmp/power_cooling_guard.pid 2>/dev/null)
OTHERS=$(fuser /dev/nvidia* 2>/dev/null | tr -s ' ' '\n' | grep -E '^[0-9]+$' | sort -u | while read p; do c=$(cat /proc/$p/comm); [ "$p" = "$GP" ] || [ "$c" = nvidia-persiste ] || echo "$p:$c"; done)
[ -n "$OTHERS" ] && { echo "ERRO: GPU em uso por: $OTHERS (nada foi parado)"; exit 1; }
restore() { systemctl start nvidia-persistenced; $PY $TOOLS_DIR/power.py gpu --apply | grep -iE "fail|error|oc|lock" | head -8; cd $TOOLS_DIR && $PY -c "import power; print(power.cooling_guard_start(5.0))"; }
trap restore EXIT
[ -n "$GP" ] && kill -TERM "$GP" 2>/dev/null && rm -f /tmp/power_cooling_guard.pid && echo "guard $GP stopped"
systemctl stop nvidia-persistenced; sleep 1
for m in nvidia_uvm nvidia_drm nvidia_modeset nvidia; do lsmod | awk '{print $1}' | grep -qx $m && { rmmod $m || { echo "ERRO rmmod $m"; exit 1; }; }; done
modprobe nvidia && modprobe nvidia_uvm
grep -iE 'RegistryDwords:' /proc/driver/nvidia/params
