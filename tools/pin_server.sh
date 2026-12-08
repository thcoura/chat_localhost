#!/usr/bin/env bash
# Used by tools/server.sh for the Qwen4 server when QCPU is set (the production setup). Same file as vault/qwen4/opt/pin_server.sh.
# keeps every llama-server split between two logical CPUs: the main thread (the one that feeds the GPUs) alone on
# HEAVY (default 14), every other thread on LIGHT (default 15). Threads created later inherit the affinity of their
# creator, so the placement is reapplied every few seconds. Runs on LIGHT itself. Stop it with: kill <pid>.
HEAVY=${HEAVY:-14}; LIGHT=${LIGHT:-15}
taskset -cp $LIGHT $$ > /dev/null
while true; do
  for p in $(pgrep -x llama-server); do
    for t in /proc/$p/task/*; do
      t=${t##*/}
      if [ "$t" = "$p" ]; then c=$HEAVY; else c=$LIGHT; fi
      [ "$(awk '/Cpus_allowed_list/{print $2}' /proc/$p/task/$t/status 2>/dev/null)" = "$c" ] || taskset -cp $c $t > /dev/null 2>&1
    done
  done
  sleep ${PIN_EVERY:-3}
done
