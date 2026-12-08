#!/usr/bin/env bash
# Busca binária do contexto máximo do perfil np4 (passos de 4096 tokens).
# Critério: sobe + stress_np.py passa + servidor vivo depois.
set -u
cd $MODELS_DIR
LO=${LO:-655360}    # passa (medido)
HI=${HI:-679936}    # falha (medido: OOM no decode em lote)
STEP=4096

try() {
  local ctx=$1 log=tests/bisect_np4_$1.log
  pkill -x llama-server; sleep 4
  (CTX=$ctx ./serve_qwen38_np4.sh -v > "$log" 2>&1 &)
  for i in $(seq 1 240); do grep -qE 'listening on|exiting|CUDA error' "$log" && break; sleep 1; done
  grep -q 'listening on' "$log" || { echo "ctx=$ctx LOAD_FAIL"; return 1; }
  local mem; mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' '/')
  if timeout 1200 python3 tests/stress_np.py > "$log.stress" 2>&1 && pgrep -x llama-server >/dev/null; then
    echo "ctx=$ctx PASS mem_load=$mem peak=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' '/')"
    return 0
  fi
  echo "ctx=$ctx RUN_FAIL ($(grep -m1 -oE 'CUDA error: .*|in function [a-z_]+' "$log" | tr '\n' ' '))"
  return 1
}

try $LO || { echo "LO=$LO falhou no stress: baixar LO"; exit 1; }
while (( HI - LO > STEP )); do
  MID=$(( (LO + HI) / 2 / STEP * STEP ))
  (( MID <= LO )) && MID=$(( LO + STEP ))
  if try $MID; then LO=$MID; else HI=$MID; fi
done
echo "MAX=$LO (falha em $HI)"
