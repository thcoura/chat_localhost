#!/usr/bin/env bash
# serve_qwen4.sh (2026-12-04): Qwen4-35B-A3B UD-Q3_K_XL, upstream llama.cpp v1.1.1, layer split, 1M native context.
# PLE n-gram embedding (per_layer_token_embd, 11.5 GB) on the CPU as the model cards recommend. MTP head from the GGUF.
set -euo pipefail
BIN=${BIN:-$MODELS_DIR/qwen4/llama-upstream/build/bin}
MODEL=${MODEL:-$MODELS_DIR/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf}
CTX=${CTX:-1048576}; PORT=${PORT:-8081}; NP=${NP:-4}; SM=${SM:-layer}; KV=${KV:-q4_0}; NMAX=${NMAX:-3}
OTA=(-ot per_layer_token_embd=CPU); [ "${NOOT:-0}" = 1 ] && OTA=()
SPEC=(--spec-type draft-mtp --spec-draft-n-max $NMAX -ctkd $KV -ctvd $KV); [ "$NMAX" = 0 ] && SPEC=()
export LD_LIBRARY_PATH=$BIN
# QCPU: logical CPUs the server may use (user order 2026-12-06: the heavy thread on CPU 14, the light ones on its
# cache sibling 15, the other CPUs belong to other work). qwen4/opt/pin_server.sh keeps the main thread alone on 14
# and the others on 15. QCPU= (empty) removes the pinning.
QCPU=${QCPU-14,15}
exec ${QCPU:+taskset -c $QCPU} "$BIN/llama-server" -m "$MODEL" --alias qwen4-35b-a3b --jinja -c "$CTX" -np "$NP" --kv-unified ${NGL:+-ngl $NGL} \
  -sm "$SM" -fa on -ctk "$KV" -ctv "$KV" "${OTA[@]}" "${SPEC[@]}" \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 127.0.0.1 --port "$PORT" "$@"
