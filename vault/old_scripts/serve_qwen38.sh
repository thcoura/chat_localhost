#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Qwen3.8-27B (UD-Q3_K_XL GGUF) em llama.cpp nas 2x RTX 5080, para Claude Code.
#
# Contexto longo: KV q4_0 (18.4 KB/token: só 16 das 64 camadas têm KV)
#   + YaRN estático com fator = CTX / 262144 (nativo 262144).
# Experimento: começar ~840K e subir até achar o teto real de VRAM.
#
# Teto medido (2026-11-27): 698368 tokens com -ub 512. Por GPU: ~14.1 KiB/token
#   (KV q4_0 9.0 + compute 5.1), budget 15632 MiB livres; 698K deixa ~75 MiB de folga (ok com 1 slot).
#   Split balanceado: -ts 33,31 + blk.34 e FFN de 35/37 na GPU0 (lm_head fica na GPU1).
#   Needle 630K: OK, prefill 1020 tok/s, decode 14 tok/s cheio / 63 tok/s vazio.
#
# Uso:  bash serve_qwen38.sh                  (porta 8080; CTX=... para menos)
# Template: qwen38_template.jinja = original com system no meio da conversa aceito
#   (o original lança "System message must be at the beginning" e o Claude Code
#   manda saída de hooks como system no meio; sem o patch: HTTP 500 em loop).
# Claude Code:
#   ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_AUTH_TOKEN=x \
#   ANTHROPIC_MODEL=qwen3.8-27b ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3.8-27b claude
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

LLAMA=$LLAMA_UPSTREAM_DIR/build/bin/llama-server
MODEL=${MODEL:-$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)}
CTX=${CTX:-698368}            # 682K: teto medido com split balanceado (714K = OOM)
KV=${KV:-q4_0}
PORT=${PORT:-8080}
NP=${NP:-1}                   # slots paralelos
NATIVE=262144

if (( CTX > NATIVE )); then
  SCALE=$(python3 -c "print(round($CTX/$NATIVE, 4))")
  ROPE=(--rope-scaling yarn --rope-scale "$SCALE" --yarn-orig-ctx "$NATIVE")
else
  ROPE=()
fi

echo "ctx=$CTX kv=$KV rope=${ROPE[*]:-none} model=$MODEL"

exec "$LLAMA" \
  -m "$MODEL" \
  --alias qwen3.8-27b \
  --jinja \
  --chat-template-file $MODELS_DIR/qwen38_template.jinja \
  -c "$CTX" \
  -np "$NP" \
  -ngl 999 \
  --split-mode layer \
  -ts 33,31 \
  -ot 'blk\.34\.=CUDA0,blk\.(35|37)\.ffn_.*=CUDA0' \
  -fa on \
  -ctk "$KV" -ctv "$KV" \
  "${ROPE[@]}" \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --host 0.0.0.0 --port "$PORT" \
  "$@"
