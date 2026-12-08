#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Qwen3-32B-AWQ em vLLM nas 2x RTX 5080 (tensor-parallel).
#
# Config validada (2026-07-05):
#   - AWQ 4-bit + KV cache fp8  → única forma do denso 32B caber em 2x16 GB
#   - contexto 64K ESTÁVEL (VRAM ~14.9 GB/GPU = 96%, no limite físico)
#   - YaRN factor 2.0 (32768→65536), casado com --max-model-len
#   - --enforce-eager: libera memória de CUDA graphs pro KV (necessário p/ caber)
#   - gera ~58 tok/s, prefill ~1000 tok/s
#
# LIMITE FÍSICO: 96K/128K NÃO cabem neste modelo aqui. Testado até 89K → OOM
# na alocação final do KV. 64K é o teto estável. Para 128K rápido → use um MoE.
#
# Uso:  bash serve_qwen3_awq.sh          (sobe na porta 8001)
#       curl http://localhost:8001/v1/models
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

MODEL=$MODELS_DIR/Qwen3-32B-AWQ
PORT=8001

exec conda run -n vllm env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  vllm serve "$MODEL" \
    --served-model-name qwen3-32b-awq \
    --tensor-parallel-size 2 \
    --kv-cache-dtype fp8 \
    --enforce-eager \
    --disable-custom-all-reduce \
    --hf-overrides '{"rope_scaling":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":32768}}' \
    --max-model-len 65536 \
    --gpu-memory-utilization 0.90 \
    --max-num-seqs 4 \
    --host 0.0.0.0 --port "$PORT"
