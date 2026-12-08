#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENTAL (2026-12-03): Qwen3.8-27B com o llama.cpp otimizado de
# v14 (2026-12-04 16:25): slots ociosos ficam no KV (--no-cache-idle-slots); quando o KV enche, o servidor salva o slot
#   ocioso no cache em RAM antes de apagá-lo e libera slots até a restauração caber (patch no servidor).
#   4 agentes 121K: rodada 22 s (v13) -> 12 s; agente apagado volta em 4,7 s (sem o patch 50,4 s, reprocesso).
# v13 (2026-12-04 15:25): rascunho MTP processa só os últimos 512 tokens de cada lote de prompt (LLAMA_MTP_PROMPT_WINDOW=512).
#   Prefill frio 121K/307K 2721/1486 -> 2861/1571, turnos 5K +5,3 %, md5 temp 0 idênticos, geração igual ou maior.
# v12 (2026-12-04 14:45): GET_N corrigido (linhas do KV voltam a ser cópia 2D; na v11 o cache de prompt levava ~38 s
#   por slot de 121K), + SET_N (restauração em lote), --cache-ram 32768 (8 GB padrão descartava sessões).
#   4 agentes simultâneos a 121K, rodada de turnos de 5K: v11 171-186 s -> v12 21,6-22,5 s (layer padrão 19-84 s).
# v11 (2026-12-04 13:55): + checkpoint de contexto lido em lote (GGML_META_GET_N=1). Turnos de 5K 121K/307K
#   +2,6 % / +1,5 % (1643->1683, 1017->1034 tok/s), md5 idênticos, frio igual. Binários bin_v11. Backup .pre_v11.
# v10 (2026-12-04 11:00): + eventos no meta backend (GGML_META_EVENTS=1, LLAMA_MTP_DEVICE_WAIT=1), GDN chunked no shard
#   (GGML_CUDA_GDN_MMA_RELAX=1), -b 8192. Prefill frio 121K/307K/637K 2721/1486/825 tok/s (layer 2502/1311/727),
#   turno de 5K a 637K 596-603 tok/s (layer 484-490). QA de estresse 637K: 25/25 corretas, 0 fatos inventados
#   (longctx/stress/out/avaliacao_v10.md). Binários bin_v10, diff p2p_ar_v10_events_gdn_fa_opts.diff. Backup .pre_v10.
# v8 (2026-12-03 23:15): + GGML_CUDA_FATTN_GQA_NCOLS2=2 (FA sem padding de GQA 6->8). Prefill tensor+MTP3 121K/307K 2270->2446 / 1469->1687 tok/s,
#   KLD c32768/c131072 igual dentro do erro (results_g2/kl_progress.txt). Binários bin_v8, diff p2p_ar_v8_gqa2.diff.
# p2p_dual_rtx5080/llama_p2p_ar (binários congelados em bin_v7, diff p2p_ar_v7_posmask_lanes.diff).
#   -sm tensor + all-reduce P2P Q8 + FA MMA fused + MTP3 (cabeça nextn do GGUF)
#   + máscara posicional no FA + overlap entre ubatches (lanes).
# Medido a 121K/307K/637K: geração 117/99/72 tok/s (perfil np4: 45/33/22);
#   turno de agente (5K lidos + 256 gerados) 8,5 s / 14,1 s a 307K/637K (np4: 14,2 / 23,4).
# Mesmos 675840 de contexto, 4 slots, KV q4_0 unificado, YaRN, template e porta do np4.
# Voltar ao estável: QWEN38_PROFILE=np4 lclaude
# Detalhes: p2p_dual_rtx5080/decode_longctx/HIPOTESES.md (Resultado 7).
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

BIN=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v14
MODEL=${MODEL:-$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)}
CTX=${CTX:-675840}
PORT=${PORT:-8080}
NATIVE=262144
SCALE=$(python3 -c "print(round($CTX/$NATIVE, 4))")

export LD_LIBRARY_PATH=$BIN
export GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216
export GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000
export LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1 GGML_CUDA_FATTN_GQA_NCOLS2=2
export GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512

echo "EXPERIMENTAL v14 ctx=$CTX tensor+MTP3+posmask+lanes model=$MODEL"

exec "$BIN/llama-server" \
  -m "$MODEL" \
  --alias qwen3.8-27b \
  --jinja \
  --chat-template-file $MODELS_DIR/qwen38_template.jinja \
  -c "$CTX" \
  -np 4 --kv-unified \
  -ngl 999 \
  -sm tensor \
  -fa on \
  -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0 \
  -b 8192 \
  --cache-ram 32768 --no-cache-idle-slots \
  --rope-scaling yarn --rope-scale "$SCALE" --yarn-orig-ctx "$NATIVE" \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
  --host 0.0.0.0 --port "$PORT" \
  "$@"
