#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Qwen4-35B-A3B UD-Q3_K_XL, CANDIDATA A PRODUÇÃO PARA VÁRIOS AGENTES. NÃO é a produção: a produção continua sendo
# serve_qwen4_exp.sh (t18). Este script é o mesmo t18 com os binários qwen4/bin_q4_m71 (fork 478d44122, cópia de
# bin_wip_t71_ur) e as chaves novas de vários agentes ligadas. Preparado em 2026-12-08 com o usuário ausente.
# Medido em 07-08/12 (qwen4/RESULTADOS_QWEN4.md, qwen4/opt/multislot/):
#   - um pedido sozinho a 977K: igual ao t18 (prefill 9081 tok/s, geração 262,6 tok/s, md5 cc7e71c4).
#   - 4 agentes gerando com contexto cheio (~977K somados): 395-405 -> 592 tok/s. Placas 67-73 % ~170 W -> 93 % 206 W
#     e 93 % 189 W.
#   - 3 agentes gerando e um 4º chegando com 227K de prompt: quem gera 5,8 -> 26,7 tok/s, prefill de quem chega
#     6022 -> 7098 tok/s, placas 95-96 % 319 W e 99 % 301 W. Com 4 chegando juntos o prefill agregado vai de 6741
#     para 8436 tok/s.
#   - corrige o defeito das chaves compactas com vários agentes que o t18 tem (grupo vivo pontuado com chave de
#     preenchimento, commit 24a970a77).
#   - conteúdo de outra conversa não chega a um slot: texto e logprobs idênticos bit a bit em contexto curto e com
#     200K por conversa, temperatura 0 e 0,8. QA com 4 agentes gerando juntos: 10 de 10.
# O que muda de comportamento em relação ao t18:
#   - com vários agentes o texto de parte dos pedidos difere do t18 mesmo com temperatura 0 (composição dos lotes e a
#     correção acima). Um pedido sozinho dá a mesma saída.
#   - GENPROMPTUB (padrão 1): quantos pedaços de 512 tokens de prompt entram por volta enquanto há agente gerando.
#     1 favorece quem está gerando (27 tok/s durante o prefill de outro) e é o único valor medido com este binário.
#     Valores maiores favorecem o prefill de quem chega. GENPROMPTUB=0 volta ao comportamento antigo.
#   - CTXGUARD (padrão 1): recusa com HTTP 400 o pedido que não cabe no que sobra do contexto compartilhado e, num
#     estouro, encerra só um slot. Sem isso um estouro derruba todos os agentes e apaga o cache de todos. Pode
#     recusar pedido com max_tokens muito grande quando o contexto está quase cheio. CTXGUARD=0 desliga.
# Ressalvas do t18 continuam valendo (ver o cabeçalho de serve_qwen4_exp.sh): queda rara do kernel Q8_0 com -ub 512 e
# o travamento único da GPU0, causas não apuradas.
# 08/12 12:15: CANDIDATA m85 = produção m75 + pacote de host (bin_q4_m85, fork 0c5f04fad): entradas do grafo num
# pacote só, sincronizações ociosas puladas, dica de página da tabela por camada pulada em lote pequeno, espera por
# evento antes do catch-up. Threads de CPU no padrão (8): a thread única rendia 0,2 % sem orçamento de raciocínio e
# custava 14 % com ele, saiu. 4 agentes gerando com contexto cheio 605,8 -> 618,9 tok/s, placas 97 % 214 W e 97 %
# 194 W, saída idêntica nos testes de md5. O AIME das 10:46 foi com a thread única (165 de 180, sem erro, mas 3,6 %
# mais lento por slot que o m75). AIME repetido com 8 threads (12:14-13:12): 165 de 180 (m75: 166), nenhum erro de
# pedido, nenhum pedido refeito, nenhum aborto, 127,4 tok/s por slot (m75: 128,8, dentro da variação entre corridas).
# Nesse regime (contexto curto, orçamento de raciocínio) a candidata empata com o m75. O ganho é no contexto cheio.
# Promoção só com ordem do usuário.
# Promover (só com ordem do usuário): cp serve_qwen4_exp.sh serve_qwen4_exp.sh.pre_m75 e reescrever o cabeçalho.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
BIN=${BIN:-$MODELS_DIR/qwen4/bin_q4_m85}
MODEL=${MODEL:-$MODELS_DIR/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf}
CTX=${CTX:-1048576}; PORT=${PORT:-8080}
export LD_LIBRARY_PATH=$BIN
export LLAMA_KPOOL_RESERVE_SEQS=1 LLAMA_MTP_DEVICE_WAIT=1 LLAMA_MTP_EARLY=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 \
  LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512 \
  LLAMA_KPOOL_NEW_CHUNK=4096 LLAMA_MTP_N_CTX=65536 LLAMA_MTP_KV_WINDOW=16384 \
  GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 \
  GGML_CUDA_AR_Q8_BLOCK=0 LLAMA_SPLIT_OVERLAP=1 GGML_META_EVENTS=1 GGML_CUDA_GDN_MMA_RELAX=1 \
  LLAMA_KV_PAD_GEOM=16 LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 \
  GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1 \
  LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200 \
  GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64 \
  GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384 \
  LLAMA_SPLIT_LANES=4 LLAMA_QSA_SPLIT_INDEXER=2 LLAMA_KPOOL_COMPACT=1 \
  GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1 LLAMA_TNS_LAZY_LOGITS=1 LLAMA_MTP_MERGE=1 \
  LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1 \
  LLAMA_LANE_MIXED=1 LLAMA_MTP_PROMPT_TAIL_SEQ=1 LLAMA_MIXED_ASYNC=1 GGML_CUDA_AR_KERNEL_GPU_WAIT=1 \
  LLAMA_SERVER_PROMPT_ORDER=1 LLAMA_SERVER_CTX_GUARD=${CTXGUARD:-1} LLAMA_SERVER_GEN_PROMPT_UB=${GENPROMPTUB:-1} \
  LLAMA_SPLIT_GEN_ALONE=8 GGML_META_LANE_SEQ=1 LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1 \
  GGML_SCHED_INPUT_PACK=1 GGML_BACKEND_SYNC_SKIP_IDLE=1 LLAMA_PLE_PREFETCH_SKIP_SMALL=16 LLAMA_HOST_READ_EVENT_SMALL_UBATCH=16
echo "QWEN4 m85 (candidata para vários agentes) ctx=$CTX tensor split, 4 lanes, MTP1, -ub 512"
QCPU=${QCPU-14,15}
exec ${QCPU:+taskset -c $QCPU} "$BIN/llama-server" -m "$MODEL" --alias qwen4-35b-a3b --jinja -c "$CTX" -np 4 --kv-unified -ngl 999 \
  -sm tensor -ub 512 -fa on -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-sampling probabilistic -ctkd q4_0 -ctvd q4_0 --backend-sampling \
  --cache-ram 32768 --no-cache-idle-slots \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 0.0.0.0 --port "$PORT" "$@"
