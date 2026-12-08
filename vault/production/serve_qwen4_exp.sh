#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Qwen4-35B-A3B UD-Q3_K_XL, PRODUÇÃO. Fork p2p_ar sobre llama.cpp v1.1.1, binários qwen4/bin_q4_m88.
# 2026-12-08 19:42, por ordem do usuário ("Promova para a produção quando a corrida terminar"): entra --lazy-mode off.
#   Backup: serve_qwen4_exp.sh.pre_lazyoff. Voltar atrás: cp serve_qwen4_exp.sh.pre_lazyoff serve_qwen4_exp.sh
#   O que muda: a tabela de embeddings por camada (tensor acima de 4 GiB) fica residente na RAM. Com o padrão
#   (--lazy-mode auto) as linhas dela eram lidas do arquivo mapeado sob demanda, e quando as páginas não estavam no
#   cache do sistema a thread principal dormia esperando o disco no meio da geração. Era o "modo lento" intermitente:
#   mesma saída, 6 a 11 % menos tok/s nas corridas de contexto cheio em que apareceu, e 28 % menos com o cache vazio
#   (contexto curto, 4 agentes: 549,4 contra 759,8 tok/s, 28275 leituras de disco na geração, placas a 70 %).
#   Medido com a opção: contexto curto com o cache vazio 763,1 tok/s e nenhuma leitura de disco na geração. Contexto
#   cheio, 4 agentes: 635,9 tok/s (sem a opção 635,8), prefill agregado 8446 tok/s (8423), placas 90 % 214 W e 95 %
#   194 W na geração, os 8 md5 iguais, nenhum erro. Custo: +3,2 a 3,8 GiB de RAM (14,9 GiB no pico) e carga mais
#   lenta só com o cache de disco frio (63 s contra 43 s). Sem código novo, mesmo binário.
# m88 (2026-12-08 16:20, fork 7c6bb9d11, cópia de bin_wip_t88_ur): produção passa do m75 para o m88, por ordem do
#   usuário ("execute promoção"). Backup do m75: serve_qwen4_exp.sh.pre_m88.
#   Voltar atrás: cp serve_qwen4_exp.sh.pre_m88 serve_qwen4_exp.sh
#   O que entra sobre o m75 (cada chave está descrita em qwen4/RESULTADOS_QWEN4.md):
#   - pacote de host: entradas do grafo num pacote só (GGML_SCHED_INPUT_PACK), sincronizações ociosas puladas
#     (GGML_BACKEND_SYNC_SKIP_IDLE), dica de página da tabela por camada pulada em lote pequeno
#     (LLAMA_PLE_PREFETCH_SKIP_SMALL), espera por evento antes do catch-up (LLAMA_HOST_READ_EVENT_SMALL_UBATCH).
#   - duas fusões do GDN adaptadas do PR 33868 do llama.cpp (GGML_CUDA_SSM_CONV_STATE, GGML_CUDA_GDN_PROLOGUE).
#   - pedido com orçamento de raciocínio amostra nos 64 candidatos por placa e só usa o vocabulário inteiro enquanto
#     força a mensagem de encerramento (LLAMA_RBUDGET_CANDIDATES). Sem orçamento no pedido a chave não age.
#   Geração com 4 agentes, todos com contexto cheio, medida neste script com o perfil de clocks nas duas placas
#   (08/12 18:41, `full_z1prod_n4`): 635,8 tok/s, passo 11,95 ms, placas 94 % 221 W e 96 % 199 W, prefill agregado da
#   mesma corrida 8423 tok/s (95 % 322 W e 98 % 308 W), nenhum erro. A lista das corridas de decisão dá o mesmo
#   (634,5). As chaves de prefill não custam geração. Com a GPU0 em clocks de fábrica e 360 W (estado entre 18:28 e
#   18:41, depois de um reset) os números caem ~4 %: 609,3 tok/s e 8080 tok/s. Uma corrida de 573,6 tok/s (17:22,
#   logo depois da queda das 17:21) foi ponto fora e não se repetiu.
#   - 4 agentes chegando juntos: prefill agregado 8414 a 8426 tok/s (m75: 8429), placas 94-96 % 320-325 W e
#     97-99 % 308-310 W. Conferência de perguntas com 4 agentes: 10 de 10, os 8 md5 iguais aos do m75.
#   - 3 agentes gerando e um 4º chegando: 26,5 tok/s por agente que gera e 7043 tok/s de prefill (m75: 26,7 e 7077).
#   - um pedido sozinho a 977K: prefill 9093 -> 9071 tok/s, geração 264,0 -> 274,4 tok/s, md5 cc7e71c4 (o mesmo).
#   - AIME com 4 agentes e orçamento de raciocínio, 180 corridas: 166 de 180 (m75: 166), 128,8 -> 155,8 tok/s por
#     slot, placas 66 % e 69 % -> 76 % 186 W e 75 % 170 W, nenhum erro de pedido, nenhum refeito, nenhum aborto.
#   - threads de CPU no padrão (8). Uma thread só (-t 1 -tb 1) custa 14 % com orçamento de raciocínio: não usar.
#   INCIDENTE (08/12 17:21): numa de 4 corridas de contexto cheio com este script, com um agente tardio fazendo
#   prefill sozinho (os outros já tinham terminado), o servidor caiu com "illegal memory access" (Xid 13, Out Of
#   Range Address, GPU0). A repetição idêntica passou. Causa não apurada. Às 17:28 uma configuração de teste travou a
#   GPU0 na mesma situação (prefill de um agente sozinho). Ver qwen4/opt/multislot/analysis20.md.
# --- texto da promoção anterior ---
# m75 (2026-12-08 10:22, fork 1aee4af60, cópia de bin_wip_t75_ur): produção passa do m71 para o m75, por ordem do
#   usuário ("Promova a m75 para a produção"). É o m71 mais a preparação do decode adiantada: o host prepara o passo
#   seguinte enquanto as placas rodam o rascunho MTP (LLAMA_DECODE_PREP) e as escritas das tabelas de grupos entram
#   numa fila só (LLAMA_KPOOL_DEVTAB_BATCH). Backup do m71: serve_qwen4_exp.sh.pre_m75.
#   Voltar atrás: cp serve_qwen4_exp.sh.pre_m75 serve_qwen4_exp.sh
#   Medido em 07-08/12, ~977K de contexto somados (histórico em qwen4/RESULTADOS_QWEN4.md e qwen4/opt/multislot/):
#   - um pedido sozinho a 977K: prefill 9093 tok/s, geração 264,0 tok/s (m71: 9077 e 261,3), md5 cc7e71c4, o mesmo
#     do t18 e do m71. Placas no prefill 97-99 % 313-341 W e 98-100 % 300-326 W, na geração 94-95 % ~199 W e ~178 W.
#   - 4 agentes gerando, todos com contexto cheio: 605,8 tok/s (m71: 589,2, t18: 395-405), saída idêntica à do m71.
#     Placas 88 % 204 W e 96 % 186 W.
#   - 3 agentes gerando e um 4º chegando com 227K de prompt: 26,7 tok/s por agente que gera (t18: 5,8) e 7090 tok/s
#     de prefill de quem chega (t18: 6022), placas 95 % 320 W e 99 % 302 W.
#   - 4 agentes chegando juntos: prefill agregado 8436 tok/s (t18: 6741), placas 96 % 328 W e 98 % 310 W.
#   O que o m71 já tinha trazido sobre o t18 (cada chave está descrita em RESULTADOS_QWEN4.md):
#   - correção do defeito das chaves compactas do indexer com vários agentes e do contexto do rascunho MTP sem
#     células com agentes de raciocínio longo.
#   - indexer pontuando só os grupos da própria conversa, tabelas de grupos nas placas, rascunho MTP sem fusão com
#     várias sequências, geração e prefill de conversas diferentes em paralelo nas placas, ordem entre prompts
#     pendentes, recusa do pedido que não cabe.
#   Validação do m75: AIME com 4 agentes simultâneos, esforço high, 180 corridas: 166 de 180 (m71: 163, t18: 165),
#   nenhum erro de pedido, nenhum pedido refeito, nenhuma falha fatal nem aborto no log do servidor, 241 mil
#   preparações de decode todas lançadas. QA com 4 agentes gerando juntos 10 de 10. Conteúdo de outra conversa não
#   chega a um slot (texto e logprobs idênticos bit a bit com 200K por conversa, temperatura 0 e 0,8). Teste de
#   estado, teste do rascunho MTP cheio e teste dos caminhos de descarte da preparação: passam.
#   Comportamento:
#   - com vários agentes o texto de parte dos pedidos difere do t18 mesmo com temperatura 0 (composição dos lotes e
#     as correções). Um pedido sozinho dá a mesma saída do t18.
#   - GENPROMPTUB (padrão 1): quantos pedaços de 512 tokens de prompt entram por volta enquanto há agente gerando.
#     1 favorece quem está gerando e é o único valor medido com este binário. Valores maiores favorecem o prefill de
#     quem chega. GENPROMPTUB=0 volta ao comportamento do t18.
#   - CTXGUARD (padrão 1): recusa com HTTP 400 o pedido que não cabe no que sobra do contexto compartilhado e, num
#     estouro, encerra só um slot. Pode recusar pedido com max_tokens muito grande quando o contexto está quase
#     cheio. CTXGUARD=0 desliga.
#   RESSALVAS:
#   - as do t18 continuam valendo (ver serve_qwen4_exp.sh.pre_m71): queda rara do kernel mul_mat_q Q8_0 com -ub 512
#     e o travamento único da GPU0 em 06/12, causas não apuradas.
#   - com agentes de raciocínio longo o contexto do rascunho MTP (65536 células para 4 conversas) enche. O servidor
#     apara e segue (11 vezes em 1 h de AIME, sem erro). Um estado de rascunho que não cabe ao trocar de conversa num
#     slot começa o rascunho vazio. São avisos no log, não falhas.
#   - trocar de conversa num slot salva o estado da que sai de forma síncrona e para todos os slots (até ~7 s com
#     33K tokens). Com uma conversa longa por slot isso não acontece.
#   - (m75) pedidos com orçamento de raciocínio amostravam na CPU com o vocabulário inteiro. No m88 a chave
#     LLAMA_RBUDGET_CANDIDATES está ligada. A diferença de texto vista em 07/12 era a ordem de chegada dos pedidos.
#   QCPU: CPUs lógicas do servidor (padrão 14,15, a alocação em que tudo foi medido). QCPU= (vazio) solta o servidor.
# Histórico: m71 em serve_qwen4_exp.sh.pre_m75, t18 em .pre_m71, produção em camadas (q4 v1 a v23) em .pre_t18.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
BIN=$MODELS_DIR/qwen4/bin_q4_m88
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
  GGML_SCHED_INPUT_PACK=1 GGML_BACKEND_SYNC_SKIP_IDLE=1 LLAMA_PLE_PREFETCH_SKIP_SMALL=16 LLAMA_HOST_READ_EVENT_SMALL_UBATCH=16 \
  LLAMA_RBUDGET_CANDIDATES=1 GGML_CUDA_GDN_PROLOGUE=1 GGML_CUDA_SSM_CONV_STATE=1
echo "QWEN4 m88 ctx=$CTX tensor split, 4 lanes, MTP1 (rejection-sampled drafts), -ub 512, multi-agent switches"
QCPU=${QCPU-14,15}
exec ${QCPU:+taskset -c $QCPU} "$BIN/llama-server" -m "$MODEL" --alias qwen4-35b-a3b --jinja -c "$CTX" -np 4 --kv-unified -ngl 999 \
  -sm tensor -ub 512 -fa on -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-sampling probabilistic -ctkd q4_0 -ctvd q4_0 --backend-sampling \
  --cache-ram 32768 --no-cache-idle-slots --lazy-mode off \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 0.0.0.0 --port "$PORT" "$@"
