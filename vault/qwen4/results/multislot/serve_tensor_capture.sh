#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Qwen4-35B-A3B UD-Q3_K_XL, split por TENSOR (as duas GPUs em cada camada), 1M nativo. NÃO é a produção
# (serve_qwen4_exp.sh, split por camadas); script separado para o perfil tensor.
# t1 (2026-12-05): lanes do contexto principal (sobreposição do all-reduce entre ubatches) + k-pool em blocos de 4096
#   pools (LLAMA_KPOOL_NEW_CHUNK, cabe a 1M), lanes do MTP via slots de views do meta, indexer lendo o cache direto,
#   máscara por intervalo, int8 no prompt, KV/k-pool geométrico (LLAMA_KV_PAD_GEOM=16).
#   all-reduce exato (sem fio Q8: com Q8 a QA 977K perdeu agulhas e trocou idioma). Com Q8 seria 977K pp 4715.
# t2 (2026-12-05 16:45): amostragem nos candidatos top-64 de cada GPU (LLAMA_TNS_TOPK; antes o vocabulário inteiro
#   ia para a CPU a cada token), produtores q8_1 fundidos (GGML_CUDA_Q8_*), cache de montagem por slot no meta (padrão).
#   32K 254 tok/s, 977K geração 223 tok/s, QA 977K 25/25 + 10/10 agulhas. Fork 4ee10948e.
# t5 (2026-12-05 19:00): all-reduce exato (BF16) pelo caminho sem bloqueio do host (GGML_CUDA_AR_BF16_ASYNC), reuso
#   do grafo por lane, entrada rápida do host, fusão SCALE+SILU. Saída idêntica. 977K prefill 4942 tok/s.
# t6 (2026-12-05 19:50): top-k do indexer com uma leitura dos scores (GGML_CUDA_TOP_K_SAMPLE). Saída idêntica.
#   977K prefill 5425 tok/s, geração 246 tok/s, QA 977K 81/83 chaves, 10/10 agulhas. É o modo UB=256.
# t7 (2026-12-05 21:05, opcional com UB=512; padrão voltou a UB=256 às 21:50 depois de uma queda): -ub 512 com a seleção do indexer em blocos de 128 tokens (LLAMA_QSA_SEL_CHUNK, é o
#   que faz caber a 1M: pico 15664 MiB por GPU) e sem a sobreposição do all-reduce (GGML_META_AR_OVERLAP=1: com ela
#   a QA perdeu uma agulha na H2). 977K prefill 6336 tok/s, geração 234 tok/s, QA 977K 79/83 chaves (C2 e F2 corretas
#   em conteúdo), 10/10 agulhas, H2 certa, 2 corridas. A saída NÃO é idêntica à do -ub 256.
#   UB=256 ./serve_qwen4_tensor.sh volta ao t6. Fork com a correção do bloco de resto (bin_wip_t13).
#   ATENÇÃO: 1 de 11 corridas de 977K do t7 caiu aos 546K tokens com 'illegal memory access' (Xid 31, falha de
#   leitura na GPU0). Causa não apurada (fork ou driver). Não usar UB=512 em trabalho real antes disso.
# t8 (2026-12-05 22:30, fork com bin_wip_t18): captura imediata do grafo CUDA quando a forma muda no prefill
#   (LLAMA_GRAPH_CAPTURE_ON_CHANGE=64, sem o passe direto de aquecimento) com descarte dos grafos em 1 s
#   (GGML_CUDA_GRAPH_EVICT_MS=1000: sem ele falta VRAM a 1M), cópias pequenas com passo como kernel. Saída idêntica.
#   UB=256: prefill 121K 4924 -> 5475, 300K 5468 -> 5701, 977K 5425 -> 5501 tok/s.
#   UB=512 (mais LLAMA_MTP_PROMPT_TAIL=16384: o rascunho pula os lotes a mais de 16384 tokens do fim do prompt,
#   aceitação igual): 977K 6441 -> 7040 tok/s, 300K (contexto 400K) 6419 -> 7512; mesma saída do t7.
# t9 (2026-12-05 23:15, fork ade3559c2, bin_wip_t19): ladrilho de colunas do MoE a 200 % da média de tokens por expert
#   (GGML_CUDA_MMQ_ID_J_SCALE=200: menos desquantização repetida dos pesos de um expert). Saída idêntica.
#   977K: UB=256 5501 -> 5813 tok/s (md5 ad3aa1a1), UB=512 7040 -> 7302 tok/s (md5 59d6493d), 334 / 311 W.
# t10 (2026-12-06 09:10, fork 29fbe9738, bin_wip_t27_ur): mesma saída do t9, medida a 977K com 512 tokens gerados
#   (md5 dd52a3eb em todas as linhas abaixo).
#   - kernel Q8_0 sem a constante embutida (variante ur, -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1): a queda rara do
#     UB=512 (acesso ilegal em mul_mat_q<Q8_0,128>, 4 em 37 corridas) não voltou em ~40 corridas. Custo 0,5 %.
#   - VRAM: handle do cuBLAS por placa (GGML_CUDA_CUBLAS_SHARED=1) e ubatch do MTP em 64 (LLAMA_MTP_N_UBATCH=64):
#     pico a 977K de 15676 para 15412 MiB por placa. im2col plano (padrão).
#   - LANES=3 (só com UB=512): 3 ubatches em paralelo. 977K, CPU ocupada por outro trabalho: 2 lanes 7279 tok/s
#     (334 / 301 W), 3 lanes 7840 tok/s (364 / 330 W, uso 97 / 99 %), geração 223 e 231 tok/s. Pico de VRAM com 3
#     lanes 15880 MiB: só ~20 MiB de folga, por isso é opcional. Padrão LANES=2.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
# t11 (2026-12-06 19:30, fork 296289e6c, bin_wip_t31_ur): t10 + limite na espera do kernel do all-reduce (um sinal que
#   não chega vira erro com core dump, não trava a placa) + o backend meta repassa graph_optimize (as fusões valem
#   sempre, a saída não depende mais do arranjo da memória). A saída muda uma vez em relação ao t10. QA 977K: 81/83
#   chaves (t10: 80/83), H1 10/10, agulha da H2 achada. 977K, 512 tokens, CPU livre: 2 lanes 7468 tok/s, 327/307 W,
#   pico 15418 MiB; LANES=3 8170 tok/s, 350/333 W, uso 97/100 %, pico 15886 MiB; geração 235 tok/s.
#   Top-k dividido entre as placas (LLAMA_QSA_SPLIT_INDEXER=1) fica desligado: mesma saída, +4 % com 2 lanes e blocos
#   de 256, mas usa 350 MiB a mais e não cabe com 3 lanes.
# t12 (2026-12-07 10:00, fork c44452ad5, bin_wip_t34_ur): com UB=512
#   o indexer é pontuado metade em cada placa (LLAMA_QSA_SPLIT_INDEXER=2: uma troca de candidatos por camada, acima de
#   ~130K tokens de contexto) e a pontuação ocupa em cada placa só a sua fatia. Mesma saída do t11 (md5 1c3d8e64 a
#   977K, as 25 respostas da QA idênticas, 81/83 chaves). 977K com os clocks de fábrica (360 W, sem offsets):
#   3 lanes 7563 -> 8014 tok/s, 315/316 W, pico 15788 MiB; 2 lanes 6925 -> 7222 tok/s. No fim do contexto
#   (900-977K) +12,6 %. Com a folga de VRAM em ~110 MiB, LANES=3 passa a ser o padrão do UB=512 (LANES=2 volta atrás).
# t13 (2026-12-07 12:05, fork 4a42324c4, bin_wip_t37_ur): com UB=512
#   os logits do vocabulário inteiro ficam nas placas e só são buscados se alguém os ler (LLAMA_TNS_LAZY_LOGITS=1): o
#   amostrador usa os candidatos top-64 de cada placa e antes cada passo copiava meio vocabulário entre as placas e
#   baixava tudo. Mesma saída (md5 1c3d8e64 com 512 tokens e cc7e71c4 com 3000 a 977K; pedidos com n_probs e sem top-k
#   idênticos com a opção ligada e desligada). Com o perfil de 400 W: geração a 977K 247,3 -> 254,4 tok/s (3000 tokens),
#   233 -> 240 (512 tokens); prefill 8520-8540 tok/s, 335/312 W. LAZYLOGITS=0 volta atrás.
# t14 (2026-12-07 12:50, fork 72a6e213d, bin_wip_t38_ur): com UB=512
#   quando os tamanhos do cache mudam (a cada degrau do arredondamento, ~97 vezes em 977K) os grafos CUDA recapturados
#   herdam os executáveis da forma anterior e são atualizados no lugar (GGML_CUDA_GRAPH_ADOPT_MS=50) em vez de
#   instanciados do zero. Mesma saída (md5 1c3d8e64 a 977K; pedidos com n_probs e sem top-k idênticos com a opção
#   ligada e desligada). 977K com o perfil de 400 W: prefill 8519 -> 8664 tok/s, pico de VRAM 15788 -> 15660 MiB,
#   332/317 W. GRAPHADOPT=0 volta atrás.
# t15 (2026-12-07 13:00, fork 90edef74d, bin_wip_t39_ur): com UB=512
#   numa realocação de grafo o agendador só espera as placas se um buffer for de fato liberado
#   (GGML_SCHED_REALLOC_LAZY_SYNC=1); antes esperava sempre e as outras lanes ficavam sem trabalho a cada mudança de
#   tamanho. Mesma saída em duas corridas a 977K (md5 1c3d8e64) e nos pedidos do teste funcional. 977K: prefill
#   8655 -> 8698 / 8713 tok/s; abaixo de 128K de contexto +2 a +3 %. LAZYSYNC=0 volta atrás.
# t16 (2026-12-07 13:50, fork 7bc81b9eb, bin_wip_t40_ur): com UB=512
#   as chaves agrupadas do indexer saem das linhas do cache e vão para uma tabela própria, uma linha por grupo de 4
#   células (LLAMA_KPOOL_COMPACT=1): 544 MiB a menos por placa com contexto de 1M, e com isso cabe a 4ª lane, que passa
#   a ser o padrão (LANES=4; pico 15516 MiB). Mesma saída: md5 1c3d8e64 (512 tokens) e cc7e71c4 (3000) a 977K, QA 977K
#   com as 25 respostas idênticas à referência, pedidos com estado restaurado do cache em RAM e com slots concorrentes
#   idênticos com a opção ligada e desligada. 977K com o perfil de 400 W: prefill 8705 -> 9049 / 9092 tok/s,
#   geração 254 -> 259 tok/s (3000 tokens), 351/338 W. KPOOLCOMPACT=0 LANES=3 volta atrás.
# t17 (2026-12-07 14:55, mesmo binário): o rascunho do MTP passa a ser sorteado e verificado por rejeição
#   (--spec-draft-sampling probabilistic) em vez de argmax com comparação. Com temperatura 0 nada muda (mesma saída,
#   md5 cc7e71c4, 258 tok/s). Com a temperatura 1 do serviço, a 977K: aceitação do rascunho 0,72 -> 0,995 e geração
#   227 -> 264 tok/s (+16 %). A distribuição da saída é a mesma (300 sementes x 48 tokens: a distância entre os dois
#   modos fica abaixo do ruído entre metades do mesmo modo), mas os tokens para uma semente dada mudam.
#   SPECSAMPLING=greedy volta atrás.
# t18 (2026-12-07 15:20, fork 01ab639d1, bin_wip_t43_ur): com o rascunho por rejeição quase todo rascunho é aceito
#   (0,995 a 977K com temperatura 1), e aí vale juntar num só grafo do MTP o catch-up aceito e o rascunho seguinte
#   (LLAMA_MTP_MERGE=1, uma fronteira entre decodes a menos por passo). 977K: temperatura 0 258,5-259 -> 260,8-261,2
#   tok/s com a mesma saída (md5 cc7e71c4); temperatura 1 264,4 -> 266,2 tok/s. Com rascunho greedy e temperatura 1
#   a opção perde 3,5 %, por isso só liga junto com SPECSAMPLING=probabilistic. Dois defeitos dela corrigidos no fork
#   (erro 500 em prompt novo e em estado restaurado no mesmo slot). QA 977K: 81/83 chaves, agulha de H2 encontrada,
#   H1 10/10, 0 erros (a QA roda com a amostragem padrão, então o texto das respostas muda com o rascunho por
#   rejeição). MTPMERGE=0 volta atrás.
BIN=${BIN:-$MODELS_DIR/qwen4/bin_wip_t43_ur}
MODEL=${MODEL:-$MODELS_DIR/Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf}
CTX=${CTX:-1048576}; PORT=${PORT:-8080}; UB=${UB:-256}
export LD_LIBRARY_PATH=$BIN
export LLAMA_KPOOL_RESERVE_SEQS=1 LLAMA_MTP_DEVICE_WAIT=1 LLAMA_MTP_EARLY=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 \
  LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512 \
  LLAMA_KPOOL_NEW_CHUNK=4096 LLAMA_MTP_N_CTX=65536 LLAMA_MTP_KV_WINDOW=16384 \
  GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 \
  GGML_CUDA_AR_Q8_BLOCK=0 LLAMA_SPLIT_OVERLAP=1 GGML_META_EVENTS=1 GGML_CUDA_GDN_MMA_RELAX=1 \
  LLAMA_KV_PAD_GEOM=16 LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 GGML_CUDA_AR_BF16_ASYNC=1 GGML_CUDA_TOP_K_SAMPLE=1
export LLAMA_GRAPH_CAPTURE_ON_CHANGE=${CAPTURE_ON_CHANGE:-64} GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200
export GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64
if [ "$UB" -ge 512 ]; then
  export GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384
  export LLAMA_KPOOL_COMPACT=${KPOOLCOMPACT:-1}
  export LLAMA_MTP_MERGE=${MTPMERGE:-$([ "${SPECSAMPLING:-probabilistic}" = probabilistic ] && echo 1 || echo 0)}
  export LLAMA_SPLIT_LANES=${LANES:-$([ "${KPOOLCOMPACT:-1}" = 1 ] && echo 4 || echo 3)} LLAMA_QSA_SPLIT_INDEXER=${SPLITIDX:-2} LLAMA_TNS_LAZY_LOGITS=${LAZYLOGITS:-1}
  export GGML_CUDA_GRAPH_ADOPT_MS=${GRAPHADOPT:-50} GGML_SCHED_REALLOC_LAZY_SYNC=${LAZYSYNC:-1}
fi
echo "QWEN4 tensor t18 ($([ "$UB" -ge 512 ] && echo "ub 512, opcional" || echo "ub 256, validado")) ctx=$CTX split tensor, lanes, MTP1"
# QCPU: logical CPUs the server may use (user order 2026-12-06: the heavy thread on CPU 14, the light ones on its
# cache sibling 15, the other CPUs belong to other work). qwen4/opt/pin_server.sh keeps the main thread alone on 14
# and the others on 15. QCPU= (empty) removes the pinning.
QCPU=${QCPU-14,15}
exec ${QCPU:+taskset -c $QCPU} "$BIN/llama-server" -m "$MODEL" --alias qwen4-35b-a3b --jinja -c "$CTX" -np 4 --kv-unified -ngl 999 \
  -sm tensor -ub "$UB" -fa on -ctk q4_0 -ctv q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-sampling ${SPECSAMPLING:-probabilistic} -ctkd q4_0 -ctvd q4_0 --backend-sampling \
  --cache-ram 32768 --no-cache-idle-slots \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 0.0.0.0 --port "$PORT" "$@"
