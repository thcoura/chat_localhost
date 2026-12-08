# Caminho do backend num passo de geração com N sequências (leitura de código)

Relatório do subagente de leitura de código, 2026-12-07. Nada foi compilado, rodado ou alterado. Tudo é inferência do
código e de logs que já existiam. Fork $MODELS_DIR/qwen4/llama-p2p, HEAD 01ab639d1.

**Veredito:** com 4 slots o grafo do alvo é reaproveitado em quase todo passo (o log confirma). O candidato de backend
mais forte é o contexto do rascunho MTP, que muda de forma e se parte em 2 ubatches em boa parte dos passos, somado ao
trabalho de GPU que cresce de verdade com 8 tokens (experts do MoE).

## 0. Premissas que mudam

- **A amostragem no backend nunca está ligada com `-sm tensor`.** `set_sampler` recusa sem `LLAMA_SM_TENSOR_OUTPUT_K`
  (src/llama-context.cpp:1891-1896, src/llama-model.cpp:443-446). O `results/reason_eval/server.log` traz "backend
  sampling not supported with SPLIT_MODE_TENSOR" na linha 7 e "backend offload failed for seq_id=0..3" nas linhas 13-16.
  - O "caso simples" é amostrador na CPU com os candidatos top-64 de cada placa.
  - O caso com orçamento de raciocínio é amostrador na CPU com o vocabulário inteiro.
- **99,5 % de CPU não prova gargalo no host.** Com um pedido só a thread também fica em 100 %, girando em
  cudaEventSynchronize (RESULTADOS_QWEN4.md:1085-1088).
- **O alvo reaproveita o grafo com 4 slots.** O contador "graphs reused" é cumulativo e não zera por tarefa
  (src/llama-context.cpp:2043, perf_reset em 4678).
  - Nas janelas de 4 slots do AIME ele sobe 57 a 61 por segundo: 54021 para 56366 em 38,7 s, e 1362 em 24 s.
  - Isso bate com ~58-62 passos/s a ~110-120 tok/s por slot. A hipótese 3 do BRIEF não vale para o alvo em regime.
    Vale para o MTP (3.1).
- **O md5 de 4 slots pode já diferir do pedido sozinho, e até variar entre corridas da mesma build.** O kernel
  escolhido depende de quantos tokens tem o ubatch, e a composição do lote depende de quando os pedidos chegam.
  - Experts IQ3_S saem do mmvq acima de 6 tokens (mmvq.cu:193-203, ggml-cuda.cu:2494-2530).
  - O indexer troca a máscara por faixa pela máscara F16 acima de 2 tokens (qwen4exp.cpp:816-829).
  - Primeiro passo de qualquer A/B: rodar a base duas vezes com 4 slots e ver se o md5 se repete.

## 1. Decodificações por passo

- **Alvo:** uma chamada por passo com todos os slots, cada um com [amostrado, rascunho] contíguos
  (server-context.cpp:666-677).
  - O servidor rascunha todo slot com n_draft_max > 0 (3881-3927), e com p_min = 0 (common.h:350) sai sempre 1 token de
    rascunho.
  - Resultado: lote de 2N tokens num ubatch só.
- **MTP:** uma chamada `llama_process` para todas as sequências (speculative.cpp:2402-2470).
  - Com o merge cada sequência põe `1 + aceitos` pares de catch-up e mais 1 rascunho (2589-2591, 2108-2121). Lote de 2N
    a 3N tokens.
  - O merge vale com várias sequências e só cai se o lote do alvo passar de 8 (speculative.cpp:2181). Lote misto com
    prompt de um slot que entra derruba os pares de todos.
- Esses números dependem das contagens do relatório do host (findings_host.md).

## 2. O que muda de N = 1 para N = 4

| item | N = 1 | N = 4 | onde |
|---|---|---|---|
| ubatch do alvo | 2 tokens | 8 tokens, n_seqs 4 (split_equal) | hybrid-idx.cpp:211 |
| lanes e captura na mudança | não usadas (< 64 tokens) | idem | llama-context.h:526, llama-context.cpp:2697-2704, 2107-2123 |
| reuso do alvo | sim | sim, salvo degraus de n_kv | llama-context.cpp:2033-2070, llama-graph.h:940-1015 |
| ubatches do MTP | 1 (2 ou 3 tokens) | 1 (8 ou 12), ou 2 quando as aceitações diferem | llama-batch.cpp:724-891, llama-model.cpp:3576-3582 |
| MoE | até ~16 experts por camada, mmvq_id | até ~57 experts, IQ3_S sai do mmvq | mmvq.cu:195, ggml-cuda.cu:2496-2522 |
| estados GDN | 1 | 4 | qwen4exp.cpp:1624-1742 |
| indexer | faixa I32 e base afim | máscara F16 [n_pool, n_tokens], pool_cells de 4 sequências, laço kpool_slot por pool | qwen4exp.cpp:816-856, hybrid-idx.cpp:858-860, 961-965 |
| atenção | listas por token | idem, sem máscara densa no host | qwen4exp.cpp:986-998, 1304 |
| logits e top-k | 2 linhas, preguiçosos | 8 linhas, preguiçosos (um ubatch) | llama-context.cpp:2770-2779, 3187-3270 |
| reordenação de saídas | não | não no alvo, sim no MTP com 2 ubatches | llama-context.cpp:2935-2966, 3307-3330 |
| linha h para o host | 1 cópia bloqueante | ~1 a 1,1N bloqueantes | speculative.cpp:2384, 2596, llama-context.cpp:1812-1823 |
| degrau de n_kv (abaixo de 8K células) | a cada ~135 passos | a cada ~34 passos | llama-kv-cache.cpp:1316-1350 |
| all-reduce | 2 x n_embd BF16 | 8 x n_embd BF16 (a latência domina) | sem mudança de caminho |

## 3. Causas candidatas, em ordem

**3.1 MTP: 2 ubatches e forma que muda quase todo passo (forte, cresce com N).**
- **Mecanismo:** o MTP do qwen4exp usa hybrid_idx sem camadas recorrentes, e init_batch faz split_equal sempre
  (hybrid-idx.cpp:211).
  - Contagens desiguais por sequência (2 contra 3 tokens) geram 2 ubatches (llama-batch.cpp:787-817).
  - Chance por passo: 1 - p^4 - (1-p)^4. Dá 0,34 com p = 0,9 e 0,45 com p = 0,86. Com N = 1 nunca acontece.
- **Remontagens:** o grafo llama tem uma vaga por "com saída" (llama-context.cpp:3440) e só reaproveita com n_tokens
  igual. Esperado ~0,9 a 1,15 remontagens por passo com N = 4, contra ~0,18 com N = 1.
- **Custo de cada remontagem:**
  - Build mais alocação.
  - Remontagem da meta, ~0,8 ms segundo o próprio fork (ggml-backend-meta.cpp:2543-2548, 2848). Os nós por placa vêm
    de um par de contêineres alternado (2887), o que entra na chave do grafo CUDA (ggml-cuda.cu:3281-3288).
  - Com propriedades diferentes: passada sem grafo CUDA (aquecimento) e captura só na chamada seguinte
    (ggml-cuda.cu:3927-3956). A captura na mudança não vale abaixo de 64 tokens.
  - Acima de 8 tokens as matmuls trocam de mmvq para mmq, e a atualização pode ter de reinstanciar (3405-3450).
- **Com 2 ubatches:** os logits deixam de ser preguiçosos (llama-context.cpp:2772-2773). O vocabulário inteiro das
  linhas de rascunho vai para o host, e a ordem de saída fica [s1,s3,s0,s2], o que faz a CPU trocar linhas de 248K
  floats.
- **Estimativa:** 1 a 3 ms por passo com N = 4, contra 0,2 a 0,4 ms com N = 1.
- **Como confirmar:**
  - `GGML_META_DEBUG_REBUILD=1` (linhas META_CALL com rebuild=1).
  - `LLAMA_GRAPH_REUSE_WHY=1` (REUSE_FAIL com n_tokens a -> b).
  - `GGML_CUDA_GRAPH_STATS=1` (CGSTATS direct_warmup/capture) e a linha "executables adopted ... instantiate again".
  - `LLAMA_HOST_TIME=1` cobre só ubatches de até 8 tokens e `=2` só os acima de 8 (llama-context.cpp:2016-2021). Rodar
    os dois.
  - A/B: 4 slots com LLAMA_MTP_MERGE=1 contra 0.

**3.2 Mais trabalho de GPU (forte para o tempo ocupado, não explica a ociosidade).**
- ~57 experts distintos contra ~16, cerca de 3,5x os bytes de experts lidos.
- IQ3_S vai para mmq_few ou mmq. Estados GDN x4. Cabeça de saída com 8 linhas. MTP com 3x tokens.
- Conta: de ~6,2 ms para ~9-10 ms de GPU, o que bate com 60 % de 17 ms.
- Como confirmar: nsys com GTRACE=graph, somando por kernel com N = 1 e N = 4.

**3.3 Vocabulário inteiro com orçamento de raciocínio (forte no caso medido).**
- lazy_logits_fetch busca todas as linhas de uma vez e sincroniza (llama-context.cpp:1238-1250): ~7,9 MB por passo,
  metade pelo link x4.
- O resto do custo é a CPU ordenando 248K por linha (ver findings_host.md).
- Como confirmar: 4 slots com e sem reasoning_budget_tokens.

**3.4 Degraus de n_kv do alvo 4x mais frequentes (médio).**
- No cache unificado n_kv segue a soma das 4 sequências, ~7,6 células por passo, e n_pool acompanha
  (hybrid-idx.cpp:509-511).
- Cada degrau: remontagem do grafo de ~2347 nós por placa, uma passada sem grafo CUDA e recaptura dos ~91 subgrafos.
- Estimativa amortizada: ~0,3 a 1 ms por passo em contexto curto.
- Como confirmar: `LLAMA_HOST_TIME=1` (campo "rebuilt") e CGSTATS.

**3.5 Entradas do indexer (fraco em contexto curto, cresce com N x contexto).**
- Com mais de 2 tokens o host enche a máscara F16 e o pool_cells, e roda kpool_slot por pool. Tudo sobe para as duas
  placas.
- Na GPU cada token pontua os pools das 4 sequências.
- Como confirmar: `LLAMA_KPOOL_TIMING=1`.

**3.6 Cópias bloqueantes da linha h (fraco, O(N)).**
- No modo merge pending_h só serve a get_state e ao caminho de reserva. Custo estimado ~0,1-0,2 ms por passo.

**3.7 Condicional: alvo partido em vários ubatches.**
- n_rs_seq = 1 (common.h:418-429) mantém a cauda de 2 tokens (llama-batch.cpp:819-881).
- Um slot com 1 token transforma o lote [2,2,2,1] em 4 ubatches de uma sequência cada. Pelo código do servidor isso não
  ocorre em regime. Depende das contagens do relatório do host.

**3.8 Fora do passo: a parada de ~4,5 s na troca de pedido (fraco).**
- state_write varre 1M células e grava por faixa contígua por camada (llama-kv-cache.cpp:2530-2570, 2714-2762).
- Com 4 slots intercalados no cache unificado há milhares de faixas. As gravações no host já são juntadas
  (llama-context.cpp:3883-3912).
- Como confirmar: perf na thread principal durante a parada.

## 4. Correções possíveis

- **3.1, ubatch único no MTP:** split_simple em hybrid_idx::init_batch quando a parte recorrente está vazia, como o KV
  unificado já faz (llama-kv-cache.cpp:747).
  - Tira o 2º ubatch e a reordenação, e devolve os logits preguiçosos.
  - Antes, conferir o rank by_order (hybrid-idx.cpp:1103, um stream só, parece seguro) e get_n_kv_slices caindo para 1
    fatia (llama-kv-cache.cpp:1352-1379).
  - md5 a temperatura 0: o lote do alvo não muda, então a saída não muda. A aceitação pode variar um pouco.
- **3.1, forma estável:** cache de grafos por (n_tokens, com saída) no MTP e cache da meta por uid. Base para
  construir: slot_cache da meta (ggml-backend-meta.cpp:2543-2603), lane_parked e a adoção de executáveis
  (ggml-cuda.cu:3975-4013).
- **3.4:** `LLAMA_GRAPH_CAPTURE_ON_CHANGE` abaixo de 8 tira a passada sem grafo no degrau. É só variável de ambiente,
  mesmos kernels, md5 igual. Mas o limiar vale para os dois contextos e passaria a capturar a cada mudança do MTP,
  então convém combinar com 3.1.
- **3.3:** busca preguiçosa só das linhas lidas. md5 igual, ganho pequeno.
- **3.5:** máscara por faixa para 3 a 15 tokens. O formato já existe (hybrid-idx.cpp:1335-1336), falta o kernel
  vetorial do indexer ler faixas. Exige md5 igual ou QA 977K.
- **3.6:** buscar pending_h só em get_state. md5 igual.

## 5. O que não deu para determinar

- O custo real de cada remontagem e de cada passada sem grafo CUDA, e se a chave do grafo CUDA do MTP se repete por
  forma.
- O reuso do contexto MTP, que o servidor não imprime.
- Que caminho o IQ3_S toma com 8 tokens, e quanto custa.
- Quanto dos ~7 ms com GPU parada é do amostrador (ver findings_host.md) e quanto é do backend.
- O valor de kpool, e com que frequência aparecem lotes mistos nas corridas medidas.
