# Geração com vários slots: medições (2026-12-07, 20:35-20:57)

**Veredito: a maior parte do crescimento do passo (6,90 -> 11,65 ms, +4,75 ms, servidor recém-iniciado, sem orçamento) é trabalho de GPU que cresce com 8 tokens por passo: GPU0 ocupada 6,31 -> 9,49 ms por passo (+3,2 ms, ~2/3 do crescimento). O outro ~1/3 (+1,6 ms) é GPU parada esperando o host, explicado em boa parte pelo contexto do MTP remontado a cada passo (~0,8 ms) e pelas remontagens do grafo do alvo nos degraus de n_kv (~0,6 ms). O amostrador por slot pesa pouco sem orçamento. Com orçamento de raciocínio (o caso do BRIEF) o amostrador do vocabulário inteiro soma +2,3 ms por passo com 4 slots, e é isso que leva aos ~17 ms e ~436 tok/s observados.**

Binário `bin_wip_t43_ur` (md5 idêntico ao `bin_q4_t18` da produção, conferido arquivo a arquivo), `serve_qwen4_tensor.sh` com PORT=8081 UB=512 LANES=4, MTP com rascunho probabilistic, merge ligado, temperatura 0, endpoint `/completion`, 4 fatias de 6000 caracteres de `prompts/prompt_20k.txt` (~1650 tokens de prompt cada), 2000 tokens gerados. `pin_server.sh` (PID 8376, de outra sessão) ficou ativo em todas as corridas: thread principal sozinha na CPU 14, todas as outras na 15. Nenhum Xid no log do kernel durante o trabalho.

## 1. Validação dos scripts

- Campos lidos pelo `ms_bench.py` conferidos contra respostas reais (`validate_completion.json`, `validate_chat.json`): `/completion` traz `content`, `stop_type`, `tokens_predicted`, `id_slot` e `timings.{predicted_ms, predicted_per_second, prompt_n, prompt_ms, draft_n, draft_n_accepted}`. O chat traz `choices[0].message.{content, reasoning_content}`, `finish_reason`, `usage.completion_tokens` e o mesmo `timings`, mas não traz `id_slot` (o script cai no slot pedido). `draft_n` só aparece quando houve rascunho.
- `id_slot` é respeitado nos dois endpoints (resposta `id_slot = 2` e log "selected slot by id (3)").
- **`--spec-type none` depois de `--spec-type draft-mtp` NÃO desliga o MTP.** A opção acumula na lista (`common/arg.cpp:4360-4363`, `insert` no fim). O log mostra `speculative.types = none,draft-mtp`, o contexto MTP é criado e `draft_n` aparece. A corrida rotulada `nomtp` saiu com MTP ligado e virou a base em servidor recém-iniciado. MTP desligado de fato com uma cópia do script de serviço (`results/multislot/serve_tensor_nomtp.sh`, `--spec-type none` no lugar de `draft-mtp`): sem a linha "MTP draft context" no log e sem `draft_n`.
- `--ignore-eos` põe logit bias nos tokens de fim, e `common_sampler_candidates_need` (`common/sampling.cpp:213-215`) devolve 0 com logit bias: o amostrador passa ao vocabulário inteiro na CPU. Não foi usado nas medidas.
- Janelas de amostragem: a janela "overlap" (todos gerando) teve 7 a 12 s com 2000 tokens. Com 600 tokens (primeira tentativa, `bench_base_t0`) ficou em 2,6 a 4,2 s, só 3 a 4 leituras de 1 Hz do nvidia-smi por GPU, e foi descartada. A CPU da thread principal (lida a 4 Hz de `/proc/PID/task/PID/stat`) deu 98-100 %, coerente com o perf (99,2 % e 99,6 %).
- Mudanças nos scripts (originais guardados em `results/multislot/*.orig`):
  - `ms_bench.py`: `step_ms` por pedido (predicted_ms / draft_n, ou / tokens sem MTP), CPU do processo inteiro, ocupação das CPUs 14 e 15, trocas de contexto involuntárias da thread principal por segundo, opção `--save-text`, aviso no `--ignore-eos`.
  - `ms_run.sh`: variável `SERVE=` (script de serviço alternativo) e nota sobre `--spec-type none`.
  - `ms_prof.sh`: n_predict ajustado para os pedidos terminarem sozinhos logo depois do perf (relatam draft_n e aceitação), contagem dos tokens decodificados durante o perf via `/slots` (normalização por passo), sem matar o cliente.
  - `README.md` atualizado.

## 2. Base (produção, temperatura 0, sem orçamento)

Servidor `server_base.log`, que antes atendeu os pedidos de validação (ver a seção 6 sobre o efeito disso na saída). tok/s total = agregado na janela de geração. Passo = predicted_ms / draft_n.

| N | tok/s total | tok/s por pedido | passo ms | aceitação | GPU0 uso/W | GPU1 uso/W | CPU thread principal | CPU15 | trocas involuntárias/s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 262,0 | 261,8 | 7,06 | 0,848 | 92 % / 170 | 92 % / 160 | 99,5 % | 6,3 % | 8,9 |
| 2 | 420,0 | 212,1 | 9,03 | 0,915 | 89 % / 181 | 88 % / 171 | 98,7 % | 6,7 % | 9,0 |
| 3 | 512,4 | 178,8 | 10,62 | 0,895 | 86 % / 180 | 85 % / 169 | 98,4 % | 6,4 % | 9,8 |
| 4 | 634,3 | 165,3 | 11,66 | 0,926 | 78 % / 185 | 78 % / 176 | 98,2 % | 6,9 % | 9,3 |
| 4 (2ª) | 616,6 | 161,3 | 12,06 | 0,942 | 83 % / 184 | 82 % / 175 | 98,2 % | 6,7 % | 9,7 |
| 4 (3ª) | 638,0 | 166,3 | 11,73 | 0,948 | 84 % / 189 | 88 % / 178 | 99,5 % | 7,0 % | 9,7 |

Base em servidor recém-iniciado (`bench_nomtp.jsonl`, MTP ligado, mesmos textos das A/B da seção 3): N=1 283,8 tok/s, passo 6,90 ms, aceitação 0,958, 91 %/174 W e 90 %/162 W. N=4 643,0 tok/s, 167,4 por pedido, passo 11,65 ms, aceitação 0,948, 84 %/188 W e 85 %/176 W.

Sem orçamento, 4 pedidos dão 2,3 a 2,4 vezes um pedido, não 1,7 vez. O passo de 17 ms e os ~436 tok/s do BRIEF só aparecem com orçamento (seção 3d). O uso das GPUs com 4 slots fica em 78-88 %, não em 60 %.

md5 com N=4: nenhum dos 4 pedidos coincide com o pedido sozinho em nenhuma das 3 corridas. Entre a 1ª e a 2ª corrida nenhum se repete. Entre a 2ª e a 3ª repetem os pedidos 1 e 3 (b3094ac1, 44672185) e o 2 da 3ª (34a6874f) coincide com o das corridas em servidor novo. O texto de N=4 diverge do pedido sozinho logo no começo (caractere 1, 2, 17 e 71 de ~7000).

## 3. A/B (N = 1 e N = 4)

Servidores recém-iniciados, mesmos 4 prompts, mesma sequência de pedidos (4 sozinhos no slot 0, N=1, N=4). Base = `bench_nomtp.jsonl` (MTP ligado, ver seção 1).

| corrida | N=1 tok/s | N=1 passo | N=4 tok/s total | por pedido | N=4 passo | N=4 GPU0 | N=4 GPU1 | md5 vs base |
|---|---|---|---|---|---|---|---|---|
| base | 283,8 | 6,90 ms | 643,0 | 167,4 | 11,65 ms | 84 % / 188 W | 85 % / 176 W | |
| a. MTP desligado | 180,0 | 5,56 ms (1 token) | 415,1 | 104,8 | 9,54 ms (1 token por slot) | 75 % / 170 W | 78 % / 160 W | diferente (sozinho e N=4) |
| b. MTPMERGE=0 | 283,5 | 6,91 ms | 662,7 | 172,9 | 11,28 ms | 88 % / 194 W | 90 % / 182 W | idêntico (sozinho e N=4) |
| c. SPECSAMPLING=greedy | 282,9 | 6,92 ms | 662,7 | 172,8 | 11,29 ms | 88 % / 193 W | 86 % / 182 W | idêntico (sozinho e N=4) |

- a. Sem MTP o passo de 1 token por slot também cresce de 5,56 para 9,54 ms com 4 slots (+3,98 ms, 1,72 vez). O crescimento não é do MTP: é do lote de 4 sequências no alvo. O MTP custa 1,34 ms por passo com N=1 e 2,11 ms com N=4. Com 4 slots e sem MTP a thread principal cai para 82 % de CPU.
- b. Merge desligado: N=4 643,0 -> 662,7 tok/s (+3,1 %), passo 11,65 -> 11,28 ms. N=1 sem mudança (283,8 -> 283,5). Uma corrida de cada, sem repetição.
- c. O script desliga o merge sozinho com greedy (`LLAMA_MTP_MERGE=0`). Os números e os md5 são os de b, e a aceitação é a mesma (draft_n idênticos). A temperatura 0 o modo do rascunho não muda nada, o ganho de c é o do merge desligado.
- d. Chat, servidor da base, `--n 1,4`, sem e com `--budget 28672` (o log confirma "backend sampling is not compatible with reasoning budget"):

| | N=1 tok/s | N=1 passo | N=4 tok/s total | por pedido | N=4 passo | N=4 GPU0 | N=4 GPU1 |
|---|---|---|---|---|---|---|---|
| chat sem orçamento | 252,4 | 7,20 ms | 510,6 | 147,0 | 12,40 ms | 82 % / 176 W | 76 % / 166 W |
| chat com orçamento | 235,7 | 7,69 ms | 437,8 | 124,0 | 14,68 ms | 69 % / 159 W | 72 % / 149 W |

  O orçamento custa +0,49 ms por passo com N=1 e +2,28 ms com N=4 (437,8 contra 510,6 tok/s, -14 %). O md5 com N=1 é o mesmo com e sem orçamento (c5627669), o que apoia a equivalência entre candidatos top-64 e vocabulário inteiro a temperatura 0. Com N=4 os textos diferem e terminam em tamanhos diferentes (o chat para no fim da resposta, 1026 a 1630 tokens), então o tok/s de N=4 compara textos diferentes.
- e. Pinagem: não deu para medir. `pin_server.sh` (PID 8376) reaplica a cada 3 s thread principal -> CPU 14 e todas as outras -> CPU 15 em todo `llama-server`, e desfaria qualquer `taskset -p` por TID. Não foi parado. Com ele ativo a situação já é "thread principal sozinha numa CPU lógica", e o que se mede é: CPU 15 (irmã de hyperthread) com 6-8 % de ocupação, thread principal com 7-10 trocas involuntárias por segundo, iguais com N=1 e N=4 (tabela da seção 2). Nada indica disputa que cresça com N, mas a variante "outras threads em outro núcleo físico" fica sem medida.

## 4. Contadores (servidores com chaves de depuração, números de velocidade inválidos)

Chaves conferidas no fonte: `GGML_META_DEBUG_REBUILD` (`ggml-backend-meta.cpp:2850`, linha META_CALL por cálculo de grafo na meta, e `:3584`, META_TIME com o tempo de parede do cálculo, até 4000 linhas cada), `LLAMA_GRAPH_REUSE_WHY` (`llama-graph.cpp:108`, `:1397`, `:1755`, `qwen4exp.cpp:959`, motivo da falha de reuso), `GGML_CUDA_GRAPH_STATS` (`ggml-cuda.cu:3960`, CGSTATS acumulado a cada 5000 chamadas), `LLAMA_HOST_TIME` (`llama-context.cpp:2016-2021`, médias acumuladas, =1 ubatches até 8 tokens, =2 acima de 8), `LLAMA_KPOOL_TIMING` (`llama-memory-hybrid-idx.cpp:1022`). Janela estável = todos os slots gerando (sem prefill). Passos = cálculos do grafo do alvo (6840 nós). O contexto do MTP é o grafo de 172 nós (171 no segundo grafo com merge desligado). Os grafos de 6980-7200 nós são de prefill e ficaram fora.

| por passo | N=1 merge 1 | N=4 merge 1 | N=1 merge 0 | N=4 merge 0 |
|---|---|---|---|---|
| alvo, cálculo reaproveitado (tempo de parede, inclui esperar a GPU) | 0,99 x 5447 us | 0,95 x 8314 us | 0,98 x 5447 us | 0,97 x 8369 us |
| alvo remontado | 0,010 x 14053 us = 135 us | 0,046 x 16078 us = 744 us | 0,016 x 14955 us = 237 us | 0,032 x 15585 us = 503 us |
| chamadas do MTP | 1,00 (21 % remontadas) | 1,65 (96 % remontadas, 499 us cada) | 2 (formas fixas) | 2 (formas fixas) |
| tempo do MTP | 71 us | 813 us | 64 us | 141 us |
| REUSE_FAIL params (n_tokens muda) | 0,20 | 1,55 | 0,01 | 0,003 |
| REUSE_FAIL mask (n_kv muda) | 0,016 | 0,043 | 0,022 | 0,110 |

- Com merge e 4 slots o lote do MTP sai em 1,65 ubatches por passo (2 ubatches em ~65 % dos passos) e quase sempre remontado. As transições vistas: 8 -> 3, 3 -> 12, 12 -> 8, 8 -> 2 tokens.
- CGSTATS na janela inteira de cada grupo (inclui as transições): N=1 156 chamadas de grafo CUDA por passo, 1,07 capturas e 1,26 passadas diretas por passo. N=4 184 chamadas, 13,9 capturas e 19,8 passadas diretas por passo. Linha "CUDA graph executables adopted: 2000 (updates that had to instantiate again: 1215)".
- HOST_TIME=1 (ubatches até 8 tokens): intervalo entre ubatches 582 us com N=1 e 1616 us com N=4, montagem 180 e 348 us em média, 73 de 500 e 291 de 1000 ubatches remontados.
- HOST_TIME=2 (acima de 8 tokens, só existem com N=4, lote do MTP de 9 a 12): 51 por segundo, 35 % remontados, montagem 190 us em média, lançamento 418 us.
- LLAMA_KPOOL_TIMING: `set_input_kpool` 1,2-2,3 us por chamada com N=1 e 8,3-9,9 us com N=4 (n_pool 1344-1984). Desprezível.

## 5. Perfil da thread principal e nsys

perf (`sudo -n perf` funcionou), servidor da base, 12 s por ponto, `prof_base_1.txt` e `prof_base_4.txt`. Passos no registro: N=1 3802 tokens em 13,27 s com aceitação 0,959 = 146 passos/s (6,84 ms). N=4 9960 tokens com aceitação 0,98 = 95 passos/s (10,5 ms). A aceitação dessas gerações longas (7840 e 5040 tokens) é mais alta que a da base.

| | N=1 | N=4 |
|---|---|---|
| CPU da thread principal | 99,2 % | 99,6 % |
| libcuda (self, quase tudo espera ativa) | 81,1 % | 79,5 % |
| vdso clock_gettime (self) | 8,0 % | 8,2 % |
| libc / ggml-base / libllama / ggml-cuda (self) | 4,4 / 2,8 / 1,3 / 1,1 % | 4,2 / 3,6 / 1,7 / 1,2 % |
| servidor / common (self) | 0,08 / 0,07 % | 0,13 / 0,05 % |
| cudaEventSynchronize dentro de ggml_cuda_ar_allreduce (inclusivo) | 74,3 % | 74,2 % |
| cudaStreamSynchronize (inclusivo) | 8,0 % | 8,6 % |
| espera por passo (soma das duas) | 5,6 ms | 8,7 ms |
| host fora de espera por passo | 1,2 ms | 1,8 ms |

`common_sampler_sample`, `common_sampler_clone`, `process_token`, `memmove` e a montagem de grafo ficam abaixo de 0,15 % de self cada nos dois pontos. O maior self fora da libcuda é `ggml_backend_meta_get_split_state` (1,0 e 1,1 %). As bibliotecas não têm frame pointer: a pilha quebra acima de `ggml_backend_sched_compute_splits` e o inclusivo das funções do servidor e do llama não é medível.

nsys (`nsys_ms.sh`, `--cuda-graph-trace=graph`, janela de 2 s depois do prefill, `nsys_ms_n1.txt` e `nsys_ms_n4.txt`). Sob o nsys o passo foi 7,30 ms (N=1) e 13,25 ms (N=4). Por passo:

| | N=1 GPU0 | N=1 GPU1 | N=4 GPU0 | N=4 GPU1 |
|---|---|---|---|---|
| ocupada (união) | 86,4 % = 6,31 ms | 85,7 % = 6,26 ms | 71,6 % = 9,49 ms | 68,7 % = 9,10 ms |
| grafos | 74,7 % = 5,45 ms | 75,3 % | 57,7 % = 7,65 ms | 57,4 % |
| kernel do all-reduce | 11,5 % (10,1 us cada) | 10,2 % (9,0 us) | 10,3 % (17,1 us cada) | 7,6 % (12,7 us) |
| parada em lacunas > 200 us | 6,2 % (0,9 por passo, ~0,5 ms cada) | 9,2 % | 22,1 % (3,1 por passo, ~0,96 ms cada) | 25,1 % |
| trecho de grafo entre all-reduces, mediana | 52,8 us | 53,3 us | 84,1 us | 83,7 us |

Chamadas da API CUDA na thread principal por passo (N=1 -> N=4): cudaStreamSynchronize 145 -> 503, cudaLaunchKernelExC (lançamento direto, fora de grafo CUDA) 13 -> 342, cudaLaunchKernel 173 -> 272, cudaGraphLaunch 174 -> 159 (tempo 1,0 -> 2,9 ms por passo), cudaGraphInstantiate 0,25 por passo com N=4. Nas lacunas > 200 us de N=4 (453 ms em 2 s) só 127 ms são chamadas da API, o resto é CPU do host. Houve 5 cudaMallocHost (3 ms) dentro da janela de N=4.

Conta do crescimento (supondo que o rastreio não muda a duração dos kernels, inferência): passo de produção 6,90 -> 11,65 ms. GPU0 ocupada 6,31 -> 9,49 ms (+3,18 ms: grafos +2,2, all-reduce +0,5, kernels diretos ~+0,5). GPU parada 0,59 -> 2,16 ms (+1,57 ms).

## 6. Achado de correção: a saída de um slot depende dos outros slots

`kv_residual_test.py` em servidor recém-iniciado (`kv_residual_test.out`): prompt 0 no slot 0 deu a90c7e81. Depois o prompt 1 no slot 1 (que deixa suas células no KV unificado, `--no-cache-idle-slots`). Depois o prompt 0 de novo no slot 0 deu 82911e9f (diverge no caractere 40), e no slot 2 também 82911e9f. 82911e9f é exatamente o md5 "sozinho" do servidor da base, que tinha atendido outros pedidos antes. A temperatura 0, células de outra sequência no cache mudam a saída. Por isso:
- "md5 de N=4 igual ao do pedido sozinho" não serve de critério. Comparar só corridas com o mesmo histórico de pedidos desde o início do servidor. Nas 3 corridas em servidor novo (base, b, c) os md5 de N=4 foram idênticos.
- O BRIEF atribuía a diferença ao kernel que depende do tamanho do lote. O teste mostra que só as células residuais já bastam. O efeito do tamanho do lote não foi isolado.
- Toda mudança que mexa em n_kv ou no arredondamento do cache pode mudar o md5.

## 7. Candidatos do BRIEF (atualização das 20:40)

- (a) MTP com forma variável e 2 ubatches: **confirmado.** N=4 com merge: 1,65 ubatches do MTP por passo, 96 % remontados, ~0,81 ms por passo, contra 1,00 e 0,07 ms com N=1. Com merge desligado o MTP cai para 0,14 ms por passo e a vazão sobe de 643,0 para 662,7 tok/s (+3,1 %, md5 idêntico).
- (b) mais trabalho de GPU com 8 tokens: **confirmado, é a maior parcela.** Grafos da GPU0 5,45 -> 7,65 ms por passo, trecho entre all-reduces 53 -> 84 us. Sem MTP o passo de 1 token por slot vai de 5,56 para 9,54 ms. Que kernels crescem (experts do MoE, IQ3_S fora do mmvq, estados GDN) não foi medido: o rastreio por grafo não mostra kernels.
- (c) trabalho serial por slot no host: **refutado como causa principal sem orçamento.** Host fora de espera 1,2 -> 1,8 ms por passo (+0,6 ms). Os símbolos do amostrador, do clone e do `process_token` ficam abaixo de 0,15 %. As sincronizações de fato crescem como a leitura previa (145 -> 503 cudaStreamSynchronize por passo, previsão ~160 e ~650), mas custam ~0,2-0,3 ms por passo. **Com orçamento é confirmado:** +2,28 ms por passo com N=4.
- (d) threads no mesmo núcleo físico: **indeterminado** (A/B impedido pelo `pin_server.sh`). Indícios contra: CPU 15 com 6-8 % e 7-10 trocas involuntárias/s, iguais com N=1 e N=4.
- (e) degraus de n_kv mais frequentes: **confirmado, parcela média.** Remontagens do alvo 0,010 -> 0,046 por passo (0,032 com merge desligado), 14-16 ms cada: 0,14 -> 0,74 ms por passo (0,50 com merge desligado). REUSE_FAIL de máscara 0,016 -> 0,043-0,110 por passo.

**Contradições com as leituras de código:** sem orçamento o passo de 4 slots é 11,7 ms, não 17. O uso das GPUs é 78-88 %, não 60 %. O host serial por slot (C1 do relatório do host) pesa pouco. O md5 varia sobretudo por células residuais de outros slots, não só pelo kernel escolhido pelo tamanho do lote.

## 8. O que mudar no código, em ordem

1. **Orçamento de raciocínio sem o vocabulário inteiro fora do estado FORCING** (ideia C2 do relatório do host). Ganho medido como teto: 437,8 -> 510,6 tok/s com N=4 (+16,6 %) e 235,7 -> 252,4 com N=1 (+7 %), que é o endpoint de chat sem orçamento. Risco a temperatura 0: baixo, md5 igual com N=1 com e sem orçamento. Falta provar empates no top-k e o consumo do gerador a temperatura > 0.
2. **MTP de forma estável com N > 1**: desligar o merge quando mais de um slot gera, ou ubatch único (`split_simple` no `hybrid_idx` do MTP) com cache de grafo por forma. Ganho medido: +3,1 % com N=4 (merge desligado), 0 com N=1. Teto inferido pelos contadores: ~0,8 ms por passo (~7 %). Risco a temperatura 0: nenhum para desligar o merge (md5 idêntico medido). O ubatch único não muda o lote do alvo, md5 a conferir.
3. **Remontagem do alvo nos degraus de n_kv com N > 1** (passo de arredondamento maior, ou captura imediata no decode com reaproveitamento dos executáveis): ~0,5-0,6 ms por passo com N=4 pelos contadores (~5 %, inferência). Risco a temperatura 0: real, n_kv muda a saída (seção 6). Exige md5 e QA 977K.
4. **Lançamentos diretos e sincronizações**: 342 lançamentos fora de grafo CUDA e 503 cudaStreamSynchronize por passo com N=4. Parte some com o item 2. Ganho estimado 0,2-0,5 ms (inferência). Risco: nenhum se o sinal de "nada submetido" cobrir toda submissão.
5. **Kernels com 8 tokens (a maior parcela, +2,2 ms de grafos por passo)**: precisa de perfil por kernel (rastreio por nó só em janela curta, ou ncu) antes de qualquer mudança. Ganho e risco indeterminados.
6. Clone do amostrador (C1b): custo abaixo da resolução do perfil (< 0,15 %). Não priorizar por velocidade.

## 9. O que não deu para medir

- Pinagem por TID (3e): `pin_server.sh` desfaz a cada 3 s, não foi parado.
- Inclusivo das funções do servidor e do llama no perf: sem frame pointer.
- Divisão do trabalho de GPU por kernel: só rastreio por grafo, como pedido.
- Contexto 977K, temperatura 1: fora do escopo desta rodada.
- O aviso "ctx_dft pos_max=1717 < N-1=1721 ... Drafts may degrade" sai uma vez por prompt com merge ligado e nunca com merge desligado. A aceitação foi idêntica nos dois modos. Não investigado.

## 10. Arquivos

Scripts: `$MODELS_DIR/qwen4/opt/multislot/ms_bench.py`, `ms_run.sh`, `ms_prof.sh`, `README.md`, este `measurements.md`. Originais: `$MODELS_DIR/qwen4/results/multislot/ms_bench.py.orig`, `ms_run.sh.orig`, `ms_prof.sh.orig`.

Em `$MODELS_DIR/qwen4/results/multislot/`:
- validação: `validate_fields.sh`, `validate_completion.json`, `validate_chat.json`, `run_base.out`, `bench_base.jsonl`, `bench_base_t0.{jsonl,out}` (600 tokens, descartada)
- base: `server_base.log`, `bench_base2k.{jsonl,out}`, `bench_base2k_r2.{jsonl,out}`, `bench_base_text.{jsonl,out}` (com texto)
- chat (d): `bench_chat_nobud.{jsonl,out}`, `bench_chat_bud.{jsonl,out}`
- A/B: `run_nomtp.out`, `server_nomtp.log`, `bench_nomtp.jsonl` (rótulo errado: MTP ligado, é a base em servidor novo), `run_nomtp2.out`, `server_nomtp2.log`, `bench_nomtp2.jsonl`, `serve_tensor_nomtp.sh` (MTP desligado de fato), `run_merge0.out`, `server_merge0.log`, `bench_merge0.jsonl`, `run_greedy.out`, `server_greedy.log`, `bench_greedy.jsonl`
- contadores: `counters_bench.sh`, `counters_analyze.py`, `counters_window.py`, `run_cnt{A,B,C}.out`, `server_cnt{A,B,C}.log`, `cnt_{A,B,C}_n{1,4}.{jsonl,out}`, `cnt_{A,B,C}_marks.out`, `bench_cnt{A,B,C}.jsonl`
- perfil: `prof_base_{1,4}.{txt,data}`, `prof_base_{1,4}_record.txt`, `prof_run_base_{1,4}.out`, `prof_bench_base_{1,4}.{jsonl,out}`
- nsys: `nsys_ms.sh`, `nsys_ms.out`, `server_nsys.log`, `nsys_ms_n{1,4}.{nsys-rep,sqlite,txt}`, `nsys_bench_n{1,4}.{jsonl,out}`
- correção: `kv_residual_test.py`, `kv_residual_test.{out,json}`, `run_kvres.out`, `server_kvres.log`, `bench_kvres.jsonl`

## 11. Estado final

Nenhum `llama-server` meu rodando (todos parados com SIGINT, cada um saiu em menos de 25 s). Nenhum nsys rodando. nvidia-smi às 20:57: GPU0 1 MiB, 0 %, 56 W. GPU1 1 MiB, 0 %, 53 W. Nenhuma linha "NVRM: Xid" no log do kernel desde o início do dia. Nenhuma queda nem travamento. `pin_server.sh` (PID 8376) continua rodando como estava.
