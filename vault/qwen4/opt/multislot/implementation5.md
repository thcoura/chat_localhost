# Implementação, rodada 5 (etapas B2 e C): geração sobreposta ao prefill, estouro de contexto, MTP com 4 agentes (2026-12-08 01:35 a 02:12)

Veredito: progresso sim. Cenário F1.4 com teto k=1, base -> novo (binário final `bin_wip_t64_ur`): agente gerando durante o prefill de outro 16,8 -> 23,2 tok/s (21,5 / 24,6 / 23,5), prefill de quem chega 4524 -> 6258 tok/s, GPU0 74 % 218 W -> 91 % 288 W, GPU1 93 % 201 W -> 99 % 266 W, pico de VRAM 15554 MiB igual. O1 não atingido (6258 contra ~9100, 69 % do solo). O3 não atingido (23,2 contra 25 tok/s, 93 % do alvo). Com 4 agentes chegando juntos (ms_full, tudo ligado) o prefill agregado foi de 6071 para 7654 tok/s.

Base de todas as medidas: `serve_qwen4_tensor.sh` (PORT=8081 UB=512 LANES=4), `LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1`, temperatura 0. No cenário também `LLAMA_LANE_MIXED=1 LLAMA_MTP_PROMPT_TAIL_SEQ=1 LLAMA_MIXED_ASYNC=1 LLAMA_SERVER_PROMPT_ORDER=1 LLAMA_SERVER_GEN_PROMPT_UB=1`. Bases guardadas não foram repetidas.

## Item 1: geração sobreposta ao prefill nas placas

Mecanismo confirmado pela leitura do código, com uma correção ao que a rodada 4 disse:
- Cada lane é um backend meta próprio (`ggml_backend_dev_init` em `llama-context.cpp:528`), com `comm_init` próprio (`ggml-backend-meta.cpp:2629`) e portanto um pipeline de all-reduce próprio por lane (`ggml-cuda.cu:1679`). O anel não é dividido entre lanes. A redução "de duas chamadas atrás" que o host espera é a do próprio grafo de geração na lane 0, não a do prompt.
- As reduções do ubatch de geração (8 tokens, menos de 1 MB) vão pelo caminho do kernel (`split_ok` exige 1 MB ou mais), que chama `ggml_cuda_ar_acquire_slot` e faz `cudaEventSynchronize` na redução que usou a vaga por último.
- Na placa, cada subgrafo da geração espera, pelos eventos de lane da meta (`ggml-backend-meta.cpp:3423-3490`), o subgrafo do prompt da outra lane que tocou por último o mesmo tensor de estado (KV inteiro da camada, estado recorrente, tabelas de pools). A redução da geração na camada L só termina depois do prompt na camada L.
- Juntos: a espera do host vira espera pelo prompt em voo. O host só termina de lançar a geração da iteração i+1 quando o prompt da iteração i está quase no fim, e só então lança o prompt i+1. Prompt e geração andam em série e só um ubatch de prompt fica na placa por vez.

Dependência real e artefato:
- Real: a geração de cada sequência precisa das próprias células e linhas de estado já escritas pelos passos anteriores dela (mesma lane, ordem do fluxo) e da própria tabela de pools. O prompt de outra sequência escreve só células, linhas de estado recorrente e pools dessa sequência. Não há dado em comum entre as duas.
- Artefato 1: a ordem por tensor entre lanes. O KV de uma camada é um tensor só para todas as sequências, então a geração espera o prompt camada a camada embora as células sejam disjuntas. Ela foi mantida (é a opção segura: as linhas de preenchimento da tabela compacta são escritas por qualquer lane e não analisei corrida nelas).
- Artefato 2: a espera do host na vaga do anel. Ela só protege o buffer e os inteiros de chegada da vaga, e isso pode ser garantido na placa. Este foi o removido.

Mudança (commits 82dec3050 e 2e03d910c, `ggml/src/ggml-cuda/allreduce.cu`, caminho do kernel em `ggml_cuda_ar_allreduce`, chave `GGML_CUDA_AR_KERNEL_GPU_WAIT=1`, padrão desligado):
- Na reutilização de uma vaga, o fluxo de cada placa espera (`cudaStreamWaitEvent`) os eventos de fim do último usuário da vaga nas duas placas, em vez do host esperar. Todas as esperas das duas placas são enfileiradas antes de qualquer gravação da chamada (uma espera se liga à gravação vigente no momento em que é enfileirada).
- Refinamento depois da validação: quando a chamada anterior do mesmo pipeline também foi do caminho do kernel, as esperas são implícitas e não são enfileiradas (N roda depois de N-1 no mesmo fluxo, N-1 só termina depois de ver o sinal N-1 do par, que o par escreve depois de terminar N-2). Motivo medido: com as esperas entre placas em toda chamada, a geração de um pedido a 977K caiu de 262,9 para 256,3 tok/s (t63). Com o refinamento, 263,0 (t64).
- Mesmo kernel, mesmos dados. É mudança de escalonamento.
- Não usei o anel separado de vagas pequenas sugerido: com um pipeline por lane ele não muda nada, porque a geração já não divide anel com o prompt. Custo de VRAM da mudança: zero.

Medidas (cenário F1.4, k=1):

| corrida | binário | gerando durante, por agente | prefill de quem chega | TTFT | maior pausa | GPU0 / GPU1 na janela | pico de VRAM | md5 |
|---|---|---|---|---|---|---|---|---|
| base guardada | t54 | 15,6 / 17,8 / 17,0 | 4524 | 50,3 s | 0,218 s | 74 % 218 W / 93 % 201 W | 15554 MiB | 2a89d663, d311664c, 20acf225, 71f5944d |
| primeira versão | t61 | 22,1 / 24,5 / 23,5 | 6251 | 36,4 s | 0,172 s | 92 % 285 W / 99 % 264 W | 15554 MiB | quem chega e slot 1 iguais, slots 0 e 2 diferem por chegada (classe i) |
| final | t64 | 21,5 / 24,6 / 23,5 | 6258 | 36,4 s | 0,173 s | 91 % 288 W / 99 % 266 W | 15554 MiB | os 4 idênticos à base |

- Antes da chegada os três geram a 150,0 / 166,8 / 152,0 tok/s, igual à base (GPU ~96 % ~196 W / ~95 % ~171 W): a chave não custa nada na geração pura.
- Os 4 md5 idênticos à base na corrida final confirmam que nenhum valor mudou.
- k para 25 tok/s: k é inteiro e k=1 é o menor teto que não zera o prompt. Com k=1 a iteração dura 514 / 6258 = 82 ms e cada agente avança 1,9 token por iteração, logo 23,2 tok/s. Qualquer k maior alonga a iteração. Nenhum k inteiro chega a 25, por isso a segunda corrida não foi feita.

## Item 2: remontagem dos grafos de prompt no lote misto

- Sem corrida nova. Usei o rastreio UBT guardado (`results/multislot/arrfixubt_ubt.txt`, rodada 4), que tem os prefills sozinhos dos três primeiros agentes e o prefill misto do quarto.
- Remontagens de ubatches de 512 por posição dentro da própria sequência:

| ubatches da sequência | slot 0 sozinho | slot 1 sozinho | slot 2 sozinho | 4º no lote misto |
|---|---|---|---|---|
| 0-99 | 100/100 | 100/100 | 100/100 | 91/100 |
| 100-199 | 64/100 | 68/100 | 63/100 | 54/100 |
| 200-299 | 39/100 | 45/100 | 43/100 | 32/100 |
| 300-399 | 25/100 | 33/100 | 27/100 | 23/100 |

- O prefill sozinho remonta igual ou mais. A frequência depende da posição dentro da sequência que faz prefill, não do lote misto nem do tamanho total do cache (ela volta a ~100 % no começo de cada sequência nova). Pela regra do item, nada a corrigir.
- O que muda no misto é só o custo: antes do item 1 a montagem caía no caminho crítico porque o host estava preso atrás do prompt. Depois do item 1 o host monta o próximo ubatch enquanto o anterior roda.
- A forma exata que muda com a posição da sequência não foi determinada (o número de pools padronizado segue o n_kv do cache inteiro quando ele cobre os pools, `kpool_pad` em `llama-memory-hybrid-idx.cpp:544`, então não é ele). Descobrir pediria uma corrida com `LLAMA_GRAPH_REUSE_WHY`, que não muda a decisão.

## Item 3: F8.2, um agente não derruba os outros

Commit e8858750e, `tools/server/server-context.cpp`, chave `LLAMA_SERVER_CTX_GUARD=1`, padrão desligado, só com KV unificado:
- `ctx_guard_admit`, chamada na admissão do prompt: recusa com HTTP 400 (`exceed_context_size_error`) o pedido cujo prompt mais o n_predict (se dado) não cabe nas células que sobram depois do que cada outro slot ativo guarda e ainda vai gerar (prompt, tokens até agora, resto do n_predict, margem de 4 por slot para o rascunho). Slots ociosos não contam: `try_clear_idle_slots` os libera quando preciso.
- `ctx_guard_drop_victim`, no estouro (`decode` devolve 1): libera um slot ocioso, senão encerra um só slot ativo (o maior sem n_predict reservado, senão o maior), com HTTP 400, apaga as células dele, tira os tokens dele do lote pendente, remapeia `i_batch` e `spec_i_batch` dos outros e repete no tamanho de lote cheio.
- A primeira versão só agia com lote de 1 token. O teste mostrou que antes disso o servidor divide o lote ao meio e o slot cujos tokens de rascunho caem fora do primeiro pedaço morre em `post_decode` ("speculative batch index 4 is not inside the current sub-batch", HTTP 500), seja qual for. A versão final age no primeiro estouro, antes de dividir.
- Teste funcional novo `opt/multislot/ctx_guard_test.py` (roda pelo `ms_full_run.sh`), servidor com `CTX=65536`:
  - A e B: prompt de 12000, n_predict 10000, continuação de uma contagem.
  - C, com A e B gerando: 24000 + 500. Recusado com 400 em 0 s (21526 células livres, 44010 reservadas).
  - D: 20000 sem n_predict. Admitido, gerou 6967 tokens e, quando o cache encheu, só ele terminou (400, "the shared context is full, this request was ended to let the others continue").
  - A e B continuaram (2701 e 2731 trechos depois do fim de D) e terminaram os 10000 tokens com 2214 números consecutivos corretos cada.
  - Resultado PASS, nenhum Xid, nenhum erro de outro slot.

## Item 4: F3.3, MTP com 4 agentes quentes em contexto cheio

- `results/multislot/serve_tensor_nomtp.sh` confere com o script atual: a única diferença é `--spec-type none` no lugar de `draft-mtp`. As chaves chegam pelo ambiente do `ms_full_run.sh`, iguais. O log do servidor não cria o contexto do MTP.
- ms_full N=4 `--ids2`, t63, mesmas chaves da base guardada:

| | MTP ligado (base guardada) | MTP desligado |
|---|---|---|
| geração com os 4 quentes | 591,9 tok/s, passo 12,60 ms | 441,9 tok/s, passo 9,14 ms |
| GPU0 / GPU1 na geração | 93 % 206 W / 93 % 189 W | 91 % 205 W / 88 % 185 W |
| prefill agregado da rodada 1 (chaves novas desligadas) | 6791 | 7365 |
| pico de VRAM | 15556 MiB | 15174 MiB |

- Decisão: o MTP fica ligado. Desligar custa 25 % da geração com 4 agentes (1 token por passo de 9,1 ms contra 1,83 por passo de 12,6 ms). O ganho de 8,5 % no prefill da rodada 1 sem MTP foi medido com as chaves do lote misto desligadas e não compensa.

## Item 5: validação do binário final `bin_wip_t64_ur`

- ms_full N=4 `--ids2` com todas as chaves novas desligadas (rodado no t63, cujo caminho desligado é idêntico ao do t64: o refinamento fica dentro do ramo da chave): os 8 md5 idênticos à base (d885f7f1, fb480d8e, 3bcdfe47, 45a50448, 97302e02, acb7900a, 8685b00d, f1cdbf2d). Geração com os 4 quentes 591,9 tok/s, passo 12,60 ms, GPU 93 % 206 W / 93 % 189 W, pico 15556 MiB. Prefill agregado 6791.
- 977K, um pedido, todas as chaves ligadas: t63 prefill 9049,6, geração 256,3 (o custo que levou ao refinamento). t64 prefill 9074,8 tok/s, geração 263,0 tok/s, md5 cc7e71c4. GPU 98 % 342 W / 100 % 326 W (50-300K), 98 % 351 W / 100 % 335 W (300-700K), 97 % 313 W / 98 % 298 W (700-977K). Pico 15544 MiB.
- state_func (`GGML_CUDA_AR_KERNEL_GPU_WAIT=1 LLAMA_SERVER_CTX_GUARD=1` contra 0, sobre o conjunto da produção de teste): 14 de 14 linhas idênticas no t63 e no t64.
- QA com 4 agentes (`ms_qa.py`), todas as chaves ligadas, t64: 10/10 agulhas, 16 códigos que não são agulhas (igual à rodada 4). Rodada 1 dessa corrida: prefill agregado 7654 tok/s (rodada 4 com as mesmas chaves menos a nova: 6069), TTFT 26,4 / 57,5 / 91,3 / 127,7 s na ordem de chegada (rodada 4: até 161,0 s), GPU no prefill 92 % 304 W / 98 % 283 W.

## Conjunto recomendado para servidor com vários agentes

- `LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1` (rodadas anteriores).
- `LLAMA_LANE_MIXED=1 LLAMA_MTP_PROMPT_TAIL_SEQ=1 LLAMA_MIXED_ASYNC=1` (rodada 4).
- `GGML_CUDA_AR_KERNEL_GPU_WAIT=1`: +38 % no prefill de quem chega e +38 % para quem gera com k=1. Custo medido: nenhum (977K 263,0 tok/s com md5 igual, geração antes da chegada igual, 0 MiB).
- `LLAMA_SERVER_GEN_PROMPT_UB=1`: prioriza quem gera (23,2 tok/s). Custo: o prompt de quem chega entra em pedaços de 514 tokens, 6258 tok/s. Com k=3 o prefill seria maior e a geração menor (inferência, não medido com a chave nova). A escolha de k segue com o usuário. Minha recomendação continua k=1.
- `LLAMA_SERVER_PROMPT_ORDER=1`: o maior prompt espera mais (rodada 4).
- `LLAMA_SERVER_CTX_GUARD=1`: nenhum agente perde o cache por causa de outro. Custo: um pedido com n_predict grande pode ser recusado enquanto os outros têm reserva. No estouro, o agente sem n_predict (ou o maior) é encerrado.
- MTP ligado (item 4).
- Observação do plano: `LLAMA_MTP_MERGE_MAX_SEQS=1` muda o texto de parte dos pedidos e ligar por padrão é decisão do usuário.

## O que ainda limita, em ordem

1. Ordem por tensor entre lanes: o passo de geração da iteração i+1 espera na placa o ubatch de prompt da iteração i camada a camada. A iteração dura o período de um ubatch de prompt (82 ms com k=1, medido), e é isso que segura quem gera em 23,2 tok/s. A dependência real não existe (células disjuntas). Tirar exige ordem por faixa de células em vez de por tensor e a análise das linhas de preenchimento da tabela compacta e das tabelas DEVTAB (mudança funda, `scheduling.md` 2b).
2. No lote misto ficam ~2 ubatches de prompt em voo (o i e o i+1 encadeados pela geração), contra 4 no prefill sozinho. Medido: 6258 tok/s, GPU0 91 % 288 W, contra 9075 tok/s, 98 % 351 W sozinho.
3. Thread principal a 97-99 % de CPU em todos os modos (medido em todas as corridas): espera ativa do CUDA e lançamentos.
4. Geração com os 4 quentes: 591,9 tok/s, passo 12,6 ms, GPU 93 % 206 W / 93 % 189 W. Limite de trabalho de GPU por passo (F4).

Estimativa honesta (inferência): no prefill com outros gerando sobra até ~45 % até o teto do solo (6258 -> ~9100), dos quais uns 10-20 % parecem alcançáveis com mais ubatches de prompt em voo sem tocar na ordem do KV, e o resto pede a ordem por faixa de células. Na geração com todos quentes as placas já estão a 93 % ocupadas e sobram talvez 5-15 % por kernels (F4). Para quem gera durante um prefill, 25 tok/s exige iteração de até 77 ms com k=1, ou seja, ~5 % a mais de velocidade no prompt, o que o item 2 da lista acima poderia dar.

## Corridas de GPU

- Item 1: 1 (t61, k=1). A corrida com o k calculado não foi feita (k=1 é o mínimo).
- Item 2: 0.
- Item 3: 2 (t62, que expôs a divisão do lote, e t63, PASS). Cada uma ~1 min com contexto de 65536.
- Item 4: 1.
- Item 5: 7 (ms_full desligado no t63, 977K no t63, state no t63, 977K no t64, cenário no t64, state no t64, QA no t64). O 977K do t63 mostrou o custo de 2,5 % na geração e levou ao refinamento, por isso 977K e state foram refeitos no t64.
- Total: 11.

## Estado final

- Binários: `$MODELS_DIR/qwen4/bin_wip_t64_ur` (final, igual ao HEAD). t61 (item 1, primeira versão), t62 (guarda com o defeito da divisão do lote, não usar), t63 (item 1 sem o refinamento + guarda final), todos em `$MODELS_DIR/qwen4/bin_wip_tNN{,_ur}`.
- Fork `$MODELS_DIR/qwen4/llama-p2p`: HEAD 2e03d910c, sobre e8858750e e 82dec3050. Árvore limpa, nada enviado. `build/` igual a `bin_wip_t64` (cmp de libllama, libggml-cuda, libggml-base, libggml-cpu, llama-server, libllama-server-impl, libllama-common).
- Nenhum `llama-server` rodando. nvidia-smi: GPU0 1 MiB, 0 %, 62 W. GPU1 1 MiB, 0 %, 56 W.
- Nenhuma linha "NVRM: Xid" desde 01:35. Swap 0. `pin_server.sh` (PID 8376) intacto. Produção, `bin_q4_t18`, `$LLAMA_UPSTREAM_DIR` e a porta 8080 não tocados.
- Anomalias: nenhuma queda, travamento ou falta de memória. O erro 500 da primeira versão da guarda foi do próprio servidor no teste com contexto de 65536, corrigido.
- Arquivos novos fora do fork: `opt/multislot/ctx_guard_test.py`, este arquivo, `results/multislot/impl5_queue.sh`.
- Dados em `results/multislot/`: `full_{arrgw1,arrfinalb,ctxg1,ctxg2,i5nomtp,i5off,i5qaonb}_n4.*`, `impl5_q977*.out`, `impl5_state*.out`, `impl5_queue*.out`. Linhas `_i3_i5on` e `_i3_i5onb` em `results/pp977.txt`, state_func de 01:59 e 02:06 em `results/state_func.txt`.
