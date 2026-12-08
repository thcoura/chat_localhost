# Caminho do host num passo de geração com N slots (leitura de código)

Relatório do subagente de leitura de código, 2026-12-07. Nada foi medido: todo custo citado é inferência do código.
Fork $MODELS_DIR/qwen4/llama-p2p, HEAD 01ab639d1.

## 1. Veredito

Pela leitura do código, o rascunho e a verificação dos N slots já vão em lote: 1 decode do MTP e 1 decode do alvo por
passo, o do alvo num só ubatch. O que cresce com N no host é o trabalho serial por slot nas duas fronteiras de grafo de
cada passo, e esse trabalho nunca se sobrepõe à GPU. Ele inclui a amostragem de cada linha (~6 chamadas a
`llama_context::synchronize` por linha), o clone do amostrador, as cópias de linha do MTP, o `process_token` e o envio.

Três fatores se somam a isso:
- nas corridas com orçamento de raciocínio, a amostragem do vocabulário inteiro na CPU,
- todas as threads do servidor presas a um núcleo físico (CPUs 14 e 15 são irmãs de hyperthread),
- provavelmente, o rascunho do MTP com número de tokens variável a cada passo com `LLAMA_MTP_MERGE=1`, que força
  reconstrução de grafo.

O crescimento do tempo ocupado da GPU (MoE com 2N tokens) é uma parcela que não é do host.

**Ressalva de interpretação.** A thread principal a 99,5 % de CPU não prova trabalho serial.
- As RTX 5080 (cc 12.0) usam o agendamento padrão do CUDA (`ggml-cuda.cu:474-477` só força spin no cc 12.1).
- Com 2 contextos e 32 CPUs lógicas, esse padrão faz espera ativa (documentação do runtime, `cudaDeviceScheduleAuto`).
- O perfil de 07/12 a 977K com 1 slot já mostrava 70 % do tempo da thread em `cudaEventSynchronize` do all-reduce e
  16 % em `cudaStreamSynchronize` (`RESULTADOS_QWEN4.md:1024-1027`).

**Ressalva de contas.**
- Com 1 slot o nsys deu placas 82-84 % ocupadas (`RESULTADOS_QWEN4.md:1028`). O passo de 7,6 ms tem então ~6,2 ms
  ocupados.
- O passo de 17 ms com 60-73 % de uso tem 10-12 ms ocupados.
- O tempo ocupado cresce 4-6 ms e o ocioso 3-5 ms. O host explica no máximo a segunda parte.
- O uso do nvidia-smi conta como ocupado o kernel do all-reduce em espera.

## 2. Mapa de um passo com N slots (todos gerando, rascunho de 1 token, configuração de produção)

Legenda:
- [1x] uma vez por passo, [Nx] uma vez por slot, [Rx] uma vez por linha amostrada (2 por slot com rascunho aceito,
  1 se rejeitado).
- BS = amostragem no backend. CPU = amostrador na CPU.

Por que o caminho CPU aparece com orçamento:
- O orçamento desliga a amostragem no backend (`common/sampling.cpp:493-497`).
- `common_sampler_init` recebe os parâmetros por referência não constante (`sampling.cpp:250`). O servidor então lê o
  valor já desligado em `server-context.cpp:2084`.
- Com isso ele chama `llama_set_sampler(ctx_tgt, slot, nullptr)` em `server-context.cpp:2096`.

| # | etapa | arquivo:linha | vezes | espera a GPU | BS x CPU |
|---|---|---|---|---|---|
| 0 | laço principal, depois `update_slots` | `server-queue.cpp:304-316` | 1x | não | igual |
| 1 | conferência de ociosidade e post de `NEXT_RESPONSE` | `server-context.cpp:3573-3597` | 1x | não | igual |
| 2 | context shift | `server-context.cpp:3781-3845` | Nx (trivial) | não | igual |
| 3 | quem gera e quem rascunha, `seq_pos_min/max`, parâmetros do rascunho | `server-context.cpp:3857-3932` | Nx | não | igual |
| 4 | `yield_to_queue` + `common_speculative_draft` | `server-context.cpp:3935-3939`, `speculative.cpp:3780-3868` | 1x | ver 4c | igual |
| 4a | catch-up adiado de todos os slots + 1 par de rascunho por slot no MESMO lote | `speculative.cpp:2409-2453`, `2101-2112` | 1x lote | não | igual |
| 4b | `llama_process(ctx_dft)`, UM decode para os N slots (n_max=1) | `speculative.cpp:2474` | 1x | não | igual |
| 4c | por slot: `common_sampler_sample(ctx_dft)`, `get_embeddings_nextn_ith`, candidatos, accept, `result_q` | `speculative.cpp:2485-2553` | Nx | a 1a chamada espera o MTP | igual (o MTP tem `backend_chains` próprios, `2019-2032`) |
| 5 | `seq_rm` no MTP (indexado, `llama-kv-cells.h:313-330`) | `server-context.cpp:3942-3987` | Nx | não | igual |
| 6 | `handle_last_sampled_token`, 2 tokens por slot, todos com saída | `server-context.cpp:3990-3992`, `631-684` | Nx | não | igual |
| 7-9 | prompts pendentes, `render`, `n_remaining` | `4002+`, `3655`, `4700-4712` | trivial | não | igual |
| 10 | `llama_process(ctx_tgt)`, UM decode de 2N tokens | `server-context.cpp:4714` | 1x | não | igual |
| 10a | `split_equal(n_ubatch, !unified, n_rs_seq+1)`, n_rs_seq=1. Com 2 tokens em todos os slots sai 1 ubatch | `llama-memory-hybrid-idx.cpp:211`, `llama-batch.cpp:724-880`, `common.h:418-428` | 1 ubatch | não | igual |
| 11 | `LLAMA_MTP_EARLY`: `common_speculative_process` antes do sync | `server-context.cpp:4715-4717` | 1x | sim (11c) | igual |
| 11b | por slot: H2D de 1 linha, pares adiados (sem decode, n_tokens <= 8) | `speculative.cpp:2243-2295`, `llama-context.cpp:1825-1835` | Nx | evento | igual |
| 11c | por slot: D2H de 1 linha (a 1a espera o alvo) | `speculative.cpp:2381-2386`, `llama-context.cpp:1812-1823` | Nx | sim | igual |
| 11d | janela do KV do MTP | `speculative.cpp:2328-2358` | Nx | não | igual |
| 12 | `llama_synchronize(ctx_tgt)` | `server-context.cpp:4720` | 1x | sim | igual |
| 13 | fim do yield, espera a worker (2 yields por passo) | `server-queue.cpp:248-256` | 2x | condvar | igual |
| 16a | `common_sampler_clone` | `server-context.cpp:4961`, `sampling.cpp:589-601` | Nx | não | BS: k entradas. CPU: ~3 MB (cur de 248K x 12 B) por slot |
| 16b | `sample_and_accept_n` (temp 0) ou `_rejection` (temp > 0) | `server-context.cpp:4978-4982`, `sampling.cpp:763-913` | Rx | não | ver 16c |
| 16c | `common_sampler_sample`: `llama_synchronize` + 3 getters em `set_logits` + contagem + `sampled_token`, cada um com `ctx->synchronize()` | `sampling.cpp:679-713`, `137-185`, `llama-context.cpp:5333-5404` | Rx | não | BS: k candidatos, token já sorteado. CPU: `cand_need=0` por causa do rbudget (`sampling.cpp:214`), logits de 248K buscados da GPU, cadeia inteira |
| 16d | ramo de checkpoint (não roda: RS com rascunho 1) | `4989-5020` | 0 | | |
| 16e | accept: D2H de 1 linha se rejeitado | `5027`, `speculative.cpp:2578-2602` | Nx(1-a) | sim | igual |
| 16g | `to_piece`, `process_token`, `send_partial_response` com `notify_all` | `5063-5084`, `2154-2281`, `2365-2406`, `server-queue.cpp:497-509` | Rx | não | igual |
| 17 | o próximo grafo (MTP) só sai em 4b do próximo `update_slots` | | | | |

Parse do chat e JSON/SSE rodam na thread HTTP de cada pedido (`server-queue.cpp:586`, `server-task.cpp:999-1004`).
Cada `notify_all` acorda todos os leitores HTTP.

**Contagens por passo para o lado do backend:**
- Alvo: 1 `llama_process`, 1 ubatch de 2N tokens, forma constante.
- MTP: 1 `llama_process` com N pares de saída + catch-up sem saída. O total vai de 2N a 3N tokens e varia com as
  aceitações do passo anterior.
- `flush_deferred` extra: 0 em regime.
- `synchronize()`: ~7N no MTP e ~6(1+a)N no alvo, ou seja ~18N por passo. Cada um percorre o sched principal e o de
  cada lane estacionada (`llama-context.cpp:1091-1096`). Cada sched chama o meta, que faz `cudaStreamSynchronize` em
  cada GPU (`ggml-backend-meta.cpp:2828-2833`, `ggml-cuda.cu:3230-3236`). São ~8-10 `cudaStreamSynchronize` por chamada
  (inferência).
- Esperas de evento de h_nextn: 2N + N(1-a).
- `yield_to_queue`: 2.

## 3. Causas candidatas, em ordem (todas inferência, nada medido)

**C1. Trabalho serial por slot entre o fim de um grafo e o lançamento do seguinte.** As etapas 4c e 16a-16g rodam em
série, e o rascunho seguinte só é lançado depois de todos os slots passarem por 16g.
- **C1a, sincronizações em excesso.** São ~18N chamadas, cada uma com ~8-10 `cudaStreamSynchronize` ociosos de 1-2 us.
  Estimativa: 0,2-0,4 ms com N=1 e 0,7-1,5 ms com N=4.
- **C1b, clone inútil.** `smpl_save` só é lido em `5017`, num ramo que não roda nesta configuração (`use_ckpt_tgt` é
  falso, `4989-4991`). No caminho CPU o clone custa ~3 MB por slot por passo.
- **C1c, cópias de linha.** São 1 H2D + 1 D2H por slot por passo, mais 1 D2H por rejeição. Com merge, a linha baixada
  em 11c só serve para ser subida de novo no passo seguinte. `get_embeddings_nextn_ith` em 4c é lido sempre e nunca
  usado com n_max=1.
- **C1d.** `process_token`, envio e `notify_all`.
- **Como confirmar:**
  - `ms_prof.sh` em N=1 e N=4, normalizado por passo, nos símbolos `common_sampler_sample`,
    `llama_context::synchronize`, `cudaStreamSynchronize`, `common_sampler_clone`, `__memmove`, `get_h_nextn_rows`,
    `process_token`.
  - nsys (GTRACE=graph) contando `cudaStreamSynchronize` por passo e medindo as duas lacunas entre grafos.
  - Os temporizadores `t_pre_decode`/`t_post_decode` (`3558-3569`) só existem com `DEBUG_TIMINGS`, que acrescenta um
    sync. `t_sampl` não cobre o caminho especulativo.

**C2. Vocabulário inteiro nas corridas com orçamento.** O rbudget desliga BS e zera `cand_need`. Cada linha copia 248K
logits e roda a cadeia inteira (`sampling.cpp:176-181`, `723`).
- Pelo BRIEF (1 slot, 260 -> 245 tok/s) são ~0,24 ms por linha, ou ~1,8 ms por passo com N=4, mais o clone.
- O upstream só mantém BS quando o orçamento é ilimitado (release b8786, commit #21870). Com orçamento explícito segue
  desligado lá também.
- **Como confirmar:** o mesmo perfil com e sem `--budget`, olhando `set_logits`, `partial_sort` e `lazy_logits_fetch`.

**C3. Todas as threads num núcleo físico.**
- `serve_qwen4_exp.sh:54-55` aplica `taskset -c 14,15` ao processo inteiro, e `thread_siblings_list` de cpu14 é `14-15`.
- Ali ficam a thread principal (sempre executável por causa da espera ativa), a worker do yield, o pool HTTP de 31
  threads (`server-http.cpp:239`) e as threads do driver.
- Com N fluxos há N threads HTTP ativas por token, e o `notify_all` acorda todos os leitores. Uma preempção da thread
  principal atrasa o lançamento dos grafos e as ~84 esperas de all-reduce por passo.
- Precedente medido: o servidor inteiro numa CPU lógica custou -13 % na geração com 1 slot
  (`RESULTADOS_QWEN4.md:970-972`).
- **Como confirmar:** `nonvoluntary_ctxt_switches` da thread principal em N=1 e N=4 (o snapshot de `gen_host.sh` já faz
  isso), `perf sched timehist`, e A/B de pinagem com a thread principal sozinha no núcleo.

**C4. Forma do rascunho do MTP variável com merge.**
- O lote do MTP tem `deferred_n = 1+n_accepted` (`speculative.cpp:2590`) mais N pares de rascunho, total de 2N a 3N
  tokens.
- O reaproveitamento de grafo guarda um só grafo (`llama-context.cpp:2033-2040`, `3440-3442`), e a máscara depende de
  n_tokens (`llama-graph.cpp:61-70`).
- Remontagens do meta já foram medidas: ~0,8 ms no MTP e ~15 ms no grafo grande (`RESULTADOS_QWEN4.md:322-323`,
  `386-388`).
- Com a=0,9 a forma muda em ~18 % dos passos com N=1 e em ~48 % com N=4.
- `LLAMA_HOST_TIME=1` não cobre ubatches de mais de 8 tokens (`llama-context.cpp:2021`).
- **Como confirmar:** contar as linhas `META_CALL rebuild=1` de `GGML_META_DEBUG_REBUILD=1` e usar `LLAMA_HOST_TIME=2`.
  Isto é do backend.

**C5. Tempo ocupado da GPU.** O MoE faz a união dos experts de 2N tokens. Responde por 4-6 ms do crescimento. Do lado
do backend.

**Descartados ou menores:**
- `seq_rm` é indexado por sequência.
- `spec_prompt` é pulado para o MTP (`3906-3912`).
- Os 2 `yield_to_queue` por passo não dependem de N.
- Os laços de índice são desprezíveis.

**Hipóteses do BRIEF diante do código:**
- **H1 (decodes separados por slot): refutada.** São 1 decode do MTP e 1 do alvo para todos os slots, em 1 ubatch
  quando todos têm 2 tokens. O alvo só se parte em vários ubatches com contagens desiguais (`llama-batch.cpp:821-880`):
  slot sem rascunho no fim do `n_predict`, ou pedaço de prompt no lote. O upstream ainda declara o MTP paralelo "highly
  suboptimal" sem `split_equal` (PR 23269). O fork já usa `split_equal`.
- **H2 (amostragem serial por slot): confirmada na forma.** No caminho BS o custo provável são as sincronizações (C1a).
  No caminho CPU é a cadeia de 248K (C2).
- **H3 (recaptura de grafos CUDA): do backend.** Dado do host: o alvo tem forma constante e o MTP não (C4).
- **H4 (top-k na GPU e logits preguiçosos com várias sequências):** no host o caminho de candidatos é por linha e não
  depende de N. Com BS ele não é usado, e com orçamento é desligado.
- **H5 (merge não vale com várias sequências): refutada para N <= 4 com rascunho 1.** O adiamento exige lote do alvo
  com até 8 tokens (`speculative.cpp:2229`, `2181`), e 2N=8 está no limite. Quebra com N >= 5, com n_max >= 2 e N >= 3,
  ou num passo com prompt.

## 4. Correções dos primeiros candidatos

- **C1a.**
  - Mudança: early return em `llama_context::synchronize` (`llama-context.cpp:1086`) quando nada foi submetido desde o
    último sync, ou consultar as contagens antes dos ponteiros em `set_logits`.
  - Risco a temperatura 0: nenhum se o sinalizador cobrir toda submissão. Um caminho esquecido leria dado velho, então
    md5 e QA são obrigatórios.
  - Já existe: o padrão de evento no lugar de sync (`ev_h_nextn_*`, `GGML_SCHED_HOST_READ_EVENT`).
- **C1b.**
  - Mudança: calcular `use_ckpt_tgt` antes do clone e clonar só quando verdadeiro (`server-context.cpp:4961` e
    `4989-4991`).
  - Risco a temperatura 0: nenhum.
- **C2 (ideia do subagente, sem fonte).**
  - Base: o amostrador do orçamento só mexe nos logits no estado FORCING (`reasoning-budget.cpp:174-177`).
  - Mudança: calcular `cand_need` ignorando o rbudget e usar os candidatos (ou manter BS) fora do FORCING. No FORCING,
    devolver o token forçado.
  - Funções: `common_sampler_candidates_need`, `common_sampler_init`, `set_logits`, `common_sampler_sample`, e
    `server-context.cpp:2084-2097`.
  - Risco a temperatura 0: o fork já afirma que os candidatos equivalem ao vocabulário inteiro para esta cadeia
    (`sampling.cpp:160-161`). Falta provar a ordem após `top_k` com empates e o consumo do gerador a temperatura > 0.
    md5 nas corridas com orçamento.
  - Já existe: `cand_need` e `llama_get_logits_candidates_ith` com `LLAMA_TNS_TOPK=64`.
- **C1 estrutural.**
  - Mudança: dividir `post_decode` em amostrar/aceitar, depois lançar o rascunho seguinte, depois
    `to_piece`/`process_token`/envio enquanto o MTP roda.
  - Risco a temperatura 0: os tokens não mudam. O cuidado é o slot que para em `process_token`: descartar o rascunho já
    lançado e limpar o KV do MTP no release.
  - Mais adiante (ideia do subagente): passar o token sorteado no MTP direto ao lote do alvo no dispositivo.
- **C3.**
  - Mudança: thread principal sozinha num núcleo e as demais em outro (`taskset -p` por TID, ou uma opção nova).
  - Hoje não há opção no servidor para pinar threads separadamente.
  - Risco à saída: nenhum.
- **C4 (ideia do subagente, para o lado do backend).**
  - Opções: completar o lote até 3N com pares numa sequência sem uso, manter vários grafos por forma no contexto do
    MTP, ou desligar o merge com N > 1 (2 grafos de forma fixa por passo).
  - Risco a temperatura 0: o preenchimento numa sequência separada é mascarado na atenção do KV unificado, mas é
    preciso conferir as células do KV do MTP e o `n_seq_max`.

## 5. O que não deu para determinar

- O custo real de um `cudaStreamSynchronize` ocioso nesta máquina e quantas lanes têm sched de fato (inclusive no
  contexto do MTP).
- A granularidade de `lazy_logits_fetch` (todas as linhas ou uma por vez) e o custo dessa cópia com o vocabulário
  dividido entre as GPUs.
- O custo de uma mudança de forma do MTP neste HEAD, com cache de slots do meta e `GGML_CUDA_GRAPH_ADOPT_MS`.
- Se há partes do grafo no backend de CPU (por exemplo `get_rows` de `tok_embd`) e quantas threads do threadpool
  disputam as CPUs 14 e 15.
- O custo de `common_chat_session::feed` por token com raciocínio longo.
- A parada de ~4,5 s na troca de pedido:
  - Com o KV unificado, as células de cada slot ficam intercaladas em trechos de 1-2 células.
  - O salvamento escreve um intervalo por trecho por camada (`llama-kv-cache.cpp:2531-2560`, `2701-2760`).
  - O escritor de buffer adia as cópias e as faz com `tensor_get_n` (`llama-context.cpp:3883-3895`).
  - Não foi verificado se o `tensor_get_n` do meta agrupa esses intervalos.
- A divisão real dos 17 ms entre GPU ocupada e host. Só um nsys de N=4 resolve.

## Fontes citadas

- llama.cpp PR 23269: https://github.com/ggml-org/llama.cpp/pull/23269
- llama.cpp issue 12968: https://github.com/ggml-org/llama.cpp/issues/12968
- release b8786: https://newreleases.io/project/github/ggml-org/llama.cpp/release/b8786
- release b8590: https://newreleases.io/project/github/ggml-org/llama.cpp/release/b8590
