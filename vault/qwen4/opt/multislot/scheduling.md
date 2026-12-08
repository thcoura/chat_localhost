# Escalonamento de prefill e geração com vários slots (leitura de código, 2026-12-07)

**Recomendação: antes de mexer na política de escalonamento, tirar do lote misto as três perdas fixas que o código mostra (lane 0 alternando dois grafos, busca bloqueante dos logits no meio do lote, PROMPT_TAIL desligado por qualquer slot gerando) e só então limitar os tokens de prompt por iteração a k ubatches inteiros quando houver slot gerando, tudo atrás de chaves desligadas por padrão.**

Tudo aqui é inferência do código do fork (`$MODELS_DIR/qwen4/llama-p2p`, HEAD e41dda02c) e de números já medidos em `BRIEF.md`, `measurements.md`, `implementation.md` e `RESULTADOS_QWEN4.md`. Nada foi compilado, rodado ou medido nesta leitura. As contas da seção 3 são aritmética com premissas declaradas, não medidas.

## 0. O que muda no enquadramento

- A fome de quem gera não vem de "prioridade" errada. Quem gera entra em todo lote (1 passo por iteração). O problema é a duração da iteração: hoje ~340 ms por lote misto (2042 tokens de prompt a ~6000 tok/s), dos quais o passo de geração em si custa ~11-13 ms de GPU. O resto é o prompt (~224 ms na taxa solo) mais ~115 ms de perdas fixas por iteração que o código explica em boa parte (seção 1.3).
- "Os outros slots com prompt esperam o primeiro" não é bem isso. Os prompts entram na ordem do índice do slot, a cada iteração (`iterate`, `server-context.cpp:3426-3441`, laço `for (auto & slot : slots)` sem rodízio). Quem tem o menor índice leva o lote. Um pedido novo no slot 0 toma o lote de um prefill já em curso no slot 2, que para no meio.
- Pôr a geração "numa lane própria" (opção b) não sobrepõe a geração ao prefill como o enquadramento sugere: as lanes já se ordenam por camada através do tensor inteiro do KV (seção 2b).

## 1. Como uma iteração monta e decodifica um lote misto

### 1.1 Montagem (`tools/server/server-context.cpp`)

1. `pre_decode()` marca os slots em `SLOT_STATE_GENERATING` (3857-3932), roda o rascunho MTP de todos de uma vez (3935-3939) e põe no lote, primeiro, `[amostrado, rascunho]` de cada slot gerando: `iterate(generating, ...) slot.handle_last_sampled_token(batch)` (3990-3992). Com rascunho de 1 token são 2 tokens por slot, todos com saída (`batch.add(id, sampled, pos0++, true, false)`, 674-677).
2. Depois os prompts pendentes, slot a slot na ordem do índice (4005). Cada slot para quando o lote enche: `if (!add_ok || batch.size() >= n_batch) return` (4006) e o laço de tokens `while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch)` (4465). Os tokens de prompt saem com `output = slot.need_embd()`, falso para completion. Só o último token do prompt ganha saída (4550).
3. `can_batch_with` (559-575) só separa por cabeça de decisão, `no_batching`, tipo da tarefa, tamanho de `inp_embd` e LoRA: `return task->type == other_slot.task->type && inp_embd.size() == other_slot.inp_embd.size() && are_lora_equal(lora, other_slot.lora)`. Todos os slots de completion de texto entram juntos.
4. Com 3 slots gerando e 1 em prefill: lote = 6 tokens de geração + 2042 de prompt. Um só `llama_process` por iteração (3647-3685, o lote nunca passa de n_batch).

### 1.2 Divisão em ubatches e lanes

- `llama_memory_hybrid_idx::init_batch` chama `balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0)` (`src/llama-memory-hybrid-idx.cpp:211`), não sequencial (KV unificado), cauda de 2.
- `split_equal` (`src/llama-batch.cpp:724-891`) junta as 4 sequências e avança 1 token por sequência por rodada até alguma acabar: `if (cur_idx[s] >= (int32_t) seq_set_map[cur_seq_set[s]].size()) { can_expand = false` (793). As de geração acabam com 2 tokens. Primeiro ubatch: 4 sequências x 2 = 8 tokens (6 de geração + 2 do prompt). O resto do prompt (2040) sai em ubatches de uma sequência: 512, 512, 512, 504.
- Lote misto: 5 ubatches `[8, 512, 512, 512, 504]`. Lote puro: 4 ubatches `[512 x 4]`.
- Lanes (`src/llama-context.cpp:2696-2704`): `else if (lanes && ubatch.n_tokens >= lanes_min_tokens) { lane_switch(lane_next) ...} else { lane_switch(0) }`. O ubatch de 8 vai sempre para a lane 0. Os 4 grandes giram pelas 4 lanes. Com 4 grandes por lote, `lane_next` volta ao mesmo valor a cada lote, então cada lane recebe sempre a mesma posição e uma delas é a lane 0.
- Formas de grafo em regime: estáveis por lane (8 tokens com saída, 512 e 504 sem saída), salvo a alternância da lane 0 descrita em C1.

### 1.3 Por que o prefill cai de ~9100 para ~6000: candidatos pelo código

Conta de partida (medida): 2048 tokens a 9112 tok/s = 224,8 ms. 2042 a ~6000 = ~340 ms. Sobram ~115 ms por lote misto.

**C1. A lane 0 alterna dois grafos e remonta os dois a cada lote misto (forte).**
- `get_gf_res_prev()` devolve `gf_res_prev[n_outputs > 0]` (3441): cada lane tem uma vaga para grafo com saída e outra sem.
- O reuso exige que a vaga seja a última usada naquela lane: `if (!graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams))` (2040). `gf_res_prev_active` é um ponteiro só por lane (trocado em `lane_switch`, 879).
- No lote misto a lane 0 roda o grafo de 8 tokens com saída (vaga 1) e depois um grafo de prompt sem saída (vaga 0). No lote seguinte, de novo. As duas comparações `gf_res_prev_active == res` falham sempre: 2 remontagens por lote misto, com montagem do grafo, `ggml_backend_sched_alloc_graph` e remontagem da meta.
- O alvo de decode remontado custou 14-16 ms de host por remontagem (`measurements.md` seção 4, contexto curto). Ubatch de prefill remontado custou ~110 ms de host contra 41-56 ms (`RESULTADOS_QWEN4.md:574-576`, t7, antes da captura imediata, valor atual não medido).
- A remontagem do grafo de 8 tokens acontece com a GPU vazia (o lote anterior terminou com sincronização, ver C4). A do prompt na lane 0 só é escondida se as outras lanes já tiverem trabalho na fila, o que depende de qual posição a lane 0 recebe.
- Isso não ocorre no prefill puro (só vaga 0 em todas as lanes) nem na geração pura (só vaga 1 na lane 0). Só no lote misto.
- Confirmar: `LLAMA_UBATCH_TRACE=1` (linha UBT por ubatch > 8 tokens com `lane` e `built`, 2132-2140): esperado `built 1` no ubatch da lane 0 em todo lote misto. `LLAMA_HOST_TIME=1` (ubatches de até 8 tokens): campo de remontados perto de 1 por passo. `GGML_META_DEBUG_REBUILD=1`: linhas `rebuild=1` do grafo de 6840 nós uma vez por lote. O motivo não aparece em `LLAMA_GRAPH_REUSE_WHY`, porque o teste de ponteiro vem antes de `can_reuse`.

**C2. A busca dos logits do ubatch de geração bloqueia o host antes do 2º ubatch (forte para a sobreposição, pequeno em bytes).**
- As 6 saídas estão todas no 1º ubatch, então os logits ficam preguiçosos nas placas (2772-2775: `n_outputs_prev == 0 && n_outputs == n_outputs_all`).
- Antes do ubatch seguinte, `lazy_logits_fetch()` (2706) baixa o vocabulário inteiro das 6 linhas (6 x 248K x 4 B, ~6 MB) e espera: `ggml_backend_tensor_get_async(l.backend, l.t, l.dst, 0, l.nbytes)` seguido de `ggml_backend_synchronize(l.backend)` (1247-1248).
- Efeito: o host só enfileira os 4 ubatches de prompt depois que o ubatch de geração termina inteiro. A sobreposição por camada entre o ubatch de 8 e os de 512 (que as lanes permitiriam) não acontece, e a GPU fica parada durante a cópia e o lançamento do 2º ubatch. Os 6 MB não servem para nada no caminho atual (o amostrador usa os candidatos top-64, `LLAMA_TNS_TOPK`).
- A busca só existe porque "um ubatch anterior deste lote deixou os logits nas placas". O tensor está no buffer de computação da lane 0, e os ubatches seguintes em outras lanes não o sobrescrevem.
- Confirmar: na linha UBT do 2º ubatch, o `gap` (tempo desde o fim do ubatch anterior) deve trazer o tempo de computação do ubatch de 8. No nsys, um D2H de ~3 MB por placa por lote misto.

**C3. Qualquer slot gerando desliga o LLAMA_MTP_PROMPT_TAIL do slot em prefill (forte, medido no caso solo).**
- O servidor passa ao MTP o mínimo dos prompts restantes sobre os slots, e um slot gerando conta 0: `n_remaining = std::min<int32_t>(n_remaining, in_prompt ? std::max<int32_t>(0, slot.task->n_tokens() - slot.prompt.n_tokens()) : 0)` (`server-context.cpp:4709`).
- O pulo só vale com `common_speculative_prompt_remaining() > mtp_tail` (`common/speculative.cpp:2197`). Com geração ao lado, todo lote misto faz o catch-up do MTP: os últimos 512 tokens do prompt (`LLAMA_MTP_PROMPT_WINDOW=512`, 2276) mais os 6 de geração, em ubatches de 64 (`LLAMA_MTP_N_UBATCH=64`). Pelo `split_equal`: 1 ubatch de 8 (4 sequências) e 8 do prompt (7 x 64 + 62). As formas 8, 64 e 62 se alternam a cada lote, então o grafo sem saída do MTP é remontado ~3 vezes por lote.
- Medido no solo: o MTP "processa 512 tokens a cada lote de 2048, sempre com grafo novo" e o PROMPT_TAIL rendeu +5 % de prefill (`RESULTADOS_QWEN4.md:577-580`). O teto sem contexto de rascunho foi +5,8 % (578).
- Com merge: o lote misto tem mais de 8 tokens, então `defer` é falso (2240) e o catch-up vai para um decode próprio, depois vem o decode do rascunho. Não há par adiado sendo descartado em regime (os pares do passo anterior já foram consumidos pelo `draft()`).
- Confirmar: `GGML_META_DEBUG_REBUILD=1` contando remontagens do grafo de 172 nós por lote misto. O contador `n_prompt_skipped` (1928) existe mas não é impresso.

**C4. Fim de lote com sincronização: a fila das lanes esvazia a cada lote misto (forte, custo não medido).**
- Lote com saída sincroniza: `if (ret == 0 && has_output) { llama_synchronize(ctx_tgt)` (4719). `llama_context::synchronize` espera o sched principal e o de cada lane (1088-1096). Com o catch-up do MTP ainda há a cópia bloqueante da linha pendente de cada sequência (`llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data())`, 2396).
- No prefill solo os lotes do meio não têm saída e o PROMPT_TAIL retorna antes de esperar: o host já monta e enfileira o lote k+1 enquanto as placas calculam o lote k, e as 4 lanes nunca esvaziam.
- No misto, a cada lote: as lanes esvaziam, depois vem uma cadeia serial com GPU parada ou quase (amostragem de 3 slots, rascunho MTP, montagem do lote, remontagem do grafo de 8 de C1, o ubatch de 8, a busca de C2) e as lanes enchem de novo. As lanes valem ~30 % no prefill (7040 sem lanes contra 9112 com 4, `RESULTADOS_QWEN4.md:596` e BRIEF), e uma parte disso se perde a cada enchimento e esvaziamento.
- Confirmar: nsys `GTRACE=graph` com lacunas > 200 us alinhadas às fronteiras de lote. UBT com o `gap` do primeiro ubatch grande de cada lote.

**C5. O passo de geração em si (custo legítimo).** 8 tokens de 4 sequências em contexto cheio, com a máscara F16 do indexer (ver seção 5). ~11-13 ms de GPU por lote, inferido do passo de 16-18 ms com 4 agentes, que inclui o MTP.

**Descartados pela leitura:** forma de grafo nova a cada iteração (não, as formas são fixas em regime, só a lane 0 alterna), pares adiados do merge sendo descarregados (não, ver C3), MTP fora de lote (não, o catch-up e o rascunho vão em lote).

**Soma plausível dos ~115 ms (inferência, faixas largas):** C5 ~11, C1 ~15 do decode mais 0 a ~60 do prompt conforme a posição da lane 0, C2 ~2 mais a sobreposição perdida, C3 ~10-15, C4 ~10-20. Fecha entre ~50 e ~120 ms. Qual domina não dá para dizer sem uma corrida com `LLAMA_UBATCH_TRACE=1`.

Não determinei por que a GPU0 fica mais baixa (75-80 %) que a GPU1 no misto.

## 2. Opções, com custo e efeitos

Notação: F1 a F3 são correções de perda fixa (não mudam a política), (a) a (e) são as opções pedidas.

### F2. Lane 0 fora dos ubatches grandes num lote misto (corrige C1)
- Mudança: `llama_context::decode`, laço 2696-2704. Se o primeiro ubatch da chamada é pequeno (< `lanes_min_tokens`) e tem saída, os ubatches grandes da mesma chamada giram só pelas lanes 1..n-1. O `split_equal` sempre põe o ubatch de várias sequências primeiro, então a decisão sai do primeiro ubatch.
- Temperatura 0: mesmos kernels e mesmas formas, só outro buffer de computação. Previsão: md5 idêntico ao do comportamento antigo no mesmo histórico. O caminho de um pedido sozinho não passa por aqui.
- MTP: nada. KV e memória híbrida: nada. Grafos CUDA: cada lane passa a reusar o próprio grafo (o de 8 na lane 0 vaga 1, os de 512 nas lanes 1-3). VRAM: zero.
- Custo: 4 ubatches grandes em 3 lanes. Uma lane recebe 2 seguidos e os serializa. De 3 para 4 lanes o ganho medido foi ~3 % a 300K (8048 contra 8295, `RESULTADOS_QWEN4.md:755-756`). Com o teto da opção (c) em k = 3, cada lane recebe exatamente 1.

### F3. Busca dos logits só quando a lane que os guarda vai ser reusada (corrige C2)
- Mudança: em 2706, chamar `lazy_logits_fetch()` só se `lazy_logits.t != nullptr && lazy_logits.lane == lane_active` depois do `lane_switch`. As leituras explícitas (`get_logits`, 1253, e a reordenação, 3313) continuam buscando. O descarte no início do decode seguinte já existe (2552).
- Temperatura 0: nenhuma mudança de conta. md5 idêntico. Com F2 ligado a lane 0 não volta no mesmo lote, então a busca some. Sem F2 ela continua quando a lane 0 recebe um ubatch grande.
- Efeito: os ubatches de prompt entram na fila logo atrás do de 8 e se sobrepõem a ele por camada. Sem os ~6 MB de D2H.

### F1. PROMPT_TAIL por sequência (corrige C3)
- Mudança: o servidor (4700-4711) passa o restante de cada slot, não o mínimo. Em `common_speculative_impl_draft_mtp::process` (2192-2201): se todas as sequências do lote estão a mais de `mtp_tail` do fim, retorna como hoje. Senão, o laço 2271 pula os tokens das sequências longe do fim (como já faz o `PROMPT_WINDOW`) e o laço 2372 não mexe em `pending_h` nem nas linhas delas. Chave nova, por exemplo `LLAMA_MTP_PROMPT_TAIL_SEQ=1`, padrão 0.
- Temperatura 0: o alvo não muda. O contexto do MTP do slot em prefill passa a ser o mesmo do caso solo (que pula esses lotes). A aceitação de quem gera não muda. Pela seção 1e de `cross_slot.md`, a aceitação só mexe em bits do alvo pela linha do ubatch onde a posição é calculada. No solo o PROMPT_TAIL deu md5 e aceitação idênticos (`RESULTADOS_QWEN4.md:579`).
- MTP: catch-up por lote misto cai de ~518 tokens em 9 ubatches para 6 tokens em 1. O teste `n_tokens <= 8` do `defer` (2240) usa o tamanho do lote do alvo e continua falso. Contar só os tokens mantidos permitiria o merge também no misto (não proposto agora).

### (a) Geração como decode separado entre ubatches de prefill
- O que seria: dois `llama_process` por iteração, um só com geração e outro com k ubatches de prompt.
- Custo: o ubatch de geração passa de 8 para 6 tokens (sem os 2 do prompt). Muda o kernel das Q8_0 densas e do MoE (limiares de 5 e 6 colunas, `implementation.md` item 3), então muda bits de quem gera em relação ao comportamento atual. Duas fronteiras de decode por iteração, duas chamadas ao hook do MTP, duas esperas. Não ganha nada sobre (c) feita no mesmo lote.
- Funções: `update_slots` (laço 3647-3685), `pre_decode`, `decode`, `post_decode`.

### (b) Geração numa lane própria, sobreposta ao prefill
- O que o código já faz: as lanes se ordenam por subgrafo nos tensores de estado que tocam (KV, estado recorrente): "a subgraph waits on each device for the subgraphs of the other lane that last read or wrote the state tensors it reads or writes" (`ggml/src/ggml-backend-meta.cpp:3423-3426`, toques montados por tensor raiz em 3126-3158). O KV de uma camada é um tensor só para todas as sequências. Logo um grafo de geração lançado depois de ubatches de prompt anda atrás deles camada a camada e só termina depois do último prompt na fila. Lançado antes (como hoje, o ubatch de 8 é o primeiro), ele lidera e os prompts vão atrás. É exatamente o que F2 e F3 liberam dentro do lote misto.
- Ir além (geração passando na frente de prompts em voo) exigiria ordem por faixa de células e não por tensor, e também eventos por lane: os eventos da meta "cover all work queued on both lanes so far" (187-191), então o MTP esperaria os prompts. Mudança funda, com risco de corrida na tabela compacta de pools (entradas de preenchimento, `pslot_pad`).
- VRAM: uma lane a mais custa ~242 MiB de reserva + ~160 MiB dinâmicos por placa, e as placas estão a ~770 MiB do teto. Não cabe com folga.
- Classificação: baixa.

### (c) Teto de tokens de prompt por iteração quando algum slot gera
- Mudança: `pre_decode`, laço 4465, mais a condição `n_prompt_this_iter < cap`. Teto calculado uma vez por iteração quando `generating` não está vazio: `cap = k*n_ubatch + c`, onde c é o número de tokens por slot gerando (2 com rascunho de 1), porque o `split_equal` põe c tokens do prompt no ubatch de várias sequências. Assim os ubatches ficam `[8, 512 x k]`, sem o de 504. O teto é um orçamento da iteração, dividido entre os slots com prompt na ordem do laço. Chave `LLAMA_SERVER_GEN_PROMPT_UB=k`, padrão 0 (sem teto, comportamento antigo).
- Temperatura 0: quem gera continua com o mesmo ubatch de 8 (mesma composição), mas vê o prompt do outro crescer de P em P em vez de 2042, então n_kv e n_pool em cada passo mudam. Em contexto cheio o n_top_pool já está em 512 e o comprimento das listas não depende de n_kv (`cross_slot.md` 1b e 1c), então a dependência deve ser pequena, mas não está provada. O slot em prefill tem fronteiras de ubatch diferentes das de hoje (2042 contra P), o que muda bits do prefill. Saída com a chave ligada: comparar só ligada contra ligada no mesmo histórico. Pedido sozinho: chave inerte (sem slot gerando), md5 cc7e71c4 por construção.
- MTP: mais iterações por prompt. Com F1, os lotes longe do fim continuam pulados. Perto do fim (últimos 16384 tokens) o catch-up processa 512 de cada P tokens em vez de 512 de 2042: KV do MTP um pouco mais denso para esse slot. MERGE: como hoje (lote > 8, sem adiamento). MERGE_MAX_SEQS, EARLY: sem efeito novo.
- KV unificado e memória híbrida: n_kv acompanha o maior `used_max_p1` do cache. Com `LLAMA_KV_PAD_GEOM=16`, acima de 512K células o degrau é de 32768 (`llama-kv-cache.cpp:1334-1346`): um degrau a cada ~21 iterações com P = 1538, remontagem amortizada < 1 ms por iteração. Células novas que caem em buracos abaixo de `used_max` nem mudam n_kv.
- Grafos CUDA: formas fixas `[8, 512 x k]`, uma por lane. VRAM: zero.

### (d) Rodízio de prompt entre slots contra terminar um primeiro
- Rodízio: dois prompts no mesmo lote viram ubatches de 2 sequências com 256 tokens cada (`split_equal`), forma de prefill diferente (GDN e grupos de 8 por sequência), não medida e provavelmente mais lenta. Atrasa o primeiro token de todos.
- Terminar um primeiro dá o menor tempo médio até o primeiro token. Hoje não é "o primeiro que chegou", é "o menor índice", que pode interromper um prefill em curso.
- Proposta: manter um só prompt por iteração, mas fixo no slot que já está no meio do prefill (chave opcional, por exemplo `LLAMA_SERVER_PROMPT_STICKY=1`). Temperatura 0: muda a ordem dos prompts, então muda o histórico de cada slot. Mesma regra de comparação de (c).

### (e) O que já existe
- O README do servidor no fork não tem opção de fatia de prompt por slot, prioridade de decode ou orçamento por iteração. Só `-b`/`-ub`, `-cb` e prioridades de thread (`tools/server/README.md:43-53`, 179). Nenhuma chave de ambiente no código faz isso.
- Fora do llama.cpp: o vLLM com prefill em fatias põe primeiro todos os decodes pendentes no lote e depois enche o resto do orçamento `max_num_batched_tokens` com prefill, e documenta que um orçamento menor melhora a latência entre tokens e piora o tempo até o primeiro token ([docs vLLM, otimização](https://docs.vllm.ai/en/v0.8.4/_sources/performance/optimization.md)). Há também limites de prefills parciais simultâneos e de prompts longos (`--max-num-partial-prefills`, `--long-prefill-token-threshold`, [fórum vLLM](https://discuss.vllm.ai/t/vllm-chunk-prefill-chunk-size-long-prefill-token-threshold/1992)). É a ideia de lotes "sem parada" do Sarathi-Serve (Agrawal et al., OSDI 2024, arXiv 2403.02310): orçamento fixo de tokens por iteração, decode primeiro. Relato do mesmo efeito de prompt longo freando a geração de outros pedidos: [blog TNG no Hugging Face](https://huggingface.co/blog/tngtech/llm-performance-blocked-by-long-prompts). Um wrapper Elixir do llama.cpp expõe "chunk size" de prompt por slot por iteração com essa troca ([llama_cpp_ex](https://hexdocs.pm/llama_cpp_ex/performance.html)). A opção (c) é essa ideia aplicada aqui.

## 3. Efeito esperado (aritmética, não medido)

Premissas:
- Iteração T = O + P / R. O = perda fixa por iteração, P = tokens de prompt na iteração, R = taxa do prompt.
- R = 9112 tok/s (solo), ou 8840 com 3 lanes (F2, -3 %).
- O hoje: 340 - 224 = ~116 ms (derivado das medidas). O depois de F1-F3: ~30 ms, hipótese montada assim: ~6 ms de custo marginal do passo de geração sobreposto, ~5 ms de cadeia no host com GPU parada, ~2 ms de MTP, ~13 ms de enchimento e esvaziamento das lanes (~30 % de ganho das lanes perdido em ~1 ubatch). Pode ficar entre 20 e 50 ms.
- Tokens por iteração de cada agente gerando: 1 + aceitação, ~1,9 (aceitação de 0,9 medida em contexto curto, não medida em contexto cheio).
- Uso da GPU estimado = (P/R + G) / T, com G ~11 ms de GPU do passo de geração. É grosseiro: o nvidia-smi conta como ocupada qualquer placa com kernel, inclusive o all-reduce esperando.

| caso | P | T | geração por agente | prefill | uso estimado |
|---|---|---|---|---|---|
| hoje | 2042 | 340 ms | 5,6 tok/s | ~6000 | ~69 % (medido 75-80 % na GPU0) |
| teto k=1 sem F1-F3 | 514 | 116 + 56 = 172 ms | 11 | ~2990 | ~39 % |
| F1-F3, sem teto (4 grandes em 3 lanes) | 2042 | 30 + 231 = 261 ms | 7,3 | ~7820 | ~93 % |
| F1-F3 + teto k=3 | 1538 | 30 + 174 = 204 ms | 9,3 | ~7540 | ~91 % |
| F1-F3 + teto k=2 | 1026 | 30 + 116 = 146 ms | 13,0 | ~7030 | ~87 % |
| F1-F3 + teto k=1 | 514 | 30 + 58 = 88 ms | 21,6 | ~5840 | ~78 % |

- O exemplo do pedido (passo de geração de 16-18 ms, ubatch de 512 a 56 ms): um passo a cada ubatch dá 56 + 17 = 73 ms, mas 56 ms é a média com 4 lanes sobrepostas. Um ubatch sozinho por iteração perde a sobreposição (~73 ms se as lanes valem 30 %), então ~90 ms por iteração, ~21 tok/s por agente e ~5700 tok/s de prefill. Bate com a linha k=1.
- Leitura: sem F1-F3, qualquer teto derruba o prefill (a perda fixa passa a pesar mais por token). Com F1-F3, o teto vira uma escolha de política: k=3 quase não custa prefill sobre o "sem teto" e dá +30 % à geração, k=1 quadruplica a geração de hoje e custa ~25 % do prefill solo.
- O passo de geração solo em contexto cheio com 3-4 agentes é ~98-125 tok/s por agente. Nenhuma linha passa de ~22 % disso. Ir além exige que o passo de geração não espere o prompt em voo, o que esbarra na ordem por tensor da seção 2b.

## 4. Plano para a primeira opção (F2 + F3 + F1, depois o teto de (c))

Etapas separadas, cada uma com chave própria e padrão desligado, para que cada medida isole um efeito:

1. **F2 e F3**, chave `LLAMA_LANE_MIXED=1` (padrão 0), só em `src/llama-context.cpp`:
   - antes do laço de ubatches (2675), guardar se o primeiro ubatch é pequeno e tem saída (`n_outputs` dele > 0 e `n_tokens < lanes_min_tokens`)
   - em 2699-2701, com a chave e esse sinal, pular a lane 0: se `lane_next == 0`, usar 1 e avançar no ciclo 1..n-1
   - em 2706, com a chave, buscar os logits preguiçosos só quando `lazy_logits.lane == lane_active` (mover a chamada para depois do `lane_switch`)
   - sem cabeçalho novo (as mudanças são internas ao `llama_context`).
2. **F1**, chave `LLAMA_MTP_PROMPT_TAIL_SEQ=1` (padrão 0): `server-context.cpp:4700-4711` (restante por slot), API nova `common_speculative_set_prompt_remaining_seq` declarada num cabeçalho próprio do common (regra do usuário: nada em `ggml-backend.h` nem `common.cuh`), e `speculative.cpp:2192-2201`, 2271, 2372.
3. **Teto**, chave `LLAMA_SERVER_GEN_PROMPT_UB=k` (padrão 0): `server-context.cpp`, cálculo do teto depois de 3992 e condição extra no laço 4465.

Testes (na ordem):
- Mesmo histórico, servidor novo, temperatura 0: `ms_full.py` N=2 e N=4 com a chave desligada duas vezes (a base precisa repetir o md5) e ligada duas vezes. Previsão para F2+F3: md5 idêntico ao desligado (só muda o buffer e o momento da cópia). Diferença aqui refuta a premissa "mesmos kernels" e precisa de explicação antes de seguir. F1: md5 idêntico previsto (o alvo não muda), aceitação do slot em prefill pode mudar no fim do prompt. Teto: só ligado contra ligado.
- 977K com um pedido (`pp977.sh`), chaves ligadas: md5 cc7e71c4, prefill ~9100 tok/s, geração ~261 tok/s, uso e watts por GPU, pico de VRAM. As três chaves ficam inertes sem segundo slot, então qualquer mudança aqui é defeito.
- `state_func` com `FVAR` de cada chave: 14 respostas idênticas. Cobre salvar e restaurar o slot e slots concorrentes. Para F1, conferir também `get_state` do MTP (`pending_h` de uma sequência pulada).
- `lazy_func` para F3 (os logits completos ainda chegam a quem os lê, por exemplo com `n_probs` alto ou orçamento de raciocínio no caminho antigo).

Medida que mostra o ganho:
- `ms_full.py` N=2 e N=4 (prefill agregado, geração com todos quentes), base contra cada etapa.
- Cenário novo "3 agentes gerando enquanto o 4º faz prefill de 240K": 3 agentes quentes com ~240K cada (round 2 com `cache_prompt`), `n_predict` grande (por exemplo 4000) para cobrir a janela, e o 4º envia 240K tokens novos. Total ~960K, cabe em 1M. Métricas: tok/s de cada agente gerando dentro da janela de prefill do 4º (pelos instantes dos trechos do fluxo), `prompt_per_second` do 4º, uso e watts por GPU a 1 Hz, pico de VRAM. Pontos: base, F2+F3, F2+F3+F1, e o teto k = 3, 2, 1. Uma corrida diagnóstica separada com `LLAMA_UBATCH_TRACE=1` e `GGML_META_DEBUG_REBUILD=1` na base e com F2+F3 (velocidade inválida nessas) para confirmar C1 a C4 antes de atribuir o ganho.

## 5. Geração com todos quentes em contexto cheio

Números: 1 agente 230-250 tok/s (passo 7,7 ms), 2 agentes 248 no total (14,9 ms), 4 agentes 395-448 (18,4 e 16,1 ms), placas a 67-80 % e ~170 W. Em contexto curto o passo foi 6,90 -> 9,03 -> 11,65 ms. O contexto cheio custa +0,8 ms com 1 agente, +5,9 ms com 2 e +6,7 ms com 4. O que cresce com N em contexto cheio é o que a seção abaixo aponta.

**Trabalho por token que não se divide entre sequências:**
- Indexer. Com até 2 tokens no ubatch o decode usa a máscara por faixa I32 e a leitura no lugar: `if (n_tokens <= 2 && (int64_t) n_tokens <= qwen4exp_qsa_direct_max()) return true` (`src/models/qwen4exp.cpp:823`). Com 2 agentes o ubatch tem 4 tokens e cai na máscara F16 `[n_pool, n_tokens]`. A lista de pools é a das sequências do ubatch somadas (~244K pools a 977K com kpool 4). Pelo comentário em 804-806 e pelo laço em `llama-memory-hybrid-idx.cpp:1315-1342`, cada linha da máscara tem n_pool entradas, -inf fora da faixa do token. Se o kernel vetorial pontua todas (inferência, não li o kernel), cada token pontua os pools de todas as sequências: trabalho ∝ n_tokens x pools totais, contra 2 x pools totais com 1 agente. Com o contexto total fixo em 977K, isso cresce com N e anula o ganho de lote, o que bate com "2 agentes somam o mesmo que 1". O top-k por linha sobre n_pool cresce do mesmo jeito.
- Atenção QSA: ~2051 células escolhidas por token (n_top_pool = 512 em contexto cheio), constante por token, cresce só com o número de tokens.
- Estados GDN: um por sequência, cresce com N, não com o contexto.
- Experts do MoE: união dos experts de 2N tokens, cresce com N, não com o contexto.

**Host por passo, que cresce com N e com o contexto:**
- Preencher a máscara F16: n_pool x n_tokens meias palavras (~2 MB com 4 tokens, ~4 MB com 8, a 244K pools) e subir para as duas placas, a GPU1 pelo link x4 (comentário em `qwen4exp.cpp:804-806`).
- Caminho afim perdido: `kpool_affine_base` exige `ub.n_seqs_unq != 1` falso, ou seja uma sequência só (`llama-memory-hybrid-idx.cpp:858-861`). Com 2 ou mais sequências no ubatch, `pool_cells` (n_pool x 4 B) é montado e enviado a cada passo, e com a tabela compacta há o laço `slots[p] = mctx->kpool_slot(cells[p], n_pad)` sobre todos os pools (`qwen4exp.cpp` em `set_input` do `llm_graph_input_kpool`, ~846-856). `LLAMA_KPOOL_TIMING` deu 8,3-9,9 us por chamada com N=4 e n_pool ~2K em contexto curto (`measurements.md` seção 4). Extrapolado linearmente para 244K pools: ~1 ms por chamada (inferência).
- Tudo isso roda na thread principal antes do lançamento do grafo, com a GPU parada. É o candidato mais provável para os 20-33 % de ociosidade em contexto cheio, diferente do contexto curto, onde a ociosidade vinha do MTP com forma variável e dos degraus de n_kv (`measurements.md` seção 7).

**O que medir primeiro, em ordem:**
1. 1 agente a 977K com `LLAMA_KPOOL_RANGE_MASK=0` contra 1 (chave existente). Mesmos tokens, só troca a faixa pela máscara F16. Se o passo de 7,7 ms subir para perto de 11-15 ms, o caminho F16 explica a falta de escala. Uma corrida de cada, uso e watts por GPU.
2. `LLAMA_KPOOL_TIMING=1` e `LLAMA_HOST_TIME=1` a 977K com N = 1, 2 e 4: tempo de `set_input_kpool` e de entradas por passo.
3. nsys `GTRACE=graph` com N=2 em contexto cheio: bytes de H2D por passo e lacunas antes de cada grafo.
4. Rastreio por nó numa janela curta com N=1 e N=2 em contexto cheio: parcela do indexer e do top-k.

Correção provável se 1 confirmar: estender a faixa I32 até 8 tokens (o formato já carrega a faixa de cada token e funciona com várias sequências, `p0 = seq_pool_start[s]`, `llama-memory-hybrid-idx.cpp:1329-1330`), com o kernel vetorial lendo faixas e pulando pools fora delas. É o item 3.5 de `findings_backend.md`. Exige md5 ou QA de 977K.

## 6. O que não deu para determinar

- A divisão real dos ~115 ms entre C1 e C4. Depende de qual posição a lane 0 recebe e do custo atual de remontar um grafo de prefill a 977K com captura imediata.
- Por que a GPU0 fica abaixo da GPU1 no lote misto.
- Se o kernel vetorial do indexer pontua os pools fora da faixa (não li os kernels CUDA do indexer nem do top-k).
- A aceitação do MTP em contexto cheio com vários slots (usei 0,9).
- O custo marginal do passo de geração quando sobreposto por camada aos ubatches de prompt (usei metade dos ~11 ms).
- Se a leitura da tabela compacta e as entradas de preenchimento admitem dois grafos concorrentes em lanes diferentes sem corrida (relevante só para ir além na opção b).
- O efeito exato de n_kv sobre os bits de quem gera em contexto cheio com o teto ligado (a seção 1b de `cross_slot.md` sugere que é pequeno com n_top_pool fixo em 512).
