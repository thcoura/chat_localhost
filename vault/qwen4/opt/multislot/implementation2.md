# Implementação, rodada 2: geração com vários agentes no contexto cheio (2026-12-07, 22:38-23:40)

**Veredito: progresso sim.** Binário final `bin_wip_t47_ur` (fork 74ff7addc) com `LLAMA_KPOOL_RANGE_MASK_MULTI=1` e `LLAMA_MTP_MERGE_MAX_SEQS=1`. 4 agentes com ~977K tokens somados, todos gerando: 461,4 / 459,7 -> 503,5 tok/s (+9,3 %), passo 16,24 / 16,30 -> 14,81 ms, GPU0 79 % / 188 W -> 76 % / 183 W, GPU1 85 % / 174 W -> 79 % / 166 W, pico de VRAM 15532 MiB nos dois. 1 agente: 234,4 -> 233,8 tok/s (igual, o caminho novo não é usado), 90 % / 185 W e 88 % / 170 W. A chave nova fica desligada por padrão. Achado de qualidade: a tabela compacta de chaves agrupadas (`LLAMA_KPOOL_COMPACT=1`, que a produção usa) perde o slot de um pool vivo quando dois agentes trocam uma célula no mesmo passo. Ver "Defeito achado".

Condições de todas as corridas: `serve_qwen4_tensor.sh` com PORT=8081 UB=512 LANES=4 CTX=1048576, `/completion`, temperatura 0, servidor novo por corrida, `ms_full.py` com `--stagger1 2`. Base = `bin_wip_t45_ur` com `LLAMA_MTP_MERGE_MAX_SEQS=1`. A geração é a rodada 2: os N agentes quentes no contexto cheio, 535 tokens reprocessados e 1500 gerados por agente. Uso e watts são médias de 1 Hz na janela em que todos geram.

## Passo 1: alavancas sem código

- (a) `LLAMA_KPOOL_RESERVE_SEQS` só dimensiona o grafo de reserva (`n_pool_max = size/kpool * reserve_seqs + n_seq_max`, `llama-memory-hybrid-idx.cpp:687-701`). `LLAMA_KPOOL_NEW_CHUNK` só fatia o reagrupamento dos pools (`qwen4exp.cpp`, laço de `n_new_chunk`). Nenhuma das duas mexe na colocação das células. A célula nova é sempre a primeira livre a partir da cabeça (`llama_kv_cache::find_slot`), e nenhuma chave do fork reserva blocos por sequência. Logo nenhuma configuração mantém contíguas as células de cada agente, e o caminho afim continua valendo só com uma sequência no ubatch. Pela VRAM, RESERVE_SEQS=4 reservaria ~3 GB por placa com 4 slots a 1M (comentário do próprio código), e as placas estão a 15532 de 16303 MiB. Não medido: não pode mudar a decisão.
- (b) `LLAMA_KPOOL_RANGE_MASK=0` não rodado. A chave também devolve o prompt às linhas F16 `[n_pool, 512]`, ~250 MB por ubatch a 977K, o que não cabe na folga de VRAM. Substituto só de decodificação: `LLAMA_KPOOL_AFFINE=0` com 1 agente a 977K (`pp977.sh` via `split977.sh`, 3000 tokens). A geração cai de 261,5 para 236,7 tok/s (-9,5 %), prefill 9043 tok/s, md5 cc7e71c4 igual, 300-700K GPU0 98 % / 350 W e GPU1 100 % / 335 W, pico 15520 MiB. É o custo, já com 1 agente, de montar e enviar as listas de pools em vez do caminho afim. Com vários agentes esse custo é pago sempre.
- Bases (t45_ur): 4 agentes 462,7 e 463,8 tok/s com a rodada 2 por relógio (`--stagger2 0.5`), 8/8 md5 iguais entre as duas. 461,4 e 459,7 tok/s com a rodada 2 de chegada fixa (`--ids2`), 8/8 md5 iguais entre as duas. 1 agente 234,4 tok/s, passo 7,54 ms, 90 % / 183 W e 90 % / 162 W. 2 agentes 252,7 e 253,0 tok/s.

## Medidor: rodada 2 com chegada fixa (`ms_full.py --ids2`)

Com `--stagger2` por relógio, o lote em que cada pedido da rodada 2 entra depende da velocidade do servidor. Uma mudança mais rápida mudava o texto a partir do ponto em que o 2º agente entrava (caractere 146 do pedido 0). Com `--ids2` os prompts da rodada 2 são tokenizados antes da liberação (`/tokenize`, `add_special` e `parse_special`) e enviados como ids com `--stagger2 0.02`. O agente 0 processa sozinho o primeiro lote e os outros três entram juntos no lote seguinte: primeiro token aos 1,152-1,163 s nos três, nas corridas. As contagens conferem com o cache (238728 = 535 + 238193). Duas bases deram os 8 md5 iguais. Cópia anterior: `results/multislot/ms_full.py.orig2`. Sem `--ids2` o comportamento é o antigo, e os arquivos `live_slot0..3.txt` continuam recebendo cabeçalho, texto e rodapé (o cabeçalho diz "enviado como ids").

## Mudança A: indexer pontua só os pools da sequência do token (itens 2 em parte e 3)

- O que mudou: `src/models/qwen4exp.cpp`, `qwen4exp_kpool_range_mask`. Com `LLAMA_KPOOL_RANGE_MASK_MULTI=1`, ubatches de 3 a 15 tokens usam a máscara por faixa I32 `[2, n_tokens]` em vez das linhas F16 `[n_pool, n_tokens]`. Com 8 tokens a 977K, as linhas F16 davam 3,9 MB preenchidos no host e enviados às duas placas a cada passo, e a GPU1 está em PCIe 4.0 x4.
- Em `ggml/src/ggml-cuda/lightning-indexer.cu`:
  - O kernel vetorial, que atende 3 a 7 tokens, ganhou o ponteiro da faixa e pula os blocos de chaves fora da faixa do token, escrevendo -inf.
  - Kernel novo `lightning_indexer_kernel_tile_rng` para 8 a 15 tokens. Cada bloco leva 2 tokens, que num ubatch de decodificação são os tokens de uma sequência, e pula os ladrilhos de chaves fora das faixas dos seus tokens.
  - Os dois calculam cada par (token, pool) dentro da faixa com a mesma aritmética e na mesma ordem do caminho F16 (kernel vetorial e kernel `tile`), e somam 0 dentro da faixa e -inf fora. Os escores são bit a bit os mesmos, logo os pools escolhidos e a ordem de saída do top-k também. O aviso do PR 33007 (ordem dos selecionados) não se aplica: nada na seleção muda.
- Padrão: desligada (`LLAMA_KPOOL_RANGE_MASK_MULTI=0`). A saída é idêntica, mas com 1 agente não há ganho (o caminho não é usado), e a regra pede ganho medido em N=1 e N=4 para mudar o padrão.
- Commit 74ff7addc. Binário `bin_wip_t47_ur`.
- Medido:

| | base | mudança A |
|---|---|---|
| 4 agentes, rodada 2 `--ids2` | 461,4 / 459,7 tok/s, passo 16,24 / 16,30 ms | 503,5 tok/s, passo 14,81 ms |
| GPU0 / GPU1 (4 agentes) | 79 % / 188 W, 85 % / 174 W (2ª base: 73 % / 187 W, 79 % / 171 W) | 76 % / 183 W, 79 % / 166 W |
| 4 agentes, rodada 2 por relógio | 462,7 / 463,8 tok/s, 16,43 / 16,39 ms | 499,0 tok/s, 15,44 ms, 81 % / 183 W e 84 % / 167 W |
| 2 agentes (rodada 2 por relógio) | 252,7 tok/s, 14,14 ms, 80 % / 194 W e 86 % / 176 W | 279,5 tok/s (+10,6 %), 12,69 ms, 80 % / 186 W e 85 % / 170 W |
| 1 agente | 234,4 tok/s, 7,54 ms | 233,8 tok/s, 7,56 ms, 90 % / 185 W e 88 % / 170 W |
| pico de VRAM | 15532-15534 MiB | 15530-15534 MiB |
| prefill agregado da rodada 1 com 4 agentes | 6748-6756 tok/s | 6741 tok/s (sem mudança) |

- md5:
  - 4 agentes com `--ids2`: 8/8 iguais às duas bases (fca741e0, fb480d8e, 3bcdfe47, 45a50448, 2bcab7ec, dd7f8e91, 7d8131f6, f93d726b), repetidos de novo na corrida de diagnóstico.
  - Rodada 1 por relógio: 4/4 com 4 agentes e 2/2 com 2 agentes. A rodada 1 tem os lotes mistos de 8 tokens, que passam pelo `tile_rng`.
  - 1 agente: 2/2.
  - ms_bench de contexto curto (2000 tokens, N=1 e N=4): 9/9 iguais, os mesmos de implementation.md. A velocidade no contexto curto é igual (N=4 664,4 -> 662,1 tok/s) porque lá há poucos pools.
- Medida padrão de 977K com a chave ligada (3000 tokens): prefill 9067,5 tok/s, geração 261,8 tok/s, md5 cc7e71c4. 300-700K: GPU0 98 % / 350 W, GPU1 100 % / 335 W. Pico 15520 MiB. Referência t45: 9102,5 / 261,5. Sem regressão.
- QA de 977K: não rodada, porque a numérica não muda (escores bit a bit iguais por construção e pelos md5).
- state_func (`FVAR=LLAMA_KPOOL_RANGE_MASK_MULTI FVALS="1 0"`, merge e MAX_SEQS=1, rascunho por rejeição): 14 respostas idênticas entre ligada e desligada.
- Corridas de GPU: 7 da candidata (4 agentes por relógio, 1 agente, 2 agentes, ms_bench, 977K, state_func com 2 servidores, 4 agentes `--ids2`) e 5 de base exigidas por ela (2 agentes, ms_bench, duas de 4 agentes `--ids2`, uma de 2 agentes `--ids2` já paga quando chegou a ordem de corte). Pela ordem nova de orçamento, isto foi validação demais.
- Ponto em aberto (PR 33993, fonte externa): com 3 a 7 tokens (2 ou 3 agentes) o kernel vetorial lê cada chave uma vez por token. Com a faixa, cada chave é lida pelos tokens da sua sequência (2 leituras), não por todos. O `tile_rng`, usado a partir de 8 tokens, lê cada chave uma vez por bloco. Levar 4 e 6 tokens ao `tile_rng` muda a aritmética em relação ao caminho antigo de 2 e 3 agentes (exige QA): não feito.

## Mudança D: tabelas de pools persistentes nas placas (item 2, resto). Abandonada nesta rodada, servidor caiu por asserção minha

- Desenho (`LLAMA_KPOOL_DEVTAB=1`): cada sequência ganha uma região fixa de linhas numa tabela persistente nas placas, espelhada nas duas, com o slot e as 4 células de cada pool (21 MiB por placa com 4 slots a 1M). Um ubatch de decodificação (menos de 16 tokens) monta `pool_slots` e `pool_idxs` no grafo com o op interno novo `ggml_internal_kpool_seg_gather` (CUDA e CPU), a partir de um descritor de ~68 bytes. O host só escreve na tabela os pools nascidos desde a última sincronização daquela sequência (número de nascimento crescente por pool). Mesmo caso do PR 58449 do vLLM ("the GPU idled"). Arquivos: `ggml-cuda/internal-ops.cu`, `ggml-cpu/ops.cpp`, `llama-memory-hybrid-idx.{h,cpp}`, `llama-model.cpp` (tabela espelhada pelo nome), `qwen4exp.cpp`.
- Corrida: `bin_wip_t48_ur`, 4 agentes `--ids2`, uma só. As tabelas foram alocadas (VRAM +24 MiB no mesmo ponto: 15546 contra 15522 MiB). Aos 42,1 s, na primeira decodificação com 2 sequências (slot 1 terminando o prompt de 268326 tokens, slot 0 gerando), o servidor parou em `llama-memory-hybrid-idx.cpp:585: GGML_ASSERT(sl >= 0) failed` (`full_server_d1c_n4.log`). Os 4 pedidos falharam. Nenhuma linha "NVRM: Xid", nada travado, as GPUs voltaram a 1 MiB. Pela regra, parei essa linha.
- O código não foi commitado. Está guardado em `results/multislot/impl2_change_d_devtab.patch` (aplica sobre 74ff7addc). A árvore do fork foi revertida.
- Corridas de GPU: 1 (interrompida pela queda aos ~85 s).

## Defeito achado: slot de um pool vivo perdido na tabela compacta com vários agentes

- A asserção pegou um pool vivo do layout sem slot na tabela compacta (`pslot_get(rep) < 0`). Esta é a explicação pela leitura do código (inferência sustentada pela queda). Em `kpool_layout_update`, um só laço percorre as sequências em ordem crescente e, para cada uma, faz pop dos pools cortados (`pslot_release`) e depois push dos novos (`pslot_acquire`).
  - Numa decodificação com vários agentes, a sequência B (id maior) teve o rascunho rejeitado, e `seq_rm` liberou a célula r, que era o rep de um pool P de B.
  - No mesmo passo, a sequência A (id menor) recebeu a célula r e completou um pool Q com rep r.
  - O laço trata A primeiro: `pslot_acquire(r)` vê `owner == r` e o slot vivo (P ainda registrado) e compartilha o slot. Depois trata B: o pop de P chama `pslot_release(r)` e marca o slot como morto.
  - Q fica vivo sem slot. No caminho atual, `kpool_slot(rep)` devolve em silêncio um slot de preenchimento para Q, tanto na escrita da chave nova quanto nas leituras dos passos seguintes. A chave agrupada de Q passa a ser lida de um slot de preenchimento: lixo, até Q ser refeito.
- Consequência para a qualidade (inferência): com 2 ou mais agentes gerando ao mesmo tempo e o rascunho do MTP rejeitado de vez em quando, alguns pools de um agente são pontuados com chave errada. Isso pode tirar ou pôr pools na seleção daquele agente. Não deixa o conteúdo de outro agente entrar (a chave lida é de um slot de preenchimento, não de outro agente). A QA de 977K nunca pegaria isso porque usa 1 agente. A produção (`serve_qwen4_exp.sh`) usa `LLAMA_KPOOL_COMPACT=1` com `-np 4 --kv-unified`, então está sujeita a isso quando vários agentes geram juntos. Não medi com que frequência acontece.
- Correção proposta (não feita): em `kpool_layout_update`, fazer primeiro os cortes e as liberações de todas as sequências e só depois os pushes, ou tratar `owner == rep && !dead` em `pslot_acquire` como tomada do slot (sem células compartilhadas, a célula pertence a uma só sequência). Muda a saída sempre que o defeito disparava, para melhor. Exige md5 nos casos de 1 agente (deve ficar igual, uma sequência só nunca dispara) e uma QA com vários agentes, que ainda não existe. A mudança D depende dela.

## Item 4: remontagens de grafo

- Corrida de diagnóstico (uma, t47_ur com a mudança A, `LLAMA_HOST_TIME=1 LLAMA_GRAPH_REUSE_WHY=1 LLAMA_KPOOL_TIMING=1`). Os contadores custam pouco: 506,2 tok/s e os 8 md5 iguais.
- Na fase com os 4 agentes gerando (depois da última linha de prompt), só 41 de 2500 ubatches de decodificação remontaram o grafo (1,6 %). Os 55 % de fullctx.md eram da base sem `LLAMA_MTP_MERGE_MAX_SEQS=1`, com o MTP de forma variável (merge). Com a chave, o alvo tem forma fixa (8 tokens) e o MTP faz dois decodes de forma quase fixa. As falhas de reuso restantes são transições de n_tokens do MTP (2 -> 1, 3 -> 2, 8 -> 6), degraus de n_kv (30) e do cache híbrido (34).
- Decisão: não há o que ganhar com um cache de grafos por forma (PR 31004) nesta configuração. Item 4 encerrado sem código.
- O que sobra no host por ubatch de decodificação (alvo e MTP, média): montagem das entradas 505 us, intervalo entre ubatches 708 us, apply 11 us, build 53 us. `set_input_kpool` custa ~350 us por chamada depois da mudança A (antes 542-620 us). É exatamente o alvo da mudança D.
- Corridas de GPU: 1.

## Item 5: células de cada agente contíguas no cache unificado (desenho, não feito)

- Problema: a célula nova é a primeira livre a partir da cabeça. Os tokens de geração dos agentes se intercalam, e o prompt de um agente fica intercalado com a geração dos que já geram. Os pools deixam de ser consecutivos (`pool_nc`) e isso força lista de pools, tabela de membros, tabela de slots não preferidos e, no prefill misto, o caminho sem afim.
- Desenho:
  - `find_slot` no cache unificado com uma posição de cauda por sequência. O token de geração de uma sequência vai para a célula seguinte à última dela, se livre, e só senão para a primeira livre.
  - Quando um prompt começa, o servidor reserva uma folga G de células depois da cauda de cada agente que gera, para a geração dele não invadir o prompt do próximo.
  - O rascunho rejeitado libera a célula da cauda e o próximo token a reusa, então a contiguidade se mantém.
  - Com isso cada sequência tem pools afins com base própria. O indexer e o `top_k_rows` passam a receber uma base por token ou por sequência (o kernel de faixa da mudança A já recebe o intervalo de cada token). Somem a lista, a tabela de membros, a tabela de slots e o upload, sem precisar da mudança D. A tabela compacta volta a ter só slots preferidos.
- Custo:
  - Capacidade: 4 x G células reservadas. A 977K somados sobram ~70K células, então G fica em ~16K por agente, e um agente que gere mais que G volta a intercalar.
  - Código: `find_slot` e cauda por sequência (~100 linhas), base afim por sequência no hybrid_idx, no grafo e nos kernels (~200 linhas), e a reserva da folga no servidor.
  - Numérica: muda a colocação das células, logo n_kv, as posições na lista e os bits (classe i). Exige md5 com 1 agente (inerte) e QA de 977K.
  - Estimativa: 1 a 2 dias (inferência).

## O que ainda limita a geração com 4 agentes (binário final)

- Medido nesta rodada: passo de 14,8 ms, GPUs 76-82 % / 183-185 W e 79-86 % / 166-171 W, longe dos 400 W. No host, ~1,5 ms por passo para montar entradas (3 ubatches de decodificação por passo, 505 us cada) e ~2,1 ms por passo entre ubatches. O `set_input_kpool` do alvo segue O(n_pool): lista de pools com tabela de membros (3,9 MB) e de slots (1 MB), enviadas às duas placas a cada passo, ~0,8 ms na GPU1 pelo PCIe 4.0 x4 (inferência pela banda medida de 6,2 GB/s).
- Medido antes (fullctx.md, implementation.md item 3) e não mexido: experts do MoE +1,2 ms, Q8_0 densas fora do mmvq com 8 colunas +1,0 ms, all-reduce +0,8 ms por passo em relação a 1 agente.

## O que fazer depois, em ordem

1. Corrigir a perda de slot da tabela compacta (seção "Defeito achado"). É qualidade e atinge a produção com vários agentes. Medida que sustenta: a asserção no primeiro passo com 2 sequências (`full_server_d1c_n4.log`). Precisa de uma QA com vários agentes gerando ao mesmo tempo.
2. Mudança D sobre a correção (`impl2_change_d_devtab.patch`). Medida que sustenta: `set_input_kpool` ~350 us por chamada e 505 us de entradas por ubatch depois da A. `LLAMA_KPOOL_AFFINE=0` custa 9,5 % com 1 agente, o mesmo tipo de custo que os 4 agentes pagam hoje. Ganho estimado até ~1,5 ms de host e ~0,8 ms de upload na GPU1 por passo de 14,8 ms (inferência).
3. Item 5 (células contíguas por agente), se a D não bastar ou para tirar também o custo do prefill misto (scheduling.md e fullctx.md: `set_input_kpool` de 41 para 230-316 us no prefill com outros gerando).
4. Kernels com 8 tokens (implementation.md item 3: MoE, Q8_0 mmvq até 8 colunas). Muda a numérica, exige QA.
5. 4 e 6 tokens pelo `tile_rng` (PR 33993). Muda a numérica em relação a 2 e 3 agentes, exige QA.

## Estado final (23:40)

- Binários desta rodada: `$MODELS_DIR/qwen4/bin_wip_t47`, `$MODELS_DIR/qwen4/bin_wip_t47_ur` (mudança A, o final), `$MODELS_DIR/qwen4/bin_wip_t48`, `$MODELS_DIR/qwen4/bin_wip_t48_ur` (A + D, não usar: D cai na asserção).
- Fork `$MODELS_DIR/qwen4/llama-p2p`: HEAD 74ff7addc (mudança A sobre e41dda02c), árvore limpa, nada enviado. `build/` recompilado a partir de HEAD: `libllama.so` e `libggml-cuda.so` idênticos aos de `bin_wip_t47` (`cmp`). A mudança D está fora da árvore, em `results/multislot/impl2_change_d_devtab.patch`.
- Nenhum `llama-server` nem script meu rodando. nvidia-smi às 23:40: GPU0 1 MiB, 0 %, 58 W. GPU1 1 MiB, 0 %, 53 W. Nenhuma linha "NVRM: Xid" no `journalctl -k` desde 22:40. Swap 0. `pin_server.sh` (PID 8376) intacto. Produção, `bin_q4_t18` e a porta 8080 não tocados.
- Anomalias: a queda da corrida D (asserção minha, descrita acima). Nenhuma outra queda, travamento ou falta de memória.
- Scripts e dados em `$MODELS_DIR/qwen4/results/multislot/`: `impl2_q1.sh` a `impl2_q5.sh` e `.out`, `impl2_mon.sh`, `impl2_b47.sh`, `impl2_b48.sh`, `impl2_diag.py`, `impl2_patch_d_qwen4exp.py`, `impl2_commit_a.txt`, `impl2_change_d_devtab.patch`, e as corridas `full_i2b1_n{1,2,4}`, `full_i2b2_n4`, `full_a1c_n{1,2,4}`, `full_i2d1_n{2,4}`, `full_i2d2_n4`, `full_a1d_n4`, `full_d1c_n4`, `full_diag4_n4` (`.jsonl`, `.gpu.csv`, `.run.log`, `.out`, `.done`, `full_server_*.log`), mais `bench_a1_s{base,cand}.jsonl` e `server_a1_s{base,cand}.log`. Linhas de 977K em `results/pp977.txt` (`_i2_t45_affine0`, `_i2_a1`). state_func em `results/state_func.txt` (23:12).
- Corridas de GPU nesta rodada: 18 no total. Passo 1: 4 (3 bases e o 977K com AFFINE=0). Mudança A: 12 (7 da candidata e 5 de base). Mudança D: 1. Item 4: 1.
