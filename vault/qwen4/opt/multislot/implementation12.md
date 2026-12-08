# Implementação, rodada 12: preparar o decode do alvo enquanto as placas calculam o rascunho MTP (2026-12-08 07:00 a 07:53)

Veredito: progresso sim. 4 agentes gerando com contexto cheio (~977K somados): 589,2 -> 605,8 tok/s (+2,8 %), passo 12,66 -> 12,33 ms, GPU0 84 % 202 W -> 88 % 204 W, GPU1 90 % 185 W -> 96 % 186 W, pico de VRAM 15556 MiB nas duas. Saída idêntica: os 8 md5 da corrida de decisão são os da base guardada.

## Passo 1: tabelas de pools sem cópia síncrona por linha

- O que mudou: `src/llama-memory-hybrid-idx.cpp`, `set_input_kpool` (bloco das tabelas na placa) e `devtab_sync`, `src/llama-memory-hybrid-idx.h` (`pool_devtab::stage`). Com `LLAMA_KPOOL_DEVTAB_BATCH=1` as cópias de todas as sequências do ubatch passam por `ggml_backend_cuda_set_batch`: enfileiradas sem espera, uma sincronização por placa no fim. Cada sequência tem o próprio buffer de origem, então nenhum é reusado antes da espera (a documentação da CUDA não garante que uma cópia assíncrona de memória paginável libere o buffer ao retornar). Conteúdo das tabelas igual. Padrão desligado.
- Commit 63a63c005.
- Medido só junto com o passo 2, como pedido. Com o passo 2 ligado essa escrita roda dentro da janela do rascunho, então o efeito separado deste passo no regime da medida não foi isolado (sem corrida própria).

## Passo 2: preparar o decode do alvo durante o rascunho

- O que mudou (chave `LLAMA_DECODE_PREP=1`, padrão desligado, commit 1aee4af60):
  - `src/llama-context.cpp`: `decode` virou `decode_impl(FULL | PREPARE | COMMIT)`, `process_ubatch` virou `process_ubatch_prep` (aplicar a memória, reusar ou montar o grafo, todas as entradas, tabelas da placa) mais `process_ubatch_exec` (lançar). `decode_prepare`, `decode_prep_match`, `decode_prep_drop`, contadores `decode_prep:` no log a cada 1000 eventos e no fim.
  - API em cabeçalho próprio `src/llama-decode-prep.h`: `llama_decode_prepare`, `llama_decode_prepare_drop`.
  - Lançamento (COMMIT): se o lote real é igual ao preparado fora os ids, os ids entram no lote (`llama_batch_allocr::set_token_ids`), no ubatch, no `ext.tok` das células de atenção e do indexador (`llama_kv_cache::prep_set_tokens`, lido pela entrada PLE de n-gramas) e nas entradas que leem ids (`llm_graph_input_i::uses_token_ids`: embeddings dos tokens e linhas PLE do qwen4exp). Reserva de saída, espera do evento de leitura de h_nextn e a flag `out_lane0` ficam para o lançamento.
  - Descarte: as células do ubatch e as cabeças dos dois caches, as células recorrentes e o estado de saída do decode anterior voltam ao que eram (`llama_memory_hybrid_idx_context::prep_save/prep_restore`, `llama_kv_cache::prep_save/prep_restore`). O layout de pools re-agrupa cada sequência a partir da primeira posição do ubatch (`mem_idx_stale`, o caminho de um rascunho rejeitado). Nenhuma célula fica tomada, as vagas de pool são soltas e readquiridas no mesmo update.
  - Gancho `llama_memory_hybrid_idx::prep_hook` em toda edição, leitura e escrita de estado e consulta de seq_pos: descarta antes. Leitura de saída entre preparar e lançar descarta e registra erro (o servidor não faz isso, contagem 0 em todas as corridas).
  - `ggml/include/ggml-meta-view-slot.h` (`ggml_backend_meta_get_view_slot`): a preparação devolve o view slot do chamador (o rascunho MTP ainda vai esperar o próprio grafo).
  - `common/speculative-launch-hook.h` e `common/speculative.cpp`: o rascunho MTP chama uma função logo depois de enfileirar o grafo do rascunho e antes de esperá-lo.
  - `tools/server/server-context.cpp`: antes do rascunho, se todo slot ocupado gera e rascunha, sem prompt pendente e sem checkpoint do alvo, monta o lote que vai decodificar (token sorteado e o rascunho como marcador) e registra a preparação.
  - `LLAMA_DECODE_PREP_FORCE_DROP=N` (teste): descarta um em cada N no lançamento.
- Fora desta rodada: preparar o decode do rascunho durante o catch-up. Motivos: o lote do rascunho carrega linhas de estado do alvo (h_nextn na placa ou cópia no host), no modo mesclado traz os pares adiados, a apara com nova tentativa (478d44122) chama `seq_rm` na memória do MTP depois de uma falha, e essa memória é um cache comum, sem o mecanismo de desfazer. Valor estimado: até 0,16 ms por passo sob rastreio (~1 %, inferência), abaixo do limite de 2 % da regra das corridas.

| corrida | binário | tok/s, 4 quentes | passo | GPU0 | GPU1 | VRAM | md5 |
|---|---|---|---|---|---|---|---|
| base guardada `full_i10_n4` | t71 | 589,2 | 12,66 ms | 84 % 202 W | 90 % 185 W | 15556 MiB | d885f7f1 fb480d8e 3bcdfe47 45a50448 97302e02 acb7900a 8685b00d f1cdbf2d |
| decisão `full_i12_n4` | t75, passos 1+2 | 605,8 | 12,33 ms | 88 % 204 W | 96 % 186 W | 15556 MiB | os mesmos 8 |

Na decisão: 1153 preparações, 1153 lançadas, 0 descartes, 0 recusas, aceitação 0,827 (igual), prefill da rodada 1 6764 tok/s (base 6780, dentro do ruído, a preparação não age no prefill), 0 falhas de vaga nas 16 linhas de diagnóstico, nenhuma linha de erro no log.

Casos de queda para o caminho sem preparação e como foram testados (`opt/multislot/prep_fallback_test.py`, servidor novo para chave desligada, ligada e ligada com `LLAMA_DECODE_PREP_FORCE_DROP=2`, mesmo binário t75):
- slot para por texto (stop "DOCUMENTO B", 9 tokens), slot para por max_tokens (48), dois slots com 256, quatro saindo juntos: o lote preparado seguinte já sai sem o slot que parou (a parada é decidida antes do rascunho). md5 iguais nas três corridas: d2922ff3, ec4d811a, bbc3e562, e2a54014.
- pedido novo entrando com três gerando (fase E): com prompt pendente o servidor não prepara. md5 iguais nas três corridas (33a0091a, d90cb8aa, ac7d4ccb, eae9210e), contagens de tokens certas.
- descarte forçado: 147 de 295 preparações descartadas e refeitas pelo caminho comum, saída idêntica à da chave desligada. 0 falhas de vaga.
- lote diferente do preparado, rascunho mais curto, memória editada antes do lançamento: mesmo caminho do descarte forçado (`decode_prep_drop`). Não ocorreram naturalmente em nenhuma corrida (contadores 0).
- recusa da apara do contexto MTP (fase 1 do teste de sala): o rascunho que falha não chama a preparação. Teste de sala PASS.

## Validação do binário final (`bin_wip_t75_ur`, chaves ligadas sobre o conjunto candidato)

- 977K, um pedido: prefill 9077,1 -> 9093,3 tok/s, geração 261,3 -> 264,0 tok/s (+1,0 %), md5 cc7e71c4. Prefill GPU0 99 % 341 W / GPU1 100 % 326 W (50-300K), 98 % 351 W / 100 % 336 W (300-700K), 97 % 313 W / 98 % 300 W (700-977K). Geração GPU0 94-95 % ~199 W, GPU1 93-95 % ~178 W (base 92-94 % ~200 W, 89-94 % ~177 W). Pico 15544 MiB. 1523 preparações, todas lançadas.
- Chegada (3 gerando, o 4º faz prefill de 227K): durante 25,2 / 28,0 / 26,8 tok/s, média 26,7 (pedido: não abaixo de 26,7), prefill 7090 tok/s (pedido 7098 de média de três, corridas de referência 7086 a 7111), GPU0 95 % 320 W, GPU1 99 % 302 W. Antes 149,8 / 166,8 / 152,0, depois 152,8 / 171,6 / 164,2 (referência 151,8 / 168,4 / 161,2). Pico 15556 MiB. md5 do slot 3 igual (6f0778d8), dos slots 0 e 2 diferente da referência t68: o passo da chegada mudou (classe composição).
- `ms_qa.py`: 10 de 10 agulhas, os 4 md5 iguais aos da rodada 7.
- Vazamento em contexto cheio (`results/multislot/impl12/leak_full_run12.sh`, cópia de `leak_full_run7.sh`): P0 com B1 e B2 idêntico em texto, ids e 64 x 20 logprobs (diferença máxima 0) nos três passos: seq 6d8d960e, conc d51cf0dd, conc8 a447e342, os mesmos da rodada 7.
- `state_func_set.sh` (ligado contra desligado): 12 de 12 respostas iguais, salvamento e restauração do arquivo iguais.
- `mtp_room_test.sh`: PASS, nenhum erro HTTP, 2 aparas com nova tentativa (como no t71), sem expurgo, sem assert.

## Pausa que sobra na geração com 4 agentes quentes

Medido: o passo caiu 0,33 ms (12,66 -> 12,33). A pausa medida antes era ~0,6 ms por passo (1,10 ms sob rastreio menos 0,50 de inflação). Sobra ~0,27 ms por passo (~2 %, inferência, sem rastreio novo), em três pedaços conhecidos: a cauda do pós-processamento por slot e a preparação do decode do rascunho depois do catch-up (0,18 + 0,16 ms sob rastreio), a amostragem do rascunho dos 4 slots (sincronização e CPU, ~0,18 ms sob rastreio, depende do token e não se move) e o lançamento do alvo preparado (cópia dos ids e entradas PLE). Móvel com causa conhecida: só a preparação do rascunho durante o catch-up, até ~1 % (inferência), com os bloqueios descritos acima. Uso medido na geração: GPU0 88 %, GPU1 96 %. O resto do passo é trabalho de GPU (grafos ~10,4 ms e troca entre placas ~1,1 ms no rastreio da rodada 11). Parei aqui pela regra das corridas: o próximo item tem valor estimado abaixo de 2 % e não justifica corrida de decisão. Se o usuário quiser o último ~1 %, o trabalho é estender o desfazer à memória do contexto MTP.

## Corridas de GPU

18 servidores. 9 do teste funcional (3 filas de 3: t73 e t74 foram desperdício meu, na t73 o contador não aparecia no log e nas duas a preparação quase não acontecia por um erro meu no tamanho do rascunho, que usava o limite do slot e não o `--spec-draft-n-max`, corrigido no t75), 1 corrida de decisão, 8 de validação (977K, chegada, QA, vazamento com 2 servidores, sala, estado com 2 servidores). Compilações: pré-compilação, t72, t73, t74, t75 e a recompilação de `build/` a partir do HEAD.

## Estado final

- Binário a usar: `$MODELS_DIR/qwen4/bin_wip_t75_ur` (código igual a 1aee4af60), com `LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1`. As duas chaves estão desligadas por padrão. Nem a produção nem a candidata foram tocadas.
- Fork: HEAD 1aee4af60 (63a63c005 e 1aee4af60 sobre 478d44122), árvore limpa, nada enviado. `build/` recompilado do HEAD: `libllama` e `libggml-cuda` iguais por cmp a `bin_wip_t75`, `libggml-base` difere só no hash de commit embutido.
- Nenhum `llama-server` rodando. nvidia-smi às 07:52: GPU0 1 MiB, 0 %, 57,6 W. GPU1 1 MiB, 0 %, 53,6 W.
- Nenhuma linha "NVRM: Xid" desde 07:00. Swap 0. `pin_server.sh` (PID 8376) intacto.
- Anomalias: nenhuma queda, travamento ou falta de memória. Todos os 18 logs de servidor terminam em "cleaning up before exit..." seguido da linha `decode_prep:` (quando ligada), sem linha de erro, abort ou assert. No log da sala, 2 "failed to find a memory slot" do contexto MTP, que são a apara com nova tentativa prevista.
- Arquivos novos fora do fork: este arquivo, `opt/multislot/prep_fallback_test.py`, `results/multislot/impl12/` (filas, saídas, `leak_full_run12.sh`, cópias da divisão dos commits), `results/multislot/full_i12*_n4.*`, `full_server_i12*_n4.log`, `leakfull12_*`, `impl10/room_t75p.*`, linha `s977_l3_s1x_i3_i12` em `results/pp977.txt`, seção das 07:50 em `results/state_func.txt`, logs `results/build_t7{2,3,4,5}.log`, binários `bin_wip_t7{2,3,4,5}{,_ur}` (t72 a t74 contêm versões intermediárias, não usar). `live_slot0..3.txt` receberam os textos (acrescentados).
