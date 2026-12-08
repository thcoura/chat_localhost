# Implementação, rodada 7 (etapa E): geração e prefill independentes nas placas (2026-12-08 02:31 a 03:20)

Veredito: progresso sim. Cenário F1.4 (3 agentes gerando a ~240K, o 4º fazendo prefill de 227K, teto k=1), base -> novo (`bin_wip_t68_ur`, média de 3 corridas): agente gerando durante o prefill de outro 23,2 -> 26,7 tok/s (corrida principal 25,3 / 28,1 / 26,9 contra 21,5 / 24,6 / 23,5), prefill de quem chega 6258 -> 7098 tok/s (7111 / 7096 / 7086), GPU0 91 % 288 W -> 95-96 % 318-319 W, GPU1 99 % 266 W -> 99 % 301 W, pico de VRAM 15554 -> 15556 MiB. Passou em todos os requisitos de correção: desligado dá os 8 md5 da base, md5 repetem entre corridas com a mesma chegada, 0 falhas de vaga, QA 10/10, vazamento nulo bit a bit, estado 14/14, 977K com md5 cc7e71c4 e mesma velocidade.

Base guardada (não repetida): `bin_wip_t64_ur`, gerando 21,5 / 24,6 / 23,5 tok/s, prefill 6258 tok/s, TTFT 36,4 s, maior pausa 0,173 s, GPU0 91 % 288 W, GPU1 99 % 266 W, pico 15554 MiB.

Para ligar: acrescentar `LLAMA_SPLIT_GEN_ALONE=8 GGML_META_LANE_SEQ=1` ao conjunto recomendado. As duas chaves vêm desligadas por padrão. O script `serve_qwen4_tensor.sh` não foi alterado.

## Passo 1: ubatch de geração sem tokens de prompt

- Commit 4506bb51f. `src/llama-batch.cpp`, `split_equal`: com `LLAMA_SPLIT_GEN_ALONE=N` (padrão 0, desligado), quando há conjuntos de sequências com até N tokens restantes e outros com mais, o ubatch leva só os curtos. O prompt de D sai em ubatches só dele. `tools/server/server-context.cpp`, `pre_decode`: com a chave, o orçamento de `LLAMA_SERVER_GEN_PROMPT_UB` vira k*n_ubatch exato (sem os 2 tokens que dividiam o primeiro ubatch).
- Corrida (t65, 1 corrida): gerando 22,3 / 24,8 / 23,7 tok/s, prefill 6278 tok/s, TTFT 36,3 s, maior pausa 0,151 s, GPU0 91 % 284 W, GPU1 100 % 264 W, pico 15556 MiB. Sem ganho sozinho, como previsto: é a pré-condição do passo 2.
- md5 mudam por construção (ubatch de geração de 6 tokens, pedaços do prompt deslocados em 2): D 6f0778d8, gerando 1bdb8d2c / 20acf225 / 9706f4ab.

## Passo 2: ordem entre lanes por (tensor, sequência)

Commit f3517086a, chave `GGML_META_LANE_SEQ=1` (padrão desligado), cabeçalho novo `ggml/include/ggml-meta-lane-seq.h`.

O que mudou:
- `src/llama-context.cpp`, `process_ubatch` e `lane_seq_mask`: cada grafo recebe uma máscara de sequências. Ela inclui as sequências do ubatch e toda sequência cujas linhas de estado recorrente o grafo lê, move ou copia. Motivo: `find_slot` do estado recorrente (`src/llama-memory-recurrent.cpp:683-708`) troca células entre sequências e o grafo copia as linhas de [head, head+n_rs) (`src/llama-graph.cpp:4325-4330`), inclusive de sequências fora do ubatch. Método novo `llama_memory_recurrent_context::get_seq_mask`.
- `ggml/src/ggml-backend-meta.cpp`: para os tensores de estado cujas linhas pertencem a células ou pools de uma sequência (caches K/V e do indexador, tabela de chaves agrupadas, tabelas de pools DEVTAB, estado recorrente, reconhecidos pelo nome), guarda o último subgrafo por (tensor, sequência) e espera só os toques com sequência em comum. As linhas `h_nextn_dev` são linhas do lote, não células: ordem por faixa de linhas (o contexto passa a faixa do ubatch). Qualquer outro tensor de estado mantém a ordem por tensor. Grafo sem máscara (deslocamento ou cópia de cache) é barreira total nas lanes. A sincronização de uma lane limpa as tabelas dela. O rastreio de classes da corrida de teste mostrou só `h_nextn_dev` fora da classe por sequência.
- Evento antecipado de `h_nextn` no lote misto gravado só na lane 0 (`ggml_backend_meta_event_record_own`). O evento da meta cobria todas as lanes, então o rascunho do MTP esperava os ubatches de prompt.
- Linhas comuns a todas as sequências (lista da rodada 6): as 8192 linhas de preenchimento da tabela compacta e a linha sentinela n_kv só são lidas como entradas mascaradas (valor finito, peso zero exato) e as escritas de preenchimento caem só nelas (`llama-memory-hybrid-idx.cpp:1496-1517`, células livres ou que não são rep, vaga de preenchimento). Por isso a chave exige as chaves agrupadas compactas e fica desligada sem elas. `devtab_sync` só acrescenta linhas da própria sequência. `h_nextn_dev` tratado por faixa.
- Reuso de células e vagas: `llama_memory_hybrid_idx` chama um gancho antes de toda edição que libera, move ou copia células de uma sequência (`seq_rm`, `seq_cp`, `seq_keep`, `seq_add`, `seq_div`, `clear`, `state_read`). O contexto então espera as lanes que ainda têm grafos daquela sequência. Assim nenhuma célula ou vaga liberada é reusada por outra sequência enquanto um grafo em voo ainda a escreve. `seq_rm` além da última posição não conta como edição. Células compartilhadas (`seq_cp` ou token de várias sequências) transformam todo grafo em barreira.

Corridas:

| corrida | binário | gerando durante, por agente | prefill de quem chega | TTFT | maior pausa | GPU0 / GPU1 na janela | pico de VRAM |
|---|---|---|---|---|---|---|---|
| base guardada | t64 | 21,5 / 24,6 / 23,5 | 6258 | 36,4 s | 0,173 s | 91 % 288 W / 99 % 266 W | 15554 MiB |
| passo 1 | t65 | 22,3 / 24,8 / 23,7 | 6278 | 36,3 s | 0,151 s | 91 % 284 W / 100 % 264 W | 15556 MiB |
| passo 2, primeira versão | t66 | 15,0 / 15,8 / 16,7 | 4288 | 53,1 s | 0,218 s | 67 % 207 W / 93 % 191 W | 15556 MiB |
| passo 2, diagnóstico | t67 | 15,3 / 17,0 / 16,2 | 4294 | 53,0 s | 0,221 s | 67 % 207 W / 93 % 191 W | 15556 MiB |
| passo 2, final | t68 | 25,3 / 28,1 / 26,9 | 7111 | 32,1 s | 0,216 s | 96 % 319 W / 99 % 301 W | 15556 MiB |
| final, repetição 1 | t68 | 25,2 / 28,0 / 26,8 | 7096 | 32,1 s | 0,221 s | 95 % 318 W / 99 % 301 W | 15554 MiB |
| final, repetição 2 | t68 | 25,1 / 27,9 / 26,7 | 7086 | 32,2 s | 0,217 s | 95 % 318 W / 99 % 301 W | 15554 MiB |

- A primeira versão piorou. A corrida de diagnóstico (contadores atrás de `GGML_META_LANE_SEQ_DEBUG`) mostrou 0 barreiras e 3445 esperas do gancho, cada uma uma sincronização de todas as lanes: o servidor chama `seq_rm(slot, pos_next, -1)` a cada iteração para o slot em prefill (`server-context.cpp:4566`, não remove nada) e para quem gera depois da aceitação (`:5429`) com a lane 0 ainda marcada em voo. Correção: `seq_rm` sem efeito não aciona o gancho e o gancho espera só as lanes que têm a sequência. Na versão final sobram ~775 esperas por corrida, quase todas da lane 0 (a geração, que já está no fim).
- Com 4 agentes chegando juntos (rodada 1 do QA): prefill agregado 7654 -> 8436 tok/s, GPU 96 % 328 W / 98 % 310 W, TTFT na ordem de chegada 26,4 / 53,7 / 83,0 / 115,9 s (antes até 127,7 s).
- Antes da chegada os três geram a 149,8 / 166,8 / 152,0 tok/s, igual à base.

Evidência de correção (binário final t68, chaves ligadas salvo indicação):
- Desligado (ms_full N=4 `--ids2`): os 8 md5 da base (d885f7f1, fb480d8e, 3bcdfe47, 45a50448, 97302e02, acb7900a, 8685b00d, f1cdbf2d). Geração com os 4 quentes 592,2 tok/s (base 591,9), passo 12,58 ms.
- Determinismo: as corridas t68 repetição 1 e 2 entraram na mesma iteração (tarefa 729 no log) e deram os 4 md5 idênticos (D 6f0778d8, gerando 05c73276 / 20acf225 / 4341f48c). A corrida final t68, a de diagnóstico t67 e o passo 1 t65, sem a relaxação, entraram na tarefa 730 e deram os 4 md5 idênticos entre si (6f0778d8, 1bdb8d2c, 20acf225, 9706f4ab). Ou seja: com a mesma composição, a ordem relaxada dá exatamente os valores da ordem por tensor. A diferença 729 contra 730 é o momento da chegada do pedido pelo HTTP, já documentada na rodada 4 (classe i). O md5 de D é o mesmo nas 5 corridas.
- `LLAMA_KPOOL_SLOT_DIAG=1` nas duas repetições: zero ubatches com pool ruim, zero ausentes, mortos, compartilhados, leituras e escritas de preenchimento, em todos os slots, alvo e rascunho.
- QA com 4 agentes (`ms_qa.py`): 10/10 agulhas, 16 códigos que não são agulhas (igual às rodadas 4 e 5).
- Vazamento em contexto cheio (`results/multislot/leak_full_run7.sh`, cópia do script da rodada 6 com o binário e as chaves novas): P0 com B1 e com B2 idênticos em texto, ids e nos 64 x 20 logprobs (diferença máxima 0) nos três passos. seq 6d8d960e (igual à rodada 6), conc d51cf0dd, conc8 a447e342 (os concorrentes mudam por composição, classe i). B1 e B2 diferem entre si como devem.
- 977K, um pedido: prefill 9080,9 tok/s (base 9074,8), geração 262,6 tok/s (base 263,0), md5 cc7e71c4. GPU0 99 % 352 W / GPU1 100 % 333 W (50-300K), 98 % 356 W / 100 % 339 W (300-700K), 97 % 318 W / 98 % 299 W (700-977K). Pico 15544 MiB.
- state_func (`GGML_META_LANE_SEQ=1` contra 0, ambos com `LLAMA_SPLIT_GEN_ALONE=8` e o conjunto recomendado): 14 de 14 respostas idênticas, inclusive pares concorrentes e restauração da RAM e do disco.
- Teste funcional com contexto de 65536 (`ctx_guard_test.py`, antes da corrida do passo 2): PASS, A e B com 2214 números consecutivos corretos depois que D foi encerrado no estouro (caminho de `seq_rm` com grafos em voo).

## Passo 3: teto por iteração como limite de fila

Não feito. Pelo critério do pedido, só se o prompt seguisse faminto pelo teto. Não segue: as placas estão a 95-96 % e 99 % na janela. A conta pelo trabalho medido: o prompt a 7111 tok/s usa ~76 % do que faz sozinho (~9300 tok/s a 227K-240K), e a geração de 3 x 26,8 = 80 tok/s usa ~17 % do que os três fazem sem prompt (469 tok/s a ~95 % de uso). Soma ~93 % (inferência). Um limite de fila só trocaria velocidade de prompt por velocidade de geração, sem aumentar o total. Corridas: 0.

## O que ainda limita, em ordem

1. Placas quase cheias no regime misto: GPU0 95-96 % 318-319 W, GPU1 99 % 301 W, contra 98-99 % 340-356 W e 100 % 326-339 W no prefill sozinho. O que sobra está nos watts (20-35 W por placa), não no uso. Trabalho a extrair aqui: pouco, da ordem de 5-10 % (inferência pela diferença de potência).
2. A GPU1 é o gargalo em todos os modos mistos (99 % contra 95-96 % da GPU0). Causa não determinada.
3. O ritmo da iteração é o do prompt: uma ubatch de 512 por iteração (k=1), ~71 ms por iteração (inferência: 1,9 token por iteração por agente a 26,7 tok/s). Quem gera anda nesse ritmo. Mudar isso é escolha de prioridade (k ou limite de fila), não ganho de vazão.
4. Maior pausa entre tokens subiu de 0,173 para 0,216-0,221 s.
5. Thread principal a ~98 % de CPU em todos os modos.
6. Esperas do gancho: ~775 por corrida, na lane 0. Custo não medido em separado. Em 61 dessas esperas da corrida final a lane 0 tinha em voo um grafo cuja máscara incluía D (célula recorrente de D dentro da faixa de cópia), e nesses passos a geração volta a esperar o prompt.
7. Geração com os 4 quentes: 592,2 tok/s, passo 12,58 ms, GPU 93 % ~205 W / 93 % ~185 W (rodadas anteriores). Carga limitada por memória, o que resta são kernels por passo (F4).

Ponto a endurecer, sem efeito medido: a classe de cada tensor de estado fica em cache pelo endereço do tensor. Se um tensor de estado fosse liberado e outro tomasse o mesmo endereço durante a vida do servidor, a classe poderia ficar errada. Hoje esses tensores vivem o servidor inteiro. Conferir o nome no acerto do cache resolveria.

## Corridas de GPU

- Passo 1: 1 (cenário).
- Passo 2: 4 (teste funcional de 65536, ~1 min; cenário t66 com o defeito; diagnóstico t67; cenário t68).
- Passo 3: 0.
- Validação do binário final: 7 (repetição 1 do cenário com diagnóstico de vagas, repetição 2 para ter um par com a mesma chegada, ms_full desligado, QA, vazamento com 2 servidores, 977K, state_func com 2 servidores).
- Total: 12 corridas, 14 servidores. Compilações: t65, t66, t67, t68.

## Estado final

- Binários: `$MODELS_DIR/qwen4/bin_wip_t68_ur` (final, igual ao HEAD), `bin_wip_t68`. Intermediários `bin_wip_t65{,_ur}` (passo 1), `bin_wip_t66{,_ur}` (passo 2 com o defeito do gancho, não usar), `bin_wip_t67{,_ur}` (defeito + contadores, não usar).
- Fork `$MODELS_DIR/qwen4/llama-p2p`: HEAD f3517086a sobre 4506bb51f e 2e03d910c. Árvore limpa, nada enviado. `build/` igual a `bin_wip_t68` (cmp de libllama, libggml-cuda, libggml-base, libggml-cpu, llama-server, libllama-server-impl, libllama-common).
- Nenhum `llama-server` rodando. nvidia-smi: GPU0 1 MiB, 0 %, 60 W. GPU1 1 MiB, 0 %, 55 W.
- Nenhuma linha "NVRM: Xid" desde 02:30. Swap 0. `pin_server.sh` intacto. Produção, `bin_q4_t18`, `$LLAMA_UPSTREAM_DIR` e a porta 8080 não tocados.
- Anomalias: nenhuma queda, travamento ou falta de memória. O defeito de desempenho da primeira versão do passo 2 foi meu e foi corrigido antes da validação.
- Arquivos novos: este arquivo, `results/multislot/impl7_queue.sh`, `leak_full_run7.sh`, `leakfull7_b{1,2}.json`, `leakfull7_b{1,2}.gpu.csv`, `leakfull7_server_b{1,2}.log`, `leakfull7_run.out`, `full_i7{s1,smoke,s2,s2dbg,s2b,s2c,s2d,off,qaon}_n4.*`, `impl7_build_t6{5,6,7,8}.out`, `impl7_q977.out`, `impl7_state.out`, `impl7_queue.out`. Linha `s977_l3_s1x_i3_i7on` em `results/pp977.txt`, state_func das 03:15 em `results/state_func.txt`. `live_slot0..3.txt` receberam os textos (acrescentados).
