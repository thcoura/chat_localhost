# Implementação, rodada 10: o contexto do rascunho MTP fica sem células com quatro agentes longos (2026-12-08 05:05 a 05:40)

A anomalia A é defeito da candidata e está corrigida no commit 478d44122 (`bin_wip_t71_ur`). Causa: o contexto do rascunho MTP (65536 células, 4 x 16384) fica cheio porque a janela de 16384 só é aparada a cada 2048 posições e cada sequência chega a ~18,9K células. Na candidata essa falta vira HTTP 500 para os quatro pedidos em curso (`LLAMA_MTP_MERGE_MAX_SEQS=1` e `LLAMA_SERVER_GEN_PROMPT_UB=1` abriram o caminho fatal). O t18 tem a mesma falta de células, mas nele ela só derruba o rascunho (26052 vezes ontem, perda de velocidade, nenhum erro para o cliente).

## A. Mecanismo

- A restauração não foi a causa dos HTTP 500. Os 15 erros da fase de continuação são 8 HTTP 500 de "failed to process speculative batch" (dois eventos, 4 pedidos cada, lote do rascunho de 518 tokens) e 7 erros de conexão depois que o servidor abortou com `llama-memory-hybrid-idx.cpp:200: GGML_ASSERT(ps.owner[s] < 0 || ps.nref[s] == 0) failed` (última linha de `server_r3.log`).
- O cache que acaba é o do contexto MTP. As linhas "failed to restore state with size ~12 MB" saem com nível W, que é o ramo do estado do rascunho em `tools/server/server-slot-sched.cpp:245-256` (o do alvo é E). 12 MB para ~17,5K células é uma camada só (o MTP).
- Conta (f3517086a): `common/speculative.cpp:2364-2395` apara a janela só quando o corte avança mais que `win/8` = 2048 posições, e o lote de prompt soma até 512. Uma sequência fica entre 16384 e ~18944 células. O comentário de `LLAMA_MTP_N_CTX` (`speculative.cpp:3461-3463`) exige janela <= N/n_seq "so the cells never run out", e a folga quebra isso. 17463 > 16384 no log é exatamente isso.
- Caminho fatal: `speculative.cpp:2347-2353` (catch-up de `process()` devolve false) leva a `tools/server/server-context.cpp:5150-5160` (throw "failed to process speculative batch"), que encerra com erro todos os slots do lote.
- Por que fatal só na candidata:
  - 9e588ecef (`LLAMA_MTP_MERGE_MAX_SEQS=1`, `speculative.cpp:2252-2265`): com mais de uma sequência o catch-up é decodificado na hora, não adiado para o rascunho. A falta de célula cai em `process()` (fatal) e não mais no rascunho mesclado (`speculative.cpp:2512-2516`, não fatal). São os eventos da fase principal (lotes de 4 e 8).
  - 4cb2dbb6c (`LLAMA_SERVER_GEN_PROMPT_UB=1`): enquanto alguém gera, o prompt entra em lotes de 512 e `LLAMA_MTP_PROMPT_WINDOW=512` passa todos os tokens ao rascunho. A cauda de 16384 do prompt fica densa (antes 1/4, lotes de 2048). É o lote de 518 da fase de continuação.
- Restauração: o estado do rascunho de ~17,5K células não cabe no que os outros slots deixam. O servidor limpa o slot, apaga slots ociosos de outros agentes um por um (`server-context.cpp:1913-1937`, "purging slot") e refaz o prompt inteiro. No log de 08/12: 7 falhas e 4 expurgos em cascata. 2 s depois veio o abort.
- Abort (inferência, não reproduzido isolado): no `kpool_layout_update` uma sequência menor empurra seus grupos antes que as maiores soltem os delas. Com o contexto MTP quase cheio e células de slots expurgados reusadas por slots restaurados, nenhuma vaga compacta fica livre e o assert dispara. O t18 tem o mesmo assert (`a72a92ff9:src/llama-memory-hybrid-idx.cpp:168`).

Reprodução (`opt/multislot/mtp_room_test.sh`, tamanhos reais, um servidor, ~1 min): fase 1, três prompts de 20,5K entram enquanto um quarto slot gera e depois o quarto recebe o seu. Fase 2, a conversa 0 sai para o cache e volta enquanto os slots 1-3 seguem com as suas.

| corrida | binário | resultado |
|---|---|---|
| t68 | f3517086a | 4 x HTTP 500 no lote de 518 (`pos=21909`) |
| t68b | f3517086a | igual (fase 2 ainda sem pressão, desenho corrigido) |
| t68c | f3517086a | 4 x HTTP 500 e "failed to restore state with size 12040216" seguido de "purging slot 1" |
| t68 com `GENPROMPTUB=0` (só essa chave desligada) | f3517086a | PASS, zero falhas |
| t71 | 478d44122 | PASS, 2 aparas registradas (lotes de 518 e 516, retry rc=0), zero erros HTTP |

Correção (478d44122, padrão ligado, chaves só para desligar):
- `decode_dft` em `common/speculative.cpp:2092`: só quando a decodificação do rascunho devolve 1, cada sequência acima da sua parte n_ctx/n_seq (menos os seus tokens no lote e uma folga de parte/8) é aparada a partir da posição mais antiga, como a janela já faz, e a decodificação roda mais uma vez. Decodificação que cabe não muda. Vale para `process()`, rascunho e `flush_deferred`. `LLAMA_MTP_ROOM_RETRY=0` desliga. Mantém as duas chaves e o ganho delas.
- `server-slot-sched.cpp:251-264`: estado do rascunho que não cabe deixa o alvo restaurado e o rascunho do slot começa vazio, sem refazer o prompt e sem expurgar outros slots. `LLAMA_SERVER_DRAFT_RESTORE_SOFT=0` volta ao antigo. Não exercitado por corrida aprovada (a apara de cima evitou a pressão na fase 2 do t71).
- `src/llama-memory-hybrid-idx.cpp:177-215, 744-746, 854-859`: grupo sem vaga livre durante a atualização é adquirido depois de todas as liberações, em vez do assert. Só age onde antes abortava. Não exercitado por corrida.

O que o cliente via: HTTP 500 com `decode() failed: failed to process speculative batch` para os 4 pedidos em curso, os tokens gerados perdidos. O slot e a entrada do cache seguem válidos (a entrada não é apagada numa falha de restauração, os slots ficam com seus tokens). Na restauração que falha o cliente não vê erro, só a demora do prefill completo, mas outros agentes perdem o slot (expurgo). Depois do abort, conexão recusada para todos.

## B. Mensagens da fase principal

Significado no fork:
- `init_batch: failed to prepare attention ubatches` e `decode: failed to find a memory slot for batch of size N`: a decodificação do contexto MTP não achou N células livres. Retorna 1 sem calcular nada.
- `spec draft: llama_process[0] returned 1`: o rascunho do passo é abandonado (sem rascunho naquele passo). No modo mesclado os pares de catch-up daquele lote se perdem, o máximo da sequência no rascunho não avança, a janela para de aparar e o rascunho falha em todos os passos até uma sequência terminar.
- `spec process ... failed`, `srv decode: failed to process speculative batch`, `update_slots: decode() failed`: fatal. Exceção, `send_error` para todos os slots do lote, pedidos encerrados, sem nova tentativa no servidor. O cliente do AIME refez os 12 em silêncio.

Contagem (`results/multislot/impl10/logstat.py`):

| mensagem | produção t18 (07/12, 3,60 h) | candidata m68 (08/12, 1,09 h) |
|---|---|---|
| init_batch / no memory slot | 26052 / 26052 | 7 / 7 |
| spec draft returned 1 | 26052 (+1 com -1) | 2 |
| spec process failed | 0 | 5 |
| failed to process speculative batch (srv) | 0 | 5 |
| send_error | 0 | 20 |
| state_read_meta / failed to restore | 0 / 0 | 7 / 7 |
| purging slot | 0 | 4 |
| GGML_ASSERT | 0 | 1 |
| por hora, falhas de rascunho | 3813 / 9220 / 12988 / 31 | hora 0: 5 sem célula (3 fatais), hora 1: 2 sem célula (2 fatais), 7 restaurações falhas |
| tamanhos de lote | 8 (26026), 6-12 (26) | 4 (4), 8 (1), 518 (2) |

Consequência:
- Saída: nenhuma das duas formas muda o texto aceito (o rascunho não decide tokens). Na candidata a consequência é pedido perdido: fase principal 12 pedidos derrubados depois de 12,5K a 27,9K tokens, 217108 tokens jogados fora e refeitos pelo cliente, ~8,5 min de 62 a 424 tok/s (inferência).
- Velocidade na produção: 15 sequências de falhas, 310 s no total (2,4 % da corrida), a maior 61 s com 5271 falhas seguidas. Velocidade por slot (tg_3s) dentro delas 87,5 tok/s contra 112,5 fora (-22 %). Na corrida inteira ~0,5 % (inferência: 2,4 % do tempo a -22 %).
- Correção: a mesma de A (`decode_dft`) cobre o rascunho mesclado também, então a sequência de falhas some no binário corrigido. Na candidata era obrigatório corrigir (pedidos perdidos).

## Teste acrescentado

`opt/multislot/mtp_room_test.sh` (servidor novo com a linha da candidata e outro binário, cópia do script em `results/multislot/impl10/serve_room_<TAG>.sh`) e `opt/multislot/mtp_room_test.py` (cliente). Passa se todos os pedidos respondem 200 com todos os tokens e o servidor fica vivo. Conta no log as mensagens acima. Resultado vai para `results/state_func.txt`. `state_func_set.sh` ganhou duas linhas de cabeçalho apontando para ele.

## Validação do binário final (`bin_wip_t71_ur`, 478d44122)

- Reprodução: PASS (tabela acima).
- `state_func_set.sh` (correções ligadas contra desligadas sobre o conjunto candidato): 14 de 14 idênticas, mesmos hashes da rodada 7.
- ms_full N=4 `--ids2` com o ambiente de `full_i7off_n4` (o arquivo guardado dos 8 md5 e dos 592,2): os mesmos 8 md5 (d885f7f1, fb480d8e, 3bcdfe47, 45a50448, 97302e02, acb7900a, 8685b00d, f1cdbf2d). Geração com 4 quentes 589,2 tok/s (guardado 592,2, -0,5 %, dentro do ruído), passo 12,66 ms (12,58), aceitação 0,827 (0,827). GPU0 84 % 202 W, GPU1 90 % 185 W na geração. Prefill da rodada 1 6780 tok/s, GPU0 74 % 268 W, GPU1 88 % 254 W. Pico 15556 MiB. Nenhuma apara disparou. Não rodei ms_full com o conjunto candidato inteiro: não há md5 guardado para ele.
- 977K, um pedido, conjunto candidato: prefill 9077,1 tok/s, geração 261,3 tok/s, md5 cc7e71c4. GPU0 98 % 350 W / GPU1 100 % 330 W (50-300K), 98 % 351 W / 100 % 337 W (300-700K), 97 % 315 W / 98 % 298 W (700-977K). Pico 15544 MiB.

## Corridas de GPU

8 corridas, 9 servidores: 5 da reprodução (t68, t68b, t68c, t68 sem GENPROMPTUB, t71), state_func (2 servidores), ms_full, 977K. A t68b foi desperdício meu (fase 2 sem pressão). Compilações: t71 e a recompilação de `build/` a partir do HEAD.

## Estado final

- Binário a usar: `$MODELS_DIR/qwen4/bin_wip_t71_ur` (código igual a 478d44122).
- Fork `$MODELS_DIR/qwen4/llama-p2p`: HEAD 478d44122, árvore limpa, nada enviado. `build/` recompilado do HEAD: `libllama`, `libggml-cuda`, `libggml-cpu` iguais por cmp a `bin_wip_t71`. `libggml-base`, `libllama-common`, `libllama-server-impl` e `llama-server` diferem só no hash de commit embutido (t71 compilado antes do commit), como nas rodadas 8 e 9.
- Nenhum `llama-server` rodando. nvidia-smi: GPU0 1 MiB, 0 %, 60 W. GPU1 1 MiB, 0 %, 55 W.
- Nenhuma linha "NVRM: Xid" desde 05:10. Swap 0. `pin_server.sh` (PID 8376) intacto. Produção, candidata, `bin_q4_*`, `$LLAMA_UPSTREAM_DIR` e as portas 8080/8082 não tocados.
- Anomalias nas minhas corridas: nenhuma queda nem travamento. O abort de 05:01 é da fila do usuário.

## Candidata

O script `serve_qwen4_multi.sh` NÃO deve ser promovido como está (`bin_q4_m68`): com quatro agentes longos derruba pedidos com HTTP 500 e pode abortar o servidor. Para ficar seguro: trocar o binário por uma cópia de `bin_wip_t71_ur` (por exemplo `bin_q4_m71`). As chaves podem ficar como estão, as correções vêm ligadas por padrão. Sem trocar o binário, a mitigação parcial é `GENPROMPTUB=0` (some a falha da continuação, perde o ganho de 26,7 tok/s durante o prefill de outro) e `LLAMA_MTP_MERGE_MAX_SEQS` desligado (volta a falha silenciosa do rascunho, perde ~12 %). Antes de promover vale um AIME curto com 4 agentes no t71 (não rodado).
