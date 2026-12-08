# Implementação, rodada 3: defeito da tabela compacta com vários agentes e tabelas de pools nas placas (2026-12-07 23:40 a 2026-12-08 00:20)

O defeito é real. Com 4 agentes disparou 29 vezes no contexto alvo (4 na rodada 1 e 25 na rodada 2 do ms_full) e, no pior momento, um agente teve 23 pools pontuados com a chave de um slot de preenchimento. A correção zera o contador. A saída muda só nos pedidos atingidos ou que dividem lote com eles (5 de 8 md5). A QA com 4 agentes deu 10/10 antes e depois. Velocidade igual dentro do ruído: 497,5 tok/s com o diagnóstico ligado, contra a base guardada de 503,5 sem ele. Com a mudança D sobre a correção, 4 agentes vão de 497,5 para 591,9 tok/s (+19 %) com saída idêntica.

## Parte 1: defeito da tabela compacta

### Mecanismo (código em 74ff7addc, `src/llama-memory-hybrid-idx.cpp`)

- `kpool_layout_update` (linha 535) percorre as sequências em ordem crescente de id (laço da linha 566). Para cada uma faz primeiro os cortes, com `pslot_release` em 595 (corte no fim) e 622-626 (reagrupamento inteiro), e depois os pushes em `push_pool` (551-564), que chama `pslot_acquire`.
- `pslot_acquire` (147-177): se `slot_of[rep]` aponta para um slot cujo dono é `rep`, retorna sem mexer (151-158), esteja o slot morto ou vivo. `pslot_release` (179-186) marca o slot como morto sem saber quantos pools o usam.
- Sequência que dispara:
  1. A sequência B libera células com `seq_rm`. Isso acontece no rascunho rejeitado ou no corte do turno antigo quando chega um pedido novo. Uma das células é a rep de um pool P vivo de B. `seq_rm` puxa a cabeça do cache para a célula liberada (`llama-kv-cache.cpp:458-462`).
  2. No decode seguinte, o primeiro ubatch põe um token da sequência A, com id menor que B, nessa célula, e esse token completa um pool Q de A com a mesma rep.
  3. O laço trata A antes de B. `pslot_acquire` acha o slot vivo de P e devolve sem contar o segundo usuário. Depois trata B, e o corte de P marca o slot como morto.
  4. Q fica vivo sem slot pelo resto da vida dele. `kpool_slot` devolve um slot de preenchimento para Q na escrita e em todas as leituras seguintes. Mais tarde o slot morto pode ir para outro pool (contado como "missing").
- Condições exatas, conferidas no código e na medição:
  - Precisa de duas sequências com células no cache, a de id menor decodificando no primeiro ubatch depois do `seq_rm` da maior. Nos ubatches seguintes do mesmo decode o corte de B já foi feito e não dispara.
  - Dispara com rascunho rejeitado (rodada 1: o slot 0 ainda gerava enquanto o slot 1 gerava e rejeitava) e com o corte do turno antigo de um pedido novo (rodada 2: o slot 0 gerando enquanto os slots 1 a 3 cortavam o turno anterior). Um slot gerando com os outros ociosos dispara quando um ocioso de id maior recebe pedido novo. Ociosos que não mexem no cache não disparam.
  - Uma sequência sozinha nunca dispara.
- O que o agente anterior disse e o que muda:
  - O mecanismo dele está certo.
  - Falta dizer que só o primeiro ubatch do decode dispara e que o corte do turno antigo dispara também, não só o rascunho rejeitado.
  - "Lixo até Q ser refeito" é otimista: Q fica quebrado até a sequência ser cortada antes dele, e o slot morto pode passar a outro pool.
  - A chave lida vem dos slots de preenchimento, preenchidos pelas entradas de enchimento a partir de células livres. Essas células podem ter restos de outro agente. Isso só afeta o escore do pool. A atenção lê as células do próprio agente, então o conteúdo de outro agente não entra na saída.
  - Não foi visto antes que o contexto do rascunho MTP também usa a tabela compacta e dispara muito mais (janela de KV com cortes contínuos). Lá o efeito é só na aceitação do rascunho. A saída é decidida pelo alvo.

### Diagnóstico (`LLAMA_KPOOL_SLOT_DIAG=1`, desligado por padrão)

- Commit 76b4a1be7. Cabeçalho novo `src/llama-kpool-diag.h` (struct, chave e `llama_kpool_slot_diag_take`).
- Em cada ubatch o diagnóstico classifica o slot de cada pool pontuado:
  - missing: sem slot, ou o slot foi para outra rep.
  - dead: slot marcado livre.
  - shared: slot lido duas vezes no mesmo ubatch.
  - pad reads: lido de um slot de preenchimento.
- Também conta os pools novos escritos em preenchimento (pad writes) e os pushes que acharam o slot ainda vivo (shared acquires, o gatilho).
- No servidor, `release()` registra uma linha WARN por pedido, para o alvo e para o rascunho.
- Saída inerte: os 8 md5 do t49 com o diagnóstico ligado são iguais aos da base guardada.

| contexto alvo, 4 agentes `--ids2` | antes (t49, sem correção) | depois (t50) |
|---|---|---|
| rodada 1, slot 0 | 4 gatilhos, 171 de 773 ubatches com pool ruim, até 4 por ubatch (360 missing, 34 dead) | 4 gatilhos, 0 pool ruim |
| rodada 1, slots 1 a 3 | 0 | 0 |
| rodada 2, slot 0 | 24 gatilhos, 854 de 861 ubatches com pool ruim, até 23 por ubatch (3293 missing, 9492 dead, 12785 leituras de preenchimento) | 31 gatilhos, 0 pool ruim |
| rodada 2, slot 1 | 1 gatilho, 760 de 770 ubatches com 1 pool ruim | 1 gatilho, 0 |
| rodada 2, slots 2 e 3 | 0 | 0 |
| contexto do rascunho | slots 0 a 2 nas duas rodadas, até 118 pools ruins por ubatch | 0 |

### Correção

- Commit 24a970a77, `src/llama-memory-hybrid-idx.{h,cpp}`, funções `pslot_acquire`, `pslot_release`, `pslot_get` e `pooled_init`.
- A flag `dead` virou uma contagem `nref` de pools vivos por slot. O push que acha o slot da sua rep soma um. O corte subtrai um, e o slot só fica livre no zero.
- Por que esta e não "todos os cortes antes dos pushes": a contagem cobre também células divididas por `seq_cp`. Com `seq_cp`, os dois pools vivos dividem o slot de forma legítima, e a troca de ordem ainda deixaria o corte de um matar o slot do outro.
- Com uma sequência só, nenhum slot tem mais de um usuário, então o caminho é o mesmo de antes. Medido: md5 cc7e71c4 a 977K.

### Validação

- 4 agentes a ~977K tokens, `--ids2`, t50 com o diagnóstico (`full_i3fix_n4`):
  - Todos os contadores de slot ruim em 0, alvo e rascunho.
  - 497,5 tok/s, passo 14,95 ms, GPU0 80 % / 182 W, GPU1 83 % / 167 W, pico de VRAM 15532 / 15528 MiB.
  - Referências: base guardada sem diagnóstico 503,5 tok/s (14,81 ms). t49 sem correção com diagnóstico 490,5 tok/s (15,17 ms). A diferença fica dentro dos ~2 % entre bases.
- md5 contra a base:
  - Rodada 1: muda só o pedido 0 (fca741e0 -> d885f7f1), o único da rodada 1 com pools ruins. Diverge no caractere 958, dentro de uma repetição ("DOCUMENTO Q" -> "DOCUMENTO R").
  - Rodada 2: mudam os 4. Slot 0 (2bcab7ec -> 97302e02) no caractere 33 e slot 1 (dd7f8e91 -> acb7900a) no caractere 75, os dois com pools ruins desde o começo da rodada. Slots 2 (7d8131f6 -> 8685b00d) e 3 (f93d726b -> f1cdbf2d) só nos caracteres 4862 e 4647 de ~5000, sem pool ruim próprio.
  - Leitura (inferência): os slots 2 e 3 mudam pelo histórico de lotes, porque a aceitação dos outros muda a composição dos lotes. Os pedidos 1 a 3 da rodada 1, sem pool ruim, ficaram iguais.
- 977K com 1 pedido (t50, 3000 tokens):
  - Prefill 9078,4 tok/s, geração 262,3 tok/s, md5 cc7e71c4.
  - 50-300K: GPU0 97 % / 344 W, GPU1 100 % / 326 W. 300-700K: 98 % / 351 W, 100 % / 335 W. 700-977K: 96 % / 311 W, 98 % / 296 W.
  - Pico de VRAM 15520 MiB nas duas.
- state_func (compact ligado contra desligado, o desligado não tem tabela e serve de referência): 14 respostas idênticas.

### QA com vários agentes (`opt/multislot/ms_qa.py`)

- Desenho:
  - Mesmo fluxo do ms_full: 4 agentes, cada um com um quarto de `ctx1m/context.txt` (~240K tokens, ~970K somados).
  - Rodada 2 com cache: a pergunta H1 da QA sobre o próprio quarto, os 4 gerando juntos.
  - Nota: códigos de agulha do quarto que aparecem na resposta, 3+2+2+3 = 10, mais os códigos de 8 dígitos hex que não são agulhas.
  - Roda pelo `ms_full_run.sh` com `CLIENT=` (chave nova do run, padrão inalterado).
- v1 (t50): 6/10. Os agentes 1 e 2 ignoraram a pergunta solta e seguiram o documento (LaTeX e código). É defeito do formato do teste, não da recuperação.
- v2: a pergunta ganhou marcador de fim e o começo da lista (texto omitido).
  - t50 corrigido: 10/10, 14 códigos que não são agulhas (agente 1: 2, agente 3: 12). O começo "01" induz o modelo a inventar registros antes dos reais.
  - t49 sem correção: 10/10, os mesmos 14.
  - Por agente, nas duas: agente 0 3/3, agente 1 2/2, agente 2 2/2, agente 3 3/3.
  - O defeito disparou no t49 (slot 0: 4 gatilhos na rodada 1, e na rodada 2 161 de 207 ubatches com até 2 pools ruins). A resposta do agente 0 na rodada 2 saiu com o mesmo md5 nos dois binários. Só o agente 2 mudou, no caractere 1131 de 1181, pelo histórico de lotes.

### O que isto significa para a produção (t18, `bin_q4_t18`, com o defeito)

- A produção usa `LLAMA_KPOOL_COMPACT=1 -np 4 --kv-unified`. Logo, sempre que um agente de id menor gera enquanto um de id maior rejeita rascunho ou começa turno novo, alguns pools recentes do agente menor passam a ser pontuados com chave errada.
- Medido aqui com temperatura 0: até 23 pools de um agente ao mesmo tempo, num agente com ~60K pools. O texto desses pedidos muda em relação ao correto.
- O dano medido na recuperação é nulo: 10/10 com e sem o defeito, com o mesmo número de códigos inventados.
- O conteúdo de outro agente não entra na atenção.
- No contexto do rascunho o defeito só custa aceitação. Na rodada 2 a aceitação foi de 0,833 sem correção para 0,827 com ela, o que é ruído.
- Conclusão: a saída da produção com vários agentes pode sair diferente da correta, em tokens, mas nesta medição não errou o que foi perguntado. Não medi tarefas longas de raciocínio.

## Parte 2: mudança D, tabelas de pools nas placas (`LLAMA_KPOOL_DEVTAB=1`, desligada por padrão)

- Patch de `impl2_change_d_devtab.patch` reaplicado sobre a correção. O único conflito, no cabeçalho, foi resolvido mantendo os dois blocos.
- O diagnóstico deixa de ler `pool_slots` quando a lista vem da placa.
- A asserção `sl >= 0` que derrubou a rodada 2 era o próprio defeito. Com a contagem, um pool vivo nunca perde nem troca de slot, e a tabela persistente fica válida.
- Commit ba7ade9fe, binário `bin_wip_t51_ur`.
- 4 agentes `--ids2`, diagnóstico ligado nas duas corridas (`full_i3dt_n4` contra `full_i3fix_n4`):
  - 497,5 -> 591,9 tok/s (+19 %), passo 14,95 -> 12,59 ms.
  - GPU0 80 % / 182 W -> 92 % / 206 W, GPU1 83 % / 167 W -> 93 % / 186 W.
  - Pico de VRAM 15532 -> 15556 MiB.
  - 8/8 md5 idênticos e nenhum slot ruim.
  - Prefill agregado da rodada 1: 6776 -> 6785 tok/s.
- 977K com a chave ligada: prefill 9062,4, geração 262,2 tok/s, md5 cc7e71c4.
  - 50-300K: 98 % / 349 W, 100 % / 330 W. 300-700K: 98 % / 351 W, 100 % / 337 W. 700-977K: 97 % / 315 W, 98 % / 298 W.
  - Pico de VRAM 15544 MiB.
- state_func (DEVTAB 1 contra 0): 14 respostas idênticas.
- Ficou: ganho claro acima de 2 % e saída idêntica.

## Corridas de GPU

- 1b: 1 (t49 com diagnóstico, 4 agentes).
- 1d: 3 (4 agentes com t50, 977K, state_func com 2 servidores).
- 1e: 3 (QA v1 no t50, QA v2 no t50, QA v2 no t49).
- Parte 2: 3 (4 agentes, 977K, state_func).
- Total: 10.

## Estado final (00:20)

- Binários:
  - `$MODELS_DIR/qwen4/bin_wip_t49_ur`: diagnóstico, sem correção.
  - `$MODELS_DIR/qwen4/bin_wip_t50_ur`: diagnóstico e correção.
  - `$MODELS_DIR/qwen4/bin_wip_t51_ur`: diagnóstico, correção e mudança D, o final.
  - As variantes sem `_ur` estão ao lado.
- Fork `$MODELS_DIR/qwen4/llama-p2p`:
  - HEAD ba7ade9fe, sobre 24a970a77 (correção), 76b4a1be7 (diagnóstico) e 74ff7addc.
  - Árvore limpa, nada enviado.
  - `build/` compilado da árvore de HEAD: `libllama.so`, `libggml-cuda.so`, `libggml-cpu.so`, `llama-server` e `libllama-server-impl.so` iguais aos de `bin_wip_t51` (`cmp`).
- Nenhum `llama-server` rodando. nvidia-smi: GPU0 1 MiB, 0 %, 59 W. GPU1 1 MiB, 0 %, 55 W.
- Nenhuma linha "NVRM: Xid" desde 23:40, swap 0, `pin_server.sh` (PID 8376) intacto.
- Produção, `bin_q4_t18`, `$LLAMA_UPSTREAM_DIR` e a porta 8080 não tocados.
- Anomalias: nenhuma queda, travamento ou falta de memória.
- Mudanças fora do fork:
  - `opt/multislot/ms_full_run.sh` ganhou `CLIENT=`. Cópia anterior em `results/multislot/ms_full_run.sh.orig3`.
  - `opt/multislot/ms_qa.py` é novo.
- Dados em `results/multislot/`:
  - Corridas `full_i3diag_n4`, `full_i3fix_n4`, `full_i3qafix_n4`, `full_i3qa2fix_n4`, `full_i3qa2unf_n4` e `full_i3dt_n4`.
  - Script `impl3_q977.sh` e saídas `impl3_*.out`.
  - Linhas `_i3_fix` e `_i3_devtab` em `results/pp977.txt`, state_func em `results/state_func.txt` (23:59 e 00:17).
