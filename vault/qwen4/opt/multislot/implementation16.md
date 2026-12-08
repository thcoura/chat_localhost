# Implementação 16: por que o caminho do vocabulário inteiro dava outro texto com 4 slots

## Veredito

Nenhum dos dois caminhos é defeituoso. Os dois entregam a cada slot a mesma linha de logits, bit a bit, e escolhem o mesmo token. A diferença de texto medida em implementation.md (mudança 2) vem da composição dos lotes, que depende de qual pedido a fila do servidor pega primeiro, e não do amostrador. Nas corridas antigas as duas corridas da base começaram pelo slot 0 sozinho e as três corridas com candidatos (opção, sem orçamento, diagnóstico t46) começaram com os quatro prompts juntos. Com chegada e histórico iguais, base e opção dão saída idêntica no HEAD (m85).

Consequência para `LLAMA_RBUDGET_CANDIDATES=1`: a razão para mantê-lo desligado (saída diferente com 4 slots) não se sustenta. Nada a corrigir no código. Promoção continua com o usuário.

## Evidência

### 1. Mesma chegada, mesmo histórico: base e opção idênticas bit a bit (HEAD 0c5f04fad, configuração m85)

Build de diagnóstico `bin_wip_t87_ur` (HEAD + `diag.patch`, impressões atrás de `LLAMA_DIAG16=1`). Em cada amostragem de linha do alvo ela registra o caminho (F = vocabulário inteiro, C = candidatos), um hash dos 20 primeiros candidatos (ids e bits dos logits), o token escolhido e, no caminho F, se o top-20 da linha inteira é igual ao top-20 dos candidatos da mesma linha. Registra também a composição de cada lote do servidor (slot, posição, token), cada ubatch (contexto, tamanho, lane), o rascunho MTP (token, p, corte por p_min), a aceitação e as trocas de linha de saída. 4 pedidos de chat, temperatura 0, semente 42, `reasoning_budget_tokens` 2000 (não se esgota), 300 tokens, slots 0 a 3, chegada na ordem 0,1,2,3 com 20 ms entre eles.

| cenário | servidores | linhas amostradas por corrida | composição dos lotes | hash dos candidatos e token por slot | md5 dos 4 textos |
|---|---|---|---|---|---|
| prompts curtos (~100 tokens) | s1 base, s2 opção | 1200 | 175 lotes iguais | iguais nas 1200 | iguais (3ee517bd, a90a6b98, 8cd72641, 9cc76599) |
| curtos + ~700 tokens (lote de prefill partido em 2048) | s3 base, s2 opção | 2400 | 345 lotes iguais | iguais nas 2400 | iguais (7dfecd4b, bb116faa, 98cec7e3, 6b9bb499) |
| lotes mistos: slot 0 curto gera enquanto 1 a 3 (~850 tokens) fazem prefill | s4 base, s5 opção | 1200 | 177 lotes iguais | iguais nas 1200 | iguais (66212373, c098ecc7, 444cf8d4, c55ecc32) |

- No caminho F, o top-20 da linha inteira foi igual ao top-20 dos candidatos em 7200 de 7200 linhas (s1, s3, s4, s6) (valores e ordem, inclusive lidos na ordem do caminho de produção: linha inteira primeiro).
- Rascunho e aceitação iguais nos dois caminhos (650 a 1291 eventos por corrida, sequências idênticas).
- Nenhuma troca de linha de saída (`output_swaps`) nesses lotes. Logits preguiçosos em uso (lazy=1 em quase todos os lotes de geração).

### 2. Mesmo caminho (base), outra ordem de chegada: texto diferente desde o primeiro token

s6, base, mesmo teste de lotes mistos de s4, chegada 3,2,1,0. O primeiro lote passa a ser `s3:P13@0` no lugar de `s0:P13@0`. Já na primeira linha amostrada de cada slot os logits diferem (slot 0, linha 1: token 760 com logit 0x41abe523 em s4 e 0x41aa3b69 em s6, terceiro candidato 1421 contra 9764). Os 4 textos mudam (9c29f9b8, a235f23b, c7cba5b3, a963f3ac). Um segundo grupo no mesmo servidor, na ordem 0,1,2,3, também difere de s4 (6deab279, ...): o histórico do servidor muda a saída, como já registrado em implementation.md.

### 3. As corridas antigas (t45, implementation.md) tinham chegadas diferentes, separadas exatamente pelos dois textos

Do `launch_slot_` dos logs `results/multislot/server_c2_*.log`, grupo N=4 (o slot 0 é o que guardava o pedido N=1 anterior e é lançado em 0,03 ms, os outros levam ~45 ms entre `select` e o lançamento):

| corrida | caminho | ordem e instante dos lançamentos | texto N=4 |
|---|---|---|---|
| c2_base | vocabulário inteiro | 0 (t), 2 (+92 ms), 3 (+137), 1 (+182) | 72d7a9f9, b8fe7ae5, dac76a02, 36088e35 |
| c2_base_r2 | vocabulário inteiro | 0 (t), 1 (+90), 3 (+136), 2 (+182) | iguais à c2_base |
| c2_cand | candidatos | 3 (t), 1 e 0 (+46), 2 (+91) | fcc93a15, 49d606b8, e6993b0c, 69685258 |
| c2_check (t46, 4x mais lento) | candidatos | 3 e 0 (t), 2 (+45), 1 (+92) | iguais à c2_cand |
| c2_nobud | sem orçamento | 2 e 0 (t), 3 (+46), 1 (+93) | iguais à c2_cand |

- Nas duas corridas da base o pedido do slot 0 foi o primeiro da fila, foi lançado na hora e o prefill dele começou sozinho, com os outros três entrando nas voltas seguintes. Nas três outras o primeiro pedido levou ~45 ms para ser lançado, os demais chegaram nesse intervalo e os quatro prompts entraram juntos no primeiro lote.
- Isso explica cada fato medido: um pedido sozinho não muda, os textos de 4 slots se repetem dentro de cada classe mesmo com outra ordem dos demais, o diagnóstico 4 vezes mais lento cai na classe da opção (a lentidão é na amostragem, depois do primeiro lote), e as divergências aparecem cedo (caractere 9 a 229).
- A ordem de chegada é uma corrida entre as threads HTTP do `ms_bench.py` (barreira). Que as duas corridas da base tenham caído na mesma classe é coincidência ou viés do cliente: nenhum código lido liga o caminho de amostragem à ordem em que as tarefas entram na fila, e o servidor está ocioso na chegada do grupo nos dois casos.
- Passo 6 do fullctx.md (977K): uma corrida de cada caminho, com chegada por corrida entre threads (o próprio relatório diz que a ordem de lançamento não era fixável). Não serve como evidência de diferença entre caminhos.

### 4. Ideias da lista, conferidas

- Rascunho MTP ou ramo por `backend_sampling`: com orçamento os dois caminhos desligam `backend_sampling` (`common_sampler_init`), então o servidor e o MTP seguem o mesmo ramo. O amostrador do rascunho é próprio (top-k 10) e não depende de `cand_need`. Medido: rascunhos e aceitações idênticos.
- Ordem de consumo de números aleatórios: temperatura 0 usa o amostrador guloso e a verificação por igualdade (`use_spec_rejection` exige temp > 0). Não há sorteio.
- Logits preguiçosos por linha: a busca acontece antes de `output_reorder`, e as linhas lidas foram iguais aos candidatos em 7200 de 7200.
- Empates no top-k: nenhum caso de top-20 diferente. O diagnóstico antigo (t46) também contou 0 empates.

## Correção

Nenhuma no código. O que precisa mudar é o método de A/B com vários slots: fixar a chegada (o pedido seguinte só depois de o anterior aparecer como lançado no log, ou um intervalo maior que uma volta de prefill) e comparar servidores novos com o mesmo histórico. Sem isso, dois caminhos corretos aparecem como textos diferentes.

## Servidores iniciados (6, todos na 8081, todos parados com SIGINT, sem erro no log, sem Xid desde 14:15)

| # | binário e ambiente | finalidade | resultado |
|---|---|---|---|
| s1 | t87_ur, base, `LLAMA_DIAG16=1` | prompts curtos, caminho F | 1200 linhas, F igual a C em todas |
| s2 | t87_ur, `LLAMA_RBUDGET_CANDIDATES=1`, diag | prompts curtos e ~700 tokens, caminho C | idêntico a s1 e s3 |
| s3 | t87_ur, base, diag | curtos + ~700 tokens com o mesmo histórico de s2 | idêntico a s2 |
| s4 | t87_ur, base, diag | lotes mistos (geração + prefill) | referência |
| s5 | t87_ur, opção, diag | lotes mistos | idêntico a s4 |
| s6 | t87_ur, base, diag | lotes mistos com chegada invertida | texto e logits diferentes de s4 desde a primeira linha |

Uso e potência por GPU nas janelas de geração (amostras de 0,5 s com uso acima de 5 %, corridas de 3 a 5 s): s3 43 % 93 W / 49 % 86 W, s4 46 % 90 W / 42 % 86 W, s5 60 % 98 W / 55 % 94 W, s6 51 % 135 W / 54 % 126 W. Teste funcional de contexto curto, não é medida de desempenho.

## Arquivos

Em `$MODELS_DIR/qwen4/results/multislot/impl16/`: `diag.patch` (o diagnóstico, revertido no fork), `serve_d16.sh` (cópia de `serve_qwen4_multi.sh` que aceita `BIN=`), `d16_req.py` e `d16_req_long.py` (pedidos, prompts próprios e trechos de `docs/build.md` do fork), `d16_cmp.py` (compara dois logs D16), logs `s1_default.log`, `s2_option.log`, `s3_default.log`, `s4_default.log`, `s5_option.log`, `s6_default_order.log`, respostas `s*_*.json`, uso das GPUs `s*_gpu*.csv`, `build_t87.nohup`.

## Estado final

- Fork `$MODELS_DIR/qwen4/llama-p2p`: HEAD 0c5f04fad, `git status --short` vazio, nada commitado. A pasta `build/` ficou compilada com o diagnóstico: o próximo build recompila os 4 arquivos.
- Binário de diagnóstico `bin_wip_t87_ur` (e `bin_wip_t87`): não usar fora deste diagnóstico.
- Nenhum `llama-server` rodando. GPUs com 1 MiB cada, 0 %. Produção e porta 8080 não tocadas.
