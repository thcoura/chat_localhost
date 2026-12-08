# Vários agentes com o contexto cheio (2026-12-07, 21:45-22:45)

**Veredito: 4 agentes com ~977K tokens somados dão prefill agregado de 6721-6741 tok/s (um agente: 9112) e geração agregada de 395-405 tok/s com a base, 448-452 tok/s com LLAMA_MTP_MERGE_MAX_SEQS=1. As GPUs têm trabalho a dar nas duas fases. No prefill só o primeiro agente roda com as placas cheias (95-97 % / 326-333 W e 98-99 % / 310-315 W), os outros três rodam a 67-85 % / 258-265 W na GPU0 e 83-93 % / 241-248 W na GPU1. Na geração com os 4 agentes a base fica em 67-73 % / 176-179 W e 67-75 % / 159-164 W, a candidata em 73-79 % / 188-190 W e 83-84 % / 172-173 W, longe dos 400 W.**

Binário `bin_wip_t45_ur` em todas as corridas, `serve_qwen4_tensor.sh` com PORT=8081 UB=512 LANES=4 CTX=1048576, `/completion`, temperatura 0 (passo 6 no chat). Base = as duas opções novas desligadas. Candidata = `LLAMA_MTP_MERGE_MAX_SEQS=1`. Em todas as corridas: nenhuma linha "NVRM: Xid" no log do kernel, nenhuma queda, nenhum travamento, swap 0, cada servidor parado com SIGINT em menos de 10 s.

## Passo 1: vazamento entre conversas (contexto curto)

Servidor novo por variante. B1 e B2: 3600 tokens cada, enviados como lista de ids (mesmo comprimento garantido, conferido com `/tokenize`), duas fatias distantes de `ctx1m/context.txt` (30 de 3600 posições com o mesmo id), `ignore_eos`, slot 1. P0: 1722 tokens de `prompt_20k.txt`, slot 0, 64 tokens, `n_probs` 20, temperatura 0. Sequencial: B gera 128 tokens e termina, depois P0. Concorrente: B com 1500 tokens, P0 sai quando B entregou o 64º token, B estava no token 143 quando P0 terminou (B gerou durante todo o P0).

| comparação | texto e ids | 64 x 20 logprobs | primeira divergência | KLD truncada média / máx | máx abs dif logprob (top-20 / escolhido) |
|---|---|---|---|---|---|
| sequencial B1 contra B2 | idênticos | idênticos bit a bit | nenhuma | 0 / 0 | 0 / 0 |
| concorrente B1 contra B2 | idênticos | idênticos bit a bit | nenhuma | 0 / 0 | 0 / 0 |
| concorrente B1 contra B1 repetido | idênticos | idênticos bit a bit | nenhuma | 0 / 0 | 0 / 0 |
| referência de geometria: P0 sozinho contra sequencial | diferem | diferem desde o token 0 | token 9, margem 0,086 nat | 0,018 / 0,054 | 1,229 / 0,294 |
| sequencial contra concorrente | diferem | diferem desde o token 0 | token 2, margem 0,540 nat | 0,026 / 0,035 | 0,689 / 0,344 |

O que prova: nesta configuração o conteúdo de outra conversa não chega ao P0, nem com a outra conversa terminada (células residuais) nem gerando ao mesmo tempo (P0 com ubatches mistos com os tokens de decodificação de B). Trocar o texto de B por outro com o mesmo número de tokens deixa P0 idêntico bit a bit nos dois casos. O que muda P0 é a presença e o momento da outra conversa (geometria do cache e composição dos ubatches): P0 sozinho, P0 depois de B e P0 junto com B dão três textos diferentes, com diferenças de até 0,34 nat no logprob do token escolhido e KLD truncada de 0,018 a 0,026 nas posições antes da divergência. O piso de ruído do fork em `RESULTADOS_QWEN4.md` é KLD de vocabulário inteiro de 0,011 a 0,012 (tensor contra layer, layer com -ub 128), outra métrica e outro texto, então a comparação é só de ordem de grandeza.

O que não prova: contexto cheio (só 3600 + 1722 tokens, abaixo do indexer dividido e de n_pool grande), prompts de dois slots no mesmo ubatch (aqui o prompt de P0 se misturou só com decodificação de B), temperatura acima de 0, o caminho de amostragem da produção (com `n_probs` e com `ignore_eos` o amostrador usa o vocabulário inteiro), o chat. Um P0 e um par de textos B.

## Passo 2: validação dos scripts e o que mudou

Duas corridas pequenas (N=4, --total 40000) e uma de chat. Suposições conferidas em respostas reais:
- `timings` vem no último trecho do fluxo, nos dois endpoints. Com MTP sai um trecho por token (64 trechos para 64 tokens, 600 para 600).
- `id_slot` é respeitado com `cache_prompt` falso (log: "selected slot by id").
- A rodada 2 com `cache_prompt` reaproveita o cache: `prompt_n` 535 por slot, `cache_n` = prompt - 535 (ponto de restauração ~512 tokens antes do fim). Não reprocessa o prompt inteiro.
- Caracteres por token: 3,04 a 3,61 conforme a fatia. Com o arquivo inteiro dividido em N fatias o total fica em 977327-977392 tokens para N = 1, 2, 4.
- Agendamento dos prefills concorrentes: um slot depois do outro, não intercalado. O servidor enche o lote de 2048 tokens percorrendo os slots em ordem (`tools/server/server-context.cpp:4465`, `while (... && batch.size() < n_batch)`), então o primeiro slot com prompt pendente leva o lote inteiro, e os tokens de decodificação dos slots que já geram entram em cada lote. Confirmado nos logs (tabela do passo 3).

Defeitos achados e corrigidos (originais em `results/multislot/ms_full*.orig`):
- `ms_full_run.sh` recusava todo benchmark: o filtro de erros da partida casava com duas linhas benignas do fork ("common_fit_params: failed to fit ... abort" e "backend offload failed for seq_id=N"). Agora ignora as duas.
- `ms_full_run.sh` não passava `BIN`, e o script de serviço usa `bin_wip_t43_ur` por padrão. Agora passa `bin_wip_t45_ur` (um `BIN=` no ENV prevalece).
- `ms_full.py`: a janela "todos gerando" da rodada 1 não existe no contexto cheio, porque o prefill é sequencial e os primeiros terminam 600 tokens antes do último começar (a janela caía no modo "full" e misturava prefill). A medida de geração com os N agentes no contexto cheio passa a ser a rodada 2, com `--npredict2` (padrão 1500) e Q2 pedindo resposta longa (nenhum pedido parou antes de 1500 no `/completion`).
- `ms_full.py`: `--stagger1/--stagger2 S` (pedido k sai k*S s depois da liberação). Com a corrida livre o primeiro slot lançado mudou entre execuções (slot 3 na base, slot 0 na candidata) e isso mudou os 4 textos da rodada 1. Com `--stagger1 2` a ordem fica fixa. A rodada 2 continua com a ordem livre (ver passo 4).
- `ms_full.py`: pico de RSS do servidor, `--chat-budget N` (`/v1/chat/completions` em fluxo com `reasoning_budget_tokens`, conteúdo de raciocínio e resposta no arquivo ao vivo).
- `live_slot0.txt` a `live_slot3.txt` continuaram recebendo cabeçalho, texto e rodapé em todas as corridas, sem truncar. `README_full.md` atualizado.

## Passo 3: base no contexto cheio

Rodada 1 = prefill frio (`cache_prompt` falso, 600 tokens gerados). Rodada 2 = mesmos slots quentes, 535 tokens reprocessados por slot, 1500 gerados por slot, os N gerando juntos no contexto cheio. Passo = predicted_ms / draft_n. Uso e watts = média das leituras de 1 Hz na janela.

| | N=1 | N=2 | N=4 (ordem livre) | N=4 (ordem fixa) |
|---|---|---|---|---|
| prompt total | 977327 | 977348 | 977392 | 977392 |
| prefill agregado | 9112 tok/s | 7565 tok/s | 6741 tok/s | 6721 tok/s |
| TTFT por agente | 107,3 s | 55,3 / 129,2 s | 26,9 / 68,5 / 108,1 / 145,0 s | 26,5 / 68,2 / 107,9 / 145,4 s |
| prefill do 1º agente (sozinho) | 9135 tok/s, 96 % / 339 W, 99 % / 327 W | 9212 tok/s, 97 % / 341 W, 99 % / 322 W | 9197 tok/s, 97 % / 333 W, 98 % / 315 W | 9020 tok/s, 96 % / 328 W, 99 % / 310 W |
| prefill dos outros (com os anteriores gerando) | | 6258 tok/s, 79 % / 273 W, 85 % / 252 W | 6276, 5939, ~6100 tok/s, 74-79 % / 258-265 W, 84-88 % / 241-246 W | 6265, 5910, 5842 tok/s, 67-85 % / 261-263 W, 83-92 % / 241-246 W |
| geração dos agentes durante o prefill dos outros | | 8,0 tok/s | 6,1 / 7,7 / 15,2 tok/s | 6,0 / 7,6 / 14,7 tok/s |
| geração agregada, rodada 2 | 229,2 tok/s | 248,5 tok/s | 395,3 tok/s | 404,5 tok/s |
| por agente, rodada 2 | 231,5 | 127,6 / 123,1 | 96,8 / 101,7 / 99,4 / 95,0 | 101,7 / 97,1 / 103,1 / 96,4 |
| passo | 7,71 ms | 14,94 ms | 18,36 ms | 17,88 ms |
| aceitação do rascunho | 0,783 | 0,871 | 0,802 | 0,779 |
| GPU0 / GPU1 na geração | 88 % / 184 W, 88 % / 162 W | 74 % / 185 W, 79 % / 169 W | 67 % / 176 W, 67 % / 159 W | 73 % / 179 W, 75 % / 164 W |
| TTFT rodada 2 | 0,60 s | 0,81 / 0,95 s | 1,05-1,26 s | 1,05-1,54 s |
| pico de VRAM por GPU | 15518 MiB | 15526 MiB | 15530 MiB | 15534 MiB |
| pico de RSS do servidor | 13,53 GiB | 13,90 GiB | 14,38 GiB | 14,41 GiB |

- N=1 do `ms_full` confere com o pp977 de referência: 9135 tok/s pelo servidor (9112 agregado) contra 9102,5. Não repeti o pp977.
- N=4 coube e rodou sem erro. O pico de VRAM sobe 12-16 MiB de N=1 para N=4.
- O agendamento é sequencial: cada agente espera os anteriores terminarem o prompt. No N=4 com a ordem livre o slot 3 chegou primeiro, processou 2048 tokens sozinho em 0,73 s e depois esperou até +107,8 s.
- Enquanto um agente faz prefill, os que já terminaram o prompt recebem um passo por lote de 2048 tokens: 6 a 15 tok/s cada. O prefill desse agente cai de ~9200 para ~5900-6300 tok/s (-33 %).
- A geração no contexto cheio escala pouco: N=2 dá 1,08 vez N=1 (curto: 1,60), N=4 dá 1,72-1,76 vez (curto: 2,3-2,4). O passo com 2 agentes quase dobra (7,71 -> 14,94 ms).

## Passo 4: candidata (LLAMA_MTP_MERGE_MAX_SEQS=1)

| | base | candidata |
|---|---|---|
| N=4, ordem livre: prefill / geração / passo | 6741 / 395,3 tok/s / 18,36 ms | 6731 / 447,6 tok/s / 16,09 ms |
| N=4, ordem livre: GPU0 / GPU1 na geração | 67 % / 176 W, 67 % / 159 W | 73 % / 188 W, 82 % / 172 W |
| N=4, ordem fixa: prefill / geração / passo | 6721 / 404,5 tok/s / 17,88 ms | 6738 / 452,4 tok/s / 16,04 ms |
| N=4, ordem fixa: GPU0 / GPU1 na geração | 73 % / 179 W, 75 % / 164 W | 79 % / 190 W, 84 % / 173 W |
| N=4, ordem fixa: aceitação | 0,779 | 0,795 |
| N=4 pico de VRAM | 15530 / 15534 MiB | 15534 / 15534 MiB |
| N=2: prefill / geração / passo | 7565 / 248,5 tok/s / 14,94 ms | 7633 / 270,0 tok/s / 13,81 ms |
| N=2: GPU0 / GPU1 na geração | 74 % / 185 W, 79 % / 169 W | 81 % / 197 W, 87 % / 179 W |

- Geração N=4: +13,2 % e +11,8 % (passo -2,27 e -1,84 ms) em dois pares de corridas. As duas bases (395,3 e 404,5) ficam abaixo das duas candidatas (447,6 e 452,4): a diferença é 5 vezes a variação entre as bases. N=2: +8,7 % (passo -1,13 ms), um par só. No contexto curto o ganho era +3,8 %.
- Prefill: sem mudança (6721-6741 contra 6731-6738, 7565 contra 7633).
- md5 com o mesmo histórico (ordem fixa na rodada 1): N=4 rodada 1, 3 de 4 idênticos, o prompt 2 difere no caractere 1419 (a candidata repetiu o mesmo texto, 3bcdfe47, nas duas corridas, com ordens de chegada diferentes). N=2 rodada 1: 2 de 2 idênticos.
- md5 da rodada 2: N=4 não comparável, a ordem de lançamento saiu diferente (base: slot 3 primeiro e slot 2 0,27 s depois, candidata: slot 0 primeiro). N=2 com a mesma ordem: 1 de 2 idêntico, o prompt 0 difere no caractere 359.
- Conclusão sobre a saída: no contexto cheio a candidata muda o texto em parte dos pedidos, ao contrário do contexto curto (9 de 9 idênticos). Pelo passo 1 e pela leitura de `cross_slot.md` isso é classe i (muda quando o catch-up do MTP é decodificado, e com isso a linha do ubatch e a composição dos lotes), inferência sem prova de logprob neste caso.

## Passo 5: onde vai o tempo com 4 agentes no contexto cheio

Corridas de contador e de nsys (números de velocidade inválidos): `full_nsys.sh` sob `nsys launch`, rastreio por grafo, janelas de 2 s: P1 = prefill do slot 0 sozinho, P2 = prefill do slot 2 com os slots 0 e 1 gerando, G = rodada 2 com os 4 gerando. Contadores na mesma corrida: `LLAMA_KPOOL_TIMING=1`, `LLAMA_HOST_TIME=1`, `GGML_CUDA_GRAPH_STATS=1`. Mais duas corridas com rastreio por nó só na janela G (0,6 s), N=4 e N=1, para a parte de cada kernel.

### Prefill

| janela (GPU0 / GPU1) | ocupada | parada em lacunas 200-1000 us | parada em lacunas > 1 ms | lanes com trabalho ao mesmo tempo (0 / 1 / 2 / 3 / 4) |
|---|---|---|---|---|
| P1, um agente sozinho | 95,3 / 95,7 % | 3,6 / 2,6 % | 0,1 / 0,6 % | 5 / 25 / 41 / 23 / 6 % |
| P2, um agente com outros gerando | 62,9 / 61,9 % | 20,4 / 20,7 % | 14,5 / 15,2 % | 41 / 40 / 14 / 4 / 1 % |

- Um agente sozinho enche as placas como o pedido único do pp977: 95-99 %, 310-341 W, lanes sobrepostas.
- Com outros agentes gerando, cada lote de 2048 tokens leva os tokens de decodificação deles. `split_equal` (`src/llama-batch.cpp:724`, chamado em `llama-memory-hybrid-idx.cpp:209`) faz um ubatch misto pequeno com uma fatia igual de cada sequência e depois os ubatches do prompt. As lanes deixam de sobrepor (41 % do tempo nenhuma lane com trabalho) e aparecem 979 lacunas de 0,72 ms em média em 2 s. Dentro delas: 711 `cudaGraphInstantiate` e 711 `cudaGraphExecDestroy` em 2 s (recaptura de grafo a cada mudança de forma), `cudaStreamSynchronize`, e 529 ms de CPU do host fora de chamadas CUDA. `set_input_kpool` sobe de 41 us por chamada (P1) para 230-316 us (P2): as células do prompt ficam intercaladas com as dos agentes que geram, e o caminho afim dos pools (`kpool_affine_base`, `llama-memory-hybrid-idx.cpp:858-877`, exige um só `n_seqs_unq`, sem lacunas nem pools não contíguos) deixa de valer.
- Resultado medido sem nsys: o prefill do 2º ao 4º agente cai para 5842-6290 tok/s e as placas para 258-265 W e 241-256 W.

### Geração

| | N=1 cheio | N=4 curto (measurements.md) | N=4 cheio |
|---|---|---|---|
| passo real (sem nsys) | 7,71 ms | 11,65 ms | 17,88-18,36 ms |
| GPU0 ocupada, rastreio por grafo | | 71,6 % | 60,3 % |
| parada em lacunas > 200 us | | 22,1 % (3,1 por passo, 0,96 ms cada) | 36,0 % (3,2 por passo, 2,16 ms cada) |
| `set_input_kpool` por chamada | 26-45 us (pool_cells vazio, caminho afim) | 8-10 us | 542-620 us (n_pool 245760) |
| chamadas de `set_input_kpool` por passo | | | 2,4 |
| tempo de kernels da GPU0 por passo (rastreio por nó) | 8,44 ms | 10,97 ms | 12,97 ms |
| indexer por passo (GPU0) | 0,30 ms (`lightning_indexer_kernel_key`, 28 us cada) | 0,09 ms | 1,89 ms (`lightning_indexer_kernel_tile`, 178 us cada) |
| top-k do indexer (`top_k_sample_*`) por passo | 0,51 ms | | 0,51 ms |

- Com 4 agentes no contexto cheio as placas ficam paradas mais de 1/3 do tempo. As lacunas são as mesmas ~3 por passo do contexto curto, mas cada uma dura 2,16 ms em vez de 0,96 ms. Nelas, das 741 ms de parada em 2 s, só 251 ms são chamadas CUDA (184 ms de `cudaStreamSynchronize`, 27 ms de `cudaMemcpyAsync`, 11 ms de `cudaGraphInstantiate`), o resto é CPU do host.
- O que cresce no host com o contexto: `set_input_kpool` monta no host a lista de células dos pools de todas as sequências do ubatch (245760 entradas, mais a tabela de membros de 4 x n_pool quando os pools não são contíguos) a cada grafo. Com N=1 o caminho afim dispensa a lista (26-45 us). Com N=4 custa ~600 us por chamada, ~1,4 ms por passo. `LLAMA_HOST_TIME` em 500 ubatches de decodificação da rodada 2: montagem das entradas 932 us por ubatch, 55 % dos ubatches com o grafo remontado (275 de 500), montagem média 538 us.
- O que cresce na GPU: o indexer pontua cada token contra os pools de todas as sequências do ubatch e só depois aplica a máscara por sequência (`cross_slot.md` 1a). Com 4 agentes são 8 tokens contra 245760 pools, 4 vezes o trabalho de N=1 (2 tokens contra os mesmos 245760 pools), e o kernel passa de `key` para `tile`: 0,30 -> 1,89 ms por passo. O resto dos kernels cresce como no contexto curto (MoE, Q8_0 densas, all-reduce).
- A candidata tira ~2 ms do passo (passo 4), coerente com os grafos do MTP remontados a cada passo com merge e mais de uma sequência (measurements.md seção 4).

### O que mudar, em ordem

1. **Lista de pools sem remontagem no host a cada passo com várias sequências** (geração e prefill misto). Guardar `pool_cells` e a tabela de membros entre passos e só acrescentar os pools novos (no máximo um por sequência a cada 4 tokens), com cópia incremental para as placas, ou estender o caminho afim para uma base por sequência. Medida que apoia: 542-620 us por chamada, 2,4 por passo (~1,4 ms de ~18 ms), 26-45 us com o caminho afim em N=1. Ganho estimado 7-8 % na geração com 4 agentes (inferência). Risco a temperatura 0: nenhum se as listas forem as mesmas (mesma conta), conferir md5.
2. **LLAMA_MTP_MERGE_MAX_SEQS=1 por padrão quando houver vários agentes.** Medido: geração +11,8 a +13,2 % com 4 agentes, +8,7 % com 2, prefill igual, N=1 igual no contexto curto (implementation.md). Risco a temperatura 0: muda o texto de parte dos pedidos no contexto cheio (1 de 4 e 1 de 2 com o mesmo histórico), classe i pela leitura, a QA de 977K já passou com a opção (cc7e71c4).
3. **Indexer pontuando só os pools da sequência de cada token** (uma faixa por sequência em vez de n_tokens x n_pool de todas e máscara depois). Medida: indexer 1,89 ms por passo com 4 agentes contra 0,30 ms com 1 agente e o mesmo número de pools. Ganho estimado até ~1,5 ms por passo em cada placa (inferência). Risco a temperatura 0: se o produto de cada par token-pool for calculado na mesma ordem, os escores e a escolha não mudam, mas trocar o kernel `tile` pode mudar a soma: md5 e QA 977K.
4. **Prefill sem decodificação misturada.** Lotes só de prompt (as lanes sobrepõem, sem ubatch misto nem recaptura de grafo) alternados com passos de decodificação dos agentes que já geram, com uma razão ajustável. Medida: prefill a 9020-9212 tok/s sozinho contra 5842-6290 com outros gerando (-33 %), P2 com 711 instanciações de grafo e 35 % de parada em 2 s, e os agentes que geram a 6-15 tok/s nesse período. Ganho estimado: prefill de volta perto de 9000 tok/s e geração dos outros controlada pela razão (inferência). Risco a temperatura 0: muda a composição dos lotes, classe i, md5 muda, qualidade igual.
5. **Alocação de células em blocos por sequência no cache unificado** (cada agente com células contíguas), para os pools continuarem afins e contíguos com vários agentes. Atacaria a causa de 1 e parte de 4. Mudança maior em `find_slot`. Risco: geometria do cache, classe i, md5 e QA 977K.
6. Configuração sem código: `-b` maior que 2048 reduziria o número de lotes mistos no prefill, ao custo de menos passos para quem gera. Não medido.

## Passo 6: geração com orçamento de raciocínio no contexto cheio

`/v1/chat/completions` em fluxo, `reasoning_budget_tokens` 28672 (não se esgota), N=4, ordem fixa na rodada 1, as duas corridas sem `LLAMA_MTP_MERGE_MAX_SEQS` (base pura contra só `LLAMA_RBUDGET_CANDIDATES=1`). O log da base mostra "backend sampling is not compatible with reasoning budget" em cada pedido.

| | base | LLAMA_RBUDGET_CANDIDATES=1 |
|---|---|---|
| prefill agregado / TTFT do 4º agente | 6695 tok/s / 146,0 s | 6680 tok/s / 146,3 s |
| rodada 2: passo | 20,86 ms | 17,74 ms |
| rodada 2: geração agregada (textos diferentes) | 336,0 tok/s | 395,1 tok/s |
| rodada 2: aceitação | 0,794 | 0,791 |
| rodada 2: GPU0 / GPU1 | 62 % / 164 W, 69 % / 149 W | 72 % / 182 W, 77 % / 165 W |
| pico de VRAM / RSS | 15540 MiB / 14,69 GiB | 15542 MiB / 14,71 GiB |

- Passo -3,12 ms (-15 %), uma corrida de cada. Com a opção o passo do chat com orçamento (17,74 ms) fica no nível do `/completion` sem orçamento da base (17,88-18,36 ms). No contexto curto a mesma opção dava 13,56 -> 11,10 ms.
- Os 8 textos diferem entre as duas corridas (rodada 1 do caractere 81 ao 624, rodada 2 do 9 ao 435), como no contexto curto com 4 slots (implementation.md: com a opção o pedido sai igual ao mesmo pedido sem orçamento, o caminho antigo com 4 slots é que diverge). Na rodada 1 os pedidos param sozinhos em 195 a 599 tokens, então só a rodada 2 (1433 a 1488 tokens, parada por comprimento) serve para o passo.

## O que não deu para medir

- md5 da rodada 2 com 4 agentes entre base e candidata: a ordem de lançamento é corrida entre as threads HTTP (inferência: a tokenização de 815K caracteres leva ~0,7 s, o intervalo entre o primeiro lançamento e os outros), e o servidor não oferece como fixar a composição dos lotes. Só a rodada 1 tem histórico garantido igual.
- Divisão do tempo de host entre `set_input_kpool`, montagem de grafo e amostragem por passo sem nsys: os contadores rodaram junto com o nsys, e com eles o prefill ficou 30 % mais lento.
- Contagem exata de passos dentro das janelas de rastreio por nó: estimada pelo número de chamadas de `topk_moe_cuda` (42,2 por passo no contexto curto). Os valores por passo do rastreio por nó têm margem de ~10 %.
- `-b` maior e qualquer mudança de código: fora do escopo.

## Arquivos

Scripts: `$MODELS_DIR/qwen4/opt/multislot/ms_full.py`, `ms_full_run.sh`, `ms_full_watch.sh` (sem mudança), `README_full.md`, este `fullctx.md`. Originais: `$MODELS_DIR/qwen4/results/multislot/ms_full.py.orig`, `ms_full_run.sh.orig`, `ms_full_watch.sh.orig`.

Em `$MODELS_DIR/qwen4/results/multislot/`:
- passo 1: `leak_test.py`, `leak_run.sh`, `leak_cmp.py`, `leak_{seq_b1,seq_b2,conc_b1,conc_b2,conc_b1r,alone}.json`, `leak_server_*.log`, `leak_run_{1,2,3}.out`
- validação: `full_v1_n4.*`, `full_v2_n4.*`, `full_cv1_n4.*`, `full_server_{v1,v2,cv1}_n4.log`
- passo 3: `full_base_n{1,2,4}.*`, `full_base4s_n4.*`, `full_server_base*_n*.log`
- passo 4: `full_cand_n4.*`, `full_cand4s_n4.*`, `full_cand2s_n2.*`, `full_server_cand*_n*.log`
- passo 5: `full_nsys.sh`, `full_nsys_g4*` (P1, P2, G: `.nsys-rep`, `.sqlite`, `.txt`), `full_nsys_k4*`, `full_nsys_k1*`, `full_nsys_server_{g4,k4,k1}.log`, `nsys_gaps.py`
- passo 6: `full_budb_n4.*`, `full_budc_n4.*`, `full_server_bud{b,c}_n4.log`
- análise: `full_sched.py` (agenda por tarefa a partir do log), `full_phases.py` (uso e watts por fase do prefill), `full_md5.py`
- cada corrida do `ms_full`: `.jsonl`, `.gpu.csv` (1 Hz por GPU), `.run.log`, `.out`, `.watch`, `.done`
- ao vivo: `live_slot0.txt` a `live_slot3.txt`

## Estado final (22:36)

- Nenhum `llama-server`, nenhum nsys, nenhum script meu rodando (todos os vigias saíram com "RUN DONE: OK"). Cada servidor parou com SIGINT em 1 s depois do fim do cliente.
- nvidia-smi: GPU0 1 MiB, 0 %, 61 W. GPU1 1 MiB, 0 %, 55 W.
- Nenhuma linha "NVRM: Xid" no `journalctl -k` desde 21:45. Swap 0. RAM disponível 78 GiB.
- `pin_server.sh` (PID 8376) intacto. Fork, script de produção e `bin_q4_t18` não tocados. Porta 8080 não usada.
- Anomalias: nenhuma queda nem travamento. Os contadores da corrida `full_nsys_g4` deixaram o prefill 30 % mais lento (6390 tok/s aos 145K contra ~9200), por isso nenhum número de velocidade sai dela. A janela G das corridas de rastreio por nó foi gravada durante a rodada 2 (kernels de geração presentes), mas a leitura de uso impressa depois da janela já pegou as placas paradas.
- Sobram em `results/multislot/.nsys_tmp/` os temporários do nsys (não apagados).
