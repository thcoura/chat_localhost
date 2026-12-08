# Implementação, rodada 4 (etapa B): prefill de um agente com outros gerando (2026-12-08 00:20 a 01:30)

Veredito: progresso sim, parcial. Cenário F1.4, base -> novo: agente gerando durante o prefill de outro 5,8 -> 16,8 tok/s com teto k=1 (8,9 com k=3), prefill do 4º agente 6022 -> 4524 tok/s com k=1 (6980 com k=3), GPU0 / GPU1 na janela do prefill 88 % 266 W / 74 % 245 W -> 74 % 218 W / 93 % 201 W com k=1 (87 % 298 W / 97 % 278 W com k=3). Nenhum valor atende (a) e (b) juntos.

Base de todas as medidas: `bin_wip_t51_ur`, `serve_qwen4_tensor.sh` (PORT=8081 UB=512 LANES=4), `LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1`, temperatura 0. Binário final `bin_wip_t60_ur`, fork em 47932e8db.

## Passo 1: cenário F1.4 e base (1 corrida)

- Script novo `opt/multislot/ms_arrive.py`, roda pelo `ms_full_run.sh` com `CLIENT=`. Reusa pedidos, fluxo, amostragem de GPU e arquivos ao vivo do `ms_full.py`.
- Fases: aquece os slots 0, 1 e 2 um depois do outro (os três primeiros quartos de `ctx1m/context.txt` + Q2, `cache_prompt`). Depois os três pedem 5000 tokens como ids, com 0,02 s entre eles. Quando o slot 0 entregou 600 trechos, o slot 3 manda o último quarto + Q1 como ids (227517 tokens), 200 tokens de resposta.
- Métricas: tok/s de cada agente gerando antes (4 s), durante (chegada até o primeiro token do 4º) e depois (5 s), maior pausa entre tokens durante o prefill, prefill do 4º (servidor e relógio), TTFT, uso e watts por GPU na janela, pico de VRAM.
- Chegada determinística: o md5 do 4º agente repetiu em todas as corridas com a mesma configuração (4e8a00d9 na base, 71126540 nas 4 corridas com k=3, 2a89d663 nas 3 com k=1). Os md5 de quem gera mudam quando o 4º entra uma iteração antes ou depois (id de tarefa 729 contra 730 no log), classe i.

| corrida (binário) | prefill do 4º | TTFT do 4º | gerando durante, por agente | maior pausa | GPU0 / GPU1 na janela | pico de VRAM |
|---|---|---|---|---|---|---|
| base (t51) | 6022 tok/s | 37,8 s | 5,6 / 5,8 / 6,1 | 0,406 s | 88 % 266 W / 74 % 245 W | 15548 MiB |
| passo 2, k=3 (t52) | 6591 | 34,6 s | 8,0 / 8,8 / 8,5 | 0,320 s | 79 % 281 W / 95 % 263 W | 15546 MiB |
| passo 2 + LLAMA_MIXED_ASYNC, k=3 (t54) | 6980 | 32,7 s | 8,2 / 9,4 / 9,0 | 0,376 s | 87 % 298 W / 97 % 278 W | 15548 MiB |
| passo 3, k=1 (t54) | 4524 | 50,3 s | 15,6 / 17,8 / 17,0 | 0,218 s | 74 % 218 W / 93 % 201 W | 15554 MiB |

Antes da chegada os três geram a 150-167 tok/s cada em todas as corridas (GPU ~95 %, ~195 / ~178 W).

## Passo 2: perdas fixas do lote misto

Decisão pelo código: C1 (lane 0 alternando dois grafos), C2 (busca bloqueante dos logits) e C3 (PROMPT_TAIL desligado por qualquer slot gerando) são caminhos fixos do código, então fiz as três correções sem corrida de contador antes. Uma corrida de contador depois (UBT) para conferir o efeito.

### Mudança A, commit 4cb2dbb6c (três chaves, padrão desligado)

- `LLAMA_LANE_MIXED=1`, `src/llama-context.cpp`, `llama_context::decode`: se o primeiro ubatch é pequeno e tem saída, os ubatches de prompt giram pelas lanes 1..n-1 (lane 0 pulada) e os logits preguiçosos da lane 0 só são buscados quando um ubatch vai rodar na lane 0.
- `LLAMA_MTP_PROMPT_TAIL_SEQ=1`, `common/speculative.cpp` (`process` do MTP), cabeçalho novo `common/speculative-tail.h`, servidor em `decode()`: o pulo do PROMPT_TAIL é decidido por sequência. Todas longe do fim: o lote é pulado como antes.
- `LLAMA_SERVER_GEN_PROMPT_UB=k`, `tools/server/server-context.cpp`, `pre_decode`: com slot gerando, no máximo `k*n_ubatch + c` tokens de prompt por iteração (c = tokens de prompt que dividem o primeiro ubatch com os gerados). Com 4 lanes e LANE_MIXED, k=3 dá um ubatch de 512 por lane de prompt e tira o resto de 504.
- Medido (k=3): prefill do 4º 6022 -> 6591 tok/s (+9,4 %), gerando 5,8 -> 8,4 tok/s de média, pausa 0,406 -> 0,320 s.
- Contador (UBT, mesma configuração, velocidade igual: 6590): os ubatches de prompt caem nas lanes 1, 2 e 3, nenhum ubatch de 64 do MTP no lote misto (C3 resolvido), lane 0 sem troca de grafo (C1 resolvido). Sobra: as três lanes de prompt remontam o grafo juntas a cada 8 ubatches de prompt (degrau geométrico do número de grupos), ~10-15 ms de montagem + ~16 ms a mais de lançamento por lane, e 140-180 ms do host esperando entre iterações.

### Mudança B, commit 117799cf4 (`LLAMA_MIXED_ASYNC=1`, padrão desligado)

- `src/llama-context.{h,cpp}`, cabeçalho novo `src/llama-lane-mixed.h` (`llama_set_out_lane0`), servidor em `decode()`.
- Num lote misto com todas as saídas no ubatch pequeno da lane 0: o evento das linhas h_nextn é gravado logo depois desse ubatch, e `llama_synchronize` e os leitores de saída (logits, tokens amostrados, candidatos) esperam só a lane 0 (`synchronize_outputs`). O `synchronize()` interno continua esperando tudo.
- O servidor só libera isso quando nenhum leitor precisa das linhas do prompt: todo slot com prompt no lote está longe do fim e o MTP o pula (TAIL_SEQ).
- Também `LLAMA_ITER_TRACE=1` (diagnóstico): tempo do host por fase do laço do servidor nas iterações mistas.
- Medido (k=3): prefill do 4º 6591 -> 6980 tok/s (+5,9 %), gerando 8,4 -> 8,9 tok/s, GPU 79 % 281 W / 95 % 263 W -> 87 % 298 W / 97 % 278 W, md5 do 4º igual.
- A primeira versão (t53) não mudou nada (6594 tok/s, md5 iguais): os leitores de candidatos do amostrador sincronizavam tudo. Corrigido antes do commit.

### Descartado no passo 2

- Guarda de escrita das linhas h_nextn só na lane 0 (`ggml_backend_meta_event_wait_own`, t55): k=1 4524 -> 4522 tok/s, md5 idênticos. Sem efeito, removido.
- Anel de 128 vagas no all-reduce (`GGML_CUDA_AR_POOL=128`, t57): falta de memória CUDA no primeiro prompt (`cuMemCreate`, GPU0, `ggml-cuda.cu:750`), o servidor abortou sozinho, nenhum Xid. Pela regra parei essa linha e reverti.

Causa do que sobra, medida (`LLAMA_ITER_TRACE`, k=1, t56): por iteração mista 111-119 ms de relógio, dos quais 108-114 ms dentro do `llama_process`, rascunho 1,7-2,2 ms, MTP 0,5 ms, sincronização 0 ms. UBT: 83-95 ms entre um ubatch de prompt e o seguinte. O grafo de geração entra atrás do ubatch de prompt nas placas, e cada redução pequena dele faz o host esperar a redução de duas chamadas atrás (`ggml_cuda_ar_acquire_slot`, `cudaEventSynchronize`). O host fica preso até o prompt terminar e só então lança o próximo: prompt e geração andam em série.

## Passo 3: teto de prompt por iteração (1 corrida)

- Conta com os números do passo 2: iteração com k=3 = 1538 / 6980 = 220 ms, 1,96 tokens por iteração por agente. Com o prompt a 9100 tok/s sobram ~51 ms fixos.
- Referência externa de 25 tok/s (MLPerf interativo, 40 ms por token) pede iteração de até 78 ms. Previsto k=1: ~107 ms, ~18 tok/s, ~4800 tok/s. k=2: ~164 ms, ~12 tok/s (dentro da faixa 6-15 que o objetivo (a) proíbe), por isso não rodei.
- Medido k=1: gerando 15,6 / 17,8 / 17,0 tok/s (média 16,8), maior pausa 0,218 s, prefill do 4º 4524 tok/s, TTFT 50,3 s, GPU 74 % 218 W / 93 % 201 W.
- Troca com os dois pontos medidos: k=3 dá 6980 tok/s de prefill (77 % do solo) e 8,9 tok/s a quem gera. k=1 dá 16,8 tok/s a quem gera (acima de 15, abaixo de 25) e 4524 tok/s (50 % do solo). Sem tirar a espera do host do passo 2, nenhum k chega aos 25 tok/s nem aos ~9100.

## Passo 4: ordem entre prompts pendentes (1 corrida)

- Commit 47932e8db, `LLAMA_SERVER_PROMPT_ORDER=1`, padrão desligado, `server-context.cpp` (`prompt_order`, `prompt_order_update`).
- Regra: o slot no meio do prompt fica com o lote até terminar. Os que esperam seguem com menos tokens primeiro (estimativa pelo prefixo em cache, exata quando em curso). Quem foi preterido em 8 turnos passa à frente (envelhecimento, Piggidragon PR 25). Prompt que cabe num lote (turno de agente com cache) passa à frente do slot em curso.
- Medido, ms_full N=4 `--ids2` com todas as chaves novas ligadas (k=1), contra a base guardada:
  - Ordem 0, 3, 2, 1 (menos tokens primeiro) em vez de 0, 1, 2, 3.
  - TTFT 26,5 / 67,7 / 113,8 / 161,0 s, base 26,5 / 67,9 / 107,2 / 144,0 s.
  - Prefill agregado 6785 -> 6071 tok/s. A queda vem do teto k=1: os agentes que já terminaram o prompt geram a 15,4-18,3 tok/s durante os outros prefills (base 6,1-15,3).
  - GPU no prefill 78 % 242 W / 92 % 229 W. Rodada 2 com os 4 quentes 591,9 -> 592,8 tok/s, pico de VRAM 15556 MiB.
- A regra do prompt curto entrou depois desta corrida e não age nela (todos os prompts têm mais de 200K). O ganho principal da chave (não interromper um prefill, turno curto primeiro) não aparece neste cenário, é inferência.

## Passo 5: validação do binário final `bin_wip_t60_ur` (4 corridas)

- ms_full N=4 `--ids2` com as chaves novas desligadas (mesmo ambiente do `full_i3dt_n4`): os 8 md5 idênticos à base guardada (d885f7f1, fb480d8e, 3bcdfe47, 45a50448, 97302e02, acb7900a, 8685b00d, f1cdbf2d). Prefill agregado 6785 tok/s (igual). Geração com os 4 quentes 591,8 tok/s contra 591,9 guardado (-0,02 %, dentro do ruído de ~2 % entre bases). Passo 12,60 ms, GPU 91 % 205 W / 92 % 186 W, pico 15556 MiB.
- 977K, um pedido, chaves ligadas: prefill 9043,8 tok/s, geração 262,9 tok/s, md5 cc7e71c4. GPU 98 % 348 W / 100 % 328 W (50-300K), 98 % 350 W / 100 % 335 W (300-700K), 97 % 315 W / 98 % 299 W (700-977K). Pico 15544 MiB.
- state_func (conjunto ligado contra desligado, `opt/multislot/state_func_set.sh`): 12 de 14 respostas idênticas. Restauração da RAM, do disco e pares concorrentes iguais. Diferem só as duas do "fresh pair", dois prompts novos ao mesmo tempo: com o teto o prompt do slot 2 entra em pedaços de 514 enquanto o slot 1 gera, outra composição de lote, classe i.
- QA com 4 agentes (`ms_qa.py`), chaves ligadas: 10/10 agulhas, 16 códigos que não são agulhas (base 14). Rodada 1 repetiu a corrida do passo 4 (6069 contra 6071 tok/s, mesmos TTFT).

## Padrões recomendados para servidor com vários agentes

- Ligar `LLAMA_LANE_MIXED=1`, `LLAMA_MTP_PROMPT_TAIL_SEQ=1` e `LLAMA_MIXED_ASYNC=1`. Juntas deram +15,9 % no prefill de quem chega e +53 % para quem gera (k=3). Custo medido: nenhum no pedido único (977K igual), nem na geração com todos quentes. Custo pelo desenho: com lote misto o prompt usa 3 das 4 lanes.
- `LLAMA_SERVER_GEN_PROMPT_UB=1`, se a prioridade é quem gera: única opção medida que tira os agentes da faixa de 6-15 tok/s (16,8). Custo: prefill de quem chega 6980 -> 4524 tok/s (-35 % contra k=3), prefill agregado da rodada 1 -10,5 % contra a base, último TTFT 144 -> 161 s. Se a prioridade é o prefill, usar 3. Com LANE_MIXED nunca deixar em 0: o resto de 504 tokens cai numa lane que já tem um ubatch de 512 (inferência pelo código: dois grafos remontados por lote).
- `LLAMA_SERVER_PROMPT_ORDER=1`: menos tokens primeiro e sem interromper prefill em curso. Custo medido: o maior prompt espera mais (161 contra 144 s). Benefício para turnos curtos não medido.
- A escolha do k é do usuário (plano, O3). Minha recomendação é k=1, porque o objetivo (a) é o único dos dois que algum valor atende.

## O que ainda limita, em ordem

1. Espera do host nas reduções pequenas do grafo de geração quando ele entra atrás de um ubatch de prompt: 108-114 ms de 111-119 ms por iteração dentro do `llama_process` com k=1 (ITER_TRACE), prompt e geração em série. Caminhos possíveis (inferência): anel mais fundo com vagas pequenas só para as reduções pequenas (128 vagas de 1 MB não couberam), ou o caminho assíncrono start/finish para o grafo de geração no lote misto.
2. Remontagem dos grafos de prompt nas três lanes ao mesmo tempo a cada 8 ubatches de prompt (UBT): ~10-15 ms de montagem + ~16 ms de lançamento por lane no caminho crítico do lote misto. No prefill sozinho o host corre à frente e esconde isso.
3. Lane 0 reservada para a geração: prompt em 3 lanes no lote misto. De 3 para 4 lanes o ganho medido antes foi ~3 % a 300K.
4. Geração com os 4 quentes: 592 tok/s, passo 12,6-13,0 ms, GPU 91-95 % e 186-208 W. O limite segue sendo trabalho de GPU por passo (etapas anteriores).

## Corridas de GPU

- Passo 1: 1 (base).
- Passo 2: 7. Mudança A, contador UBT, ASYNC sem efeito (t53), ASYNC (t54), guarda de escrita descartada (t55), contador ITER_TRACE (t56), anel de 128 que faltou memória ao carregar (t57).
- Passo 3: 1 (k=1).
- Passo 4: 1 (ms_full com tudo ligado).
- Passo 5: 4 (ms_full desligado, 977K, state_func com 2 servidores, QA).
- Total: 14.

## Estado final (01:30)

- Binários:
  - `$MODELS_DIR/qwen4/bin_wip_t60_ur`: o final, igual ao HEAD.
  - t52 (passo 2), t53 (ASYNC sem efeito), t54 (ASYNC), t55 (guarda descartada), t56 (ITER_TRACE + guarda), t57 (anel de 128, não usar), t58 (corrida do passo 4), t59 (ordem antes do commit). Todos em `$MODELS_DIR/qwen4/bin_wip_tNN{,_ur}`.
- Fork `$MODELS_DIR/qwen4/llama-p2p`: HEAD 47932e8db, sobre 117799cf4 e 4cb2dbb6c. Árvore limpa, nada enviado. `build/` igual a `bin_wip_t60` (`cmp` de libllama, libggml-cuda, libggml-base, libggml-cpu, llama-server, libllama-server-impl, libllama-common).
- Nenhum `llama-server` rodando. nvidia-smi: GPU0 1 MiB, 0 %, 62 W. GPU1 1 MiB, 0 %, 56 W.
- Nenhuma linha "NVRM: Xid" desde 00:20. Swap 0. `pin_server.sh` (PID 8376) intacto. Produção, `bin_q4_t18`, `$LLAMA_UPSTREAM_DIR` e a porta 8080 não tocados.
- Anomalias: a falta de memória CUDA da corrida com `GGML_CUDA_AR_POOL=128` (t57), causada pela minha configuração. Linha parada e revertida. Nenhum outro erro, queda ou travamento.
- Arquivos novos fora do fork: `opt/multislot/ms_arrive.py`, `opt/multislot/state_func_set.sh`, este arquivo.
- Dados em `results/multislot/`: `full_arr{base,fix,fixubt,async,async2,cap1,cap1b,trace1,cap1c}_n4.*`, `full_i4{on,off,qaon}_n4.*`, `arrfixubt_ubt.txt`, `impl4_q977.out`, `impl4_state.out`, `impl4_tmp/` (versões dos arquivos usadas para separar os commits). Linha `_i3_i4on` em `results/pp977.txt`, state_func de 01:24 em `results/state_func.txt`.
