# Implementação, rodada 11: tirar do caminho crítico o trabalho do host por slot entre dois passos (2026-12-08 05:40 a 05:50)

Veredito: nenhuma mudança, nenhuma corrida de GPU. 4 agentes quentes em contexto cheio seguem na base guardada `full_i10_n4` (`bin_wip_t71_ur`): 589,2 tok/s, passo 12,66 ms, GPU0 84 % 202 W, GPU1 90 % 185 W, pico 15556 MiB. O trabalho de texto por slot (to_piece, process_token, envio) já roda com a GPU ocupada pelo catch-up do MTP. O teto do que ele ainda tira do caminho crítico é 0,08 ms por passo (0,6 %), abaixo dos ~2 % de ruído. O grosso da pausa é a preparação de host dos próprios decodes (alvo e rascunho), que depende do token sorteado na CPU.

## Onde cai a pausa no passo (rastreio guardado, só leitura)

Fonte: `results/multislot/full_nsys_t68g_G.sqlite`, GPU0, 161 passos, médias (medianas). Scripts em `results/multislot/impl11/` (`phases.py`, `pd.py`, `ab4.py`, `zoom.py`). Âncora de cada passo: a cópia D2H de 131072 B no fim do decode do rascunho. Os números estão sob o rastreio, que infla o passo em ~0,50 ms (13,08 contra 12,58 ms).

Ordem real de um passo com `LLAMA_MTP_EARLY=1`: alvo (8 tokens) -> catch-up do MTP (enfileirado logo atrás do alvo) -> rascunho do MTP (4 tokens) -> alvo seguinte.

| trecho com a GPU parada | por passo | o que o host faz | arquivo:linha |
|---|---|---|---|
| A0: fim do alvo até o início do catch-up | 82 (60) us | conclui o lançamento do catch-up (32 cudaEventSynchronize, 6 cudaGraphLaunch) | `server-context.cpp:5057-5059`, `common/speculative.cpp:2210-2494` |
| catch-up na GPU | ~310 us | `llama_synchronize` e `post_decode` dos 4 slots rodam aqui, sobrepostos (o post_decode começa 115 us, mediana, antes do fim do catch-up) | `server-context.cpp:5063`, `5192-5458` |
| A: fim do catch-up até o início do rascunho | 353 (285) us | cauda do post_decode, volta do laço e pre_decode: 183 (117) us. Preparação do decode do rascunho até o 1º lançamento de grafo: 162 (165) us. Lançamento: 8 us | `server-context.cpp:4106-4112`, `speculative.cpp:2496-2567` |
| rascunho na GPU | 551 (547) us | host espera num cudaStreamSynchronize de ~425 us | `speculative.cpp:2585` |
| B: fim do rascunho até o início do alvo | 664 (572) us | amostragem do rascunho dos 4 slots e o resto do pre_decode até o decode do alvo: 179 (119) us, sendo 49 us de cudaStreamSynchronize e 131 us de CPU. Preparação do decode do alvo até o 1º lançamento: 479 (446) us. Lançamento: 6 us | `speculative.cpp:2578-2616`, `server-context.cpp:4116-4173`, `4973-5055`, `src/llama-context.cpp:2521-2823` |
| soma | 1099 us | | |

A soma bate com as pausas acima de 200 us medidas antes (1,06 ms). Tirando a inflação do rastreio fica ~0,6 ms por passo, o que o open_items chamou de 0,68 ms de host sem chamada CUDA.

Composição da preparação do alvo (479 us sob o rastreio): CPU sem chamada 305 us, cudaMemcpyAsync 88 us, cudaStreamSynchronize 77 us, cudaStreamWaitEvent 9 us. Num passo típico: 32 esperas de evento das lanes (11 us), CPU 128 us (batch, `init_batch`, reuso de grafo), `devtab_sync` com 12 cópias H2D síncronas de 4 e 16 B e uma sincronização por cópia (97 us, `src/llama-memory-hybrid-idx.cpp:700-701`, chamado de `set_input_kpool` em `:1650`), CPU 60 us, demais entradas do grafo 136 us. Das entradas, só os ids dos tokens dependem do rascunho (`src/llama-graph.cpp:182`).

## O que daria para mover e quanto vale

- Trabalho de texto do post_decode (to_piece `server-context.cpp:5435`, process_token `:5445`, envio): já sobreposto ao catch-up. Na parte que passa do fim do catch-up (fim do catch-up até o início do decode do rascunho, 100 us de média e 90 de mediana), há 80 (71) us de CPU sem chamada e 20 (15) us de sincronizações da amostragem. Os 80 us incluem também a CPU do amostrador, a volta do laço da fila e o pre_decode. Teto do ganho da proposta "C1 estrutural": 0,08 ms em 12,66 ms = 0,6 %. Pela regra do orçamento (sem ganho acima de ~2 % não se gasta corrida), não implementado.
- Amostragem e aceitação (alvo e rascunho): ficam antes do lançamento seguinte por definição.
- Trabalho O(n_slots) do servidor entre o rascunho e o alvo (`seq_rm` do MTP em `:4130`, `handle_last_sampled_token` em `:4169`): precisa dos tokens do rascunho, exceto o `seq_rm`, que é indexado e custa poucos us.
- Preparação do decode do alvo (479 us) e do rascunho (162 us): só os ids dos tokens dependem da amostragem. Movê-las para a espera do host durante o rascunho (~425 us) e durante o catch-up exige dividir `llama_context::decode` (`src/llama-context.cpp:2521-3280`) em preparar e lançar: batch com ids provisórios, `init_batch`, reserva de saída, transação do amostrador (`:2700`), espera do evento de h_nextn (`:2741-2744`), busca preguiçosa dos logits (`:2639`, `:2820`), lanes, e depois só a cópia dos ids e o lançamento. É mudança estrutural da libllama, não do servidor, e cada um desses pontos tem ordem com o MTP que hoje é garantida pela sequência das chamadas. Não feito: fora do escopo do pedido e sem como provar a identidade com uma corrida.
- Referência externa para a ideia: o overlap scheduler do TensorRT-LLM (que cita o do SGLang) lança o passo n+1 na GPU antes do trabalho de CPU do passo n (https://nvidia.github.io/TensorRT-LLM/1.2.0/torch/features/overlap_scheduler.html). Lá o token sorteado fica na GPU. Aqui o amostrador roda na CPU (`-sm tensor`, candidatos top-64 por placa), então o token passa pelo host e só a parte da preparação que não usa o id pode ser adiantada. Estimativa (inferência sobre os números sob rastreio, descontada a inflação das chamadas CUDA): 0,3 a 0,45 ms por passo, ~2,5 a 3,5 %. Ideia sem medida: decisão do usuário antes de gastar GPU.

## Evidência de md5

Nenhum binário novo, nenhuma corrida: os 8 md5 da base (d885f7f1, fb480d8e, 3bcdfe47, 45a50448, 97302e02, acb7900a, 8685b00d, f1cdbf2d) seguem válidos para `bin_wip_t71_ur`.

## Validação

Nada mantido, nada a validar (977K, state_func_set, mtp_room_test e ms_qa não rodados).

## Corridas de GPU

0. Nenhuma compilação.

## Estado final

- Binário a usar: `$MODELS_DIR/qwen4/bin_wip_t71_ur` (sem mudança).
- Fork `$MODELS_DIR/qwen4/llama-p2p`: HEAD 478d44122, árvore limpa, `build/` intocado desde a recompilação do HEAD na rodada 10 (05:34).
- Nenhum `llama-server` rodando, nenhum servidor iniciado nesta rodada (sem log de servidor novo). nvidia-smi às 05:47: GPU0 1 MiB, 0 %, 55,0 W. GPU1 1 MiB, 0 %, 52,0 W.
- Nenhuma linha "NVRM: Xid" desde 05:40. `pin_server.sh` intacto. Produção, candidata, `bin_q4_*`, `$LLAMA_UPSTREAM_DIR`, portas 8080/8082 e `live_slot0..3.txt` não tocados.
- Arquivos novos: este arquivo e os scripts de análise em `results/multislot/impl11/`.

## Pausa que sobra na geração com 4 agentes quentes

Sob o rastreio, 1,10 ms por passo com a GPU0 parada. Sem o rastreio, ~0,6 ms em 12,58-12,66 ms (~5 %, inferência pela inflação de 0,50 ms). Por trecho: catch-up esperando o lançamento 0,08 ms, decode do rascunho esperando o host 0,35 ms, decode do alvo esperando o host 0,66 ms (números sob rastreio). Móvel sem tocar na libllama: até 0,08 ms (0,6 %, o texto e o envio que ainda passam do fim do catch-up). Móvel só com a divisão de `llama_context::decode` em preparar e lançar: a preparação do alvo e a do rascunho, estimadas em 0,3 a 0,45 ms (2,5 a 3,5 %, inferência). Não móvel: a amostragem do rascunho e do alvo (~0,05 ms de sincronização mais ~0,1 ms de CPU por fronteira) e o lançamento dos grafos.
