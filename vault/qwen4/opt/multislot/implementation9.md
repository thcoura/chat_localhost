# Implementação, rodada 9 (F5.1 e F4): sincronizações ociosas e quantização q8_1 das Q8_0 de poucas colunas (2026-12-08 03:35 a 03:56)

Veredito: progresso não. 4 agentes quentes em contexto cheio (~977K), geração 592,2 tok/s na base. Item A 596,7 tok/s (+0,8 %), item B 592,9 tok/s (+0,1 %), os dois abaixo dos ~2 % de ruído entre bases e revertidos. Na geração: base GPU0 91 % 206 W, GPU1 91 % 187 W. Item A GPU0 93 % 206 W, GPU1 93 % 188 W. Item B GPU0 93 % 207 W, GPU1 90 % 188 W. Pico de VRAM 15556 MiB por placa nas três. Os 8 md5 das duas corridas são iguais aos da base.

Base guardada (não repetida): `full_i7off_n4`, `bin_wip_t68_ur`, ambiente `LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1 LLAMA_KPOOL_SLOT_DIAG=1`, `FULL_ARGS="--round2 --save-text --progress --stagger1 2 --stagger2 0.02 --ids2"`. As duas corridas usaram o mesmo ambiente e os mesmos argumentos, mais a chave do item. md5 da base: d885f7f1, fb480d8e, 3bcdfe47, 45a50448, 97302e02, acb7900a, 8685b00d, f1cdbf2d.

| | base t68 (guardada) | item A (t70) | item B (t70) |
|---|---|---|---|
| geração, 4 quentes (rodada 2) | 592,2 tok/s | 596,7 tok/s | 592,9 tok/s |
| passo | 12,58 ms | 12,50 ms | 12,57 ms |
| aceitação do rascunho | 0,827 | 0,827 | 0,827 |
| GPU0 / GPU1 na geração | 91 % 206 W / 91 % 187 W | 93 % 206 W / 93 % 188 W | 93 % 207 W / 90 % 188 W |
| prefill rodada 1 | 6790 tok/s | 6790 tok/s | 6789 tok/s |
| geração rodada 1, durante os prefills | 19,9 tok/s | 19,9 tok/s | 19,9 tok/s |
| CPU da thread principal na geração | 99,8 % | 99,7 % | 99,8 % |
| pico de VRAM | 15556 MiB | 15556 MiB | 15556 MiB |
| 8 md5 | base | iguais | iguais |

## Item A: sincronizações sem nada pendente (F5.1)

- Desenho: em vez de um sinalizador por caminho dentro do `llama_context`, uma época global em `ggml/src/ggml-backend.cpp`. Toda função pública que pode pôr trabalho numa fila incrementa a época na entrada e na saída: get/set/cópia assíncronos (1D e 2D), `graph_compute_async`, `graph_plan_compute`, gravação e espera de evento, `graph_optimize`, `ggml_backend_sched_graph_compute_async`, `sched_alloc_graph`, `sched_reserve`, `dev_init`, e por segurança também as operações bloqueantes de buffer (get/set/memset/clear/cópia, versões `_n` e `_2d`). `ggml_backend_synchronize` de um backend que não é meta guarda a época lida antes da última sincronização real e retorna na hora se a época não mudou desde então. Dentro de qualquer escopo de envio (por exemplo o all-reduce da meta, que põe trabalho nas filas sem chamada pública) a sincronização é sempre real. Assim todo caminho citado no pedido fica coberto por construção: decode do alvo e do MTP, lanes, busca preguiçosa dos logits, tabelas de pools, cópias de h_nextn, salvamento e restauração de estado, porque nenhum deles enfileira fora de uma chamada pública do ggml-backend. Conferido no código: `src/`, `common/` e `tools/server` não chamam o runtime CUDA direto, o backend CUDA não tem threads próprias nem callbacks de host ativos, e as funções da meta chamadas pelo llama (`set_seq_mask`, `set_lane_rows`, `set_view_slot`, `tensor_shard`, `share_lanes`) só mudam estado do host ou usam a API pública.
- Chave: `GGML_BACKEND_SYNC_SKIP_IDLE=1`, padrão desligado. Patch em `results/multislot/impl9_itemA_sync_skip_idle.patch`.
- Efeito medido: 19526 sincronizações reais e 523466 puladas no servidor inteiro (96 %), mesmos 8 md5. Geração 592,2 -> 596,7 tok/s, passo 12,58 -> 12,50 ms. Cada `cudaStreamSynchronize` ocioso custa aqui ~0,15 us (0,08 ms por ~500 por passo, inferência pelas contagens de `measurements.md` seção 5). A estimativa de 0,2 a 1,5 ms de `findings_host.md` C1a não se confirmou.
- Decisão: sem ganho acima de ~2 %, revertido, não commitado.

## Item B: q8_1 das Q8_0 de poucas colunas (`quantize_mmq_few_q8_1`)

- O few-row não pode consumir o q8_1 do produtor sem mudar valores. O produtor (`unary_q8_store`, `k_mul_q8`, rms_norm e hc_pre, todos "as in quantize_q8_1") faz `d = amax/127`, `q = roundf(v/d)` e guarda `d` em half (`block_q8_1.ds`). O `quantize_mmq_few_store` faz `d_inv = 127/amax`, `q = roundf(v*d_inv)` e guarda `d = 1/d_inv` em float (layout D4 para Q8_0). São arredondamentos diferentes dos inteiros nos empates e escalas com precisão diferente: os produtos mudariam. Não feito.
- O produtor emitir o layout do few-row com a mesma aritmética é possível em princípio, mas exige mudar cinco kernels produtores (norm, unary, mul, scale_silu, hc_pre) e o pedido q8 em `fusion.cu`, que hoje aceita qualquer MUL_MAT de até 8 colunas e grava block_q8_1 também quando o consumidor é o few-row (escrita perdida). Não feito nesta rodada.
- Feito no lugar, idêntico por construção: produtos da mesma avaliação de grafo que leem o mesmo src1 calculado, com a mesma forma e os mesmos passos, reaproveitam a quantização few-row do primeiro (mesmo kernel, mesmos dados, mesmos valores). Usa o cache q8 por avaliação que o `GGML_CUDA_Q8_DEDUP` já mantém, com chave deslocada por layout. Desligado com `GGML_CUDA_GRAPH_OPT=1` (filas concorrentes). Chave `GGML_CUDA_MMQ_FEW_DEDUP=1` (2 imprime acertos), padrão desligado. Patch em `results/multislot/impl9_itemB_mmq_few_dedup.patch`.
- Efeito medido: 27401 acertos em 100000 produtos com chave (27 % das quantizações few-row evitadas), mesmos 8 md5. Geração 592,2 -> 592,9 tok/s, passo 12,58 -> 12,57 ms. Leitura: o kernel de quantização (~1,7 us, lançado com PDL) quase não está no caminho crítico. O ganho máximo do produtor emitir o layout fica então bem abaixo dos 0,54 ms por passo medidos no perfil de contexto curto (inferência pelo resultado desta corrida).
- Decisão: sem ganho, revertido, não commitado.

## Validação

Nada mantido, então nada a validar (977K, state_func e ms_qa não rodados).

## Corridas de GPU

2 corridas de decisão (2 servidores): `full_i9a_n4` e `full_i9b_n4`. Compilações: t70 (os dois itens, chaves desligadas por padrão) e a recompilação de `build/` a partir do HEAD.

## Estado final

- Fork `$MODELS_DIR/qwen4/llama-p2p`: HEAD f3517086a, árvore limpa, nada commitado nem enviado.
- `build/` recompilado do HEAD: `libggml-cuda`, `libggml-cpu` e `libllama` iguais por cmp a `bin_wip_t68`. `libggml-base` difere em 29 bytes (hash de commit embutido e build-id, como na rodada 8).
- Binários novos: `$MODELS_DIR/qwen4/bin_wip_t70{,_ur}` (contêm as duas chaves, código não commitado, não usar).
- Nenhum `llama-server` rodando. nvidia-smi às 03:55: GPU0 1 MiB, 0 %, 59,7 W. GPU1 1 MiB, 0 %, 54,6 W.
- Nenhuma linha "NVRM: Xid" desde 03:40. Swap 0. `pin_server.sh` (PID 8376) intacto. Produção, `serve_qwen4_exp.sh`, `serve_qwen4_multi.sh`, `bin_q4_*`, `$LLAMA_UPSTREAM_DIR` e as portas 8080/8082 não tocados.
- Anomalias: nenhuma queda, travamento ou falta de memória.
- Arquivos novos em `results/multislot/`: `full_i9a_n4.*`, `full_i9b_n4.*`, `full_server_i9{a,b}_n4.log`, `impl9_build_t70.out`, `impl9_rebuild_head.out`, `impl9_t70.patch`, `impl9_itemA_sync_skip_idle.patch`, `impl9_itemB_mmq_few_dedup.patch`. Log de build `results/build_t70.log`. `live_slot0..3.txt` receberam os textos (acrescentados).

## O que ainda pode subir o tok/s com vários agentes em mais de ~2 % sem mudar a saída

Geração com todos os agentes quentes: medido 592-597 tok/s, passo 12,5 ms, GPUs 91-93 % a ~206 / ~188 W, thread principal a ~99,8 %. Três cortes de custo por passo, todos medidos, ficaram dentro do ruído ou pioraram: 96 % das sincronizações removidas (+0,8 %), 27 % das quantizações few-row removidas (+0,1 %), Q8_0 de 5 a 8 colunas no mmvq (-4,9 %, rodada 8). O host não é o limite (a thread principal gasta ~74 % em espera ativa do evento do all-reduce, perfil da seção 5 de `measurements.md`). O passo é o caminho crítico da GPU: ~84 all-reduces por passo e os experts do MoE, que crescem com o número de experts distintos por lote e são próprios do modelo. Não vejo item idêntico na saída com evidência de mais de 2 % neste regime. O único candidato sem medida é a forma variável do grafo do MTP com merge (C4 de `findings_host.md`, remontagem estimada em ~0,8 ms em ~48 % dos passos com 4 agentes, até ~3 %), inferência a confirmar com `GGML_META_DEBUG_REBUILD=1` antes de qualquer código. Juntar all-reduces não tem fonte.

Geração durante o prefill de outro agente: medido na rodada 7, 26,7 tok/s por agente com GPU0 95-96 % e GPU1 99 %. A soma do trabalho já ocupa ~93 % do que as placas fazem (conta da rodada 7, inferência). Subir a geração aqui é trocar velocidade de prompt por velocidade de geração (teto k ou limite de fila), não ganho de vazão.

Prefill com vários agentes: medido na rodada 7, 4 chegando juntos 8436 tok/s a 96 % 328 W / 98 % 310 W, contra 9081 tok/s com 1 agente a 99 % ~352 W / 100 % ~333 W. A diferença de ~7 % é o que resta, com a GPU1 a 99 % como gargalo de causa não determinada e 20-35 W de folga por placa. Pode haver algo acima de 2 % aqui, mas sem causa identificada não há item a propor (inferência).
