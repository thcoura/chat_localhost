# Ociosidade das GPUs no Qwen4-35B-A3B, split por camadas (2026-12-04)

Fontes (só leitura, nenhuma medição nova):
- `nsys/fork_gen_121k.sqlite`: fork (`llama-p2p`), prefill frio de 118.693 tokens (código) e geração de 256 tokens a 171 tok/s, MTP n-max 1, `-ub 256 -ts 57,43`, KV q4_0, FA fundido. CUDA trace com nós de grafo, OSRT e amostragem de CPU (~1,1 kHz).
- `nsys/q4_gen_p300k.sqlite`: upstream, prefill de 307.122 tokens (3342 tok/s) e 128 tokens gerados (70,6 tok/s, MTP n-max 3). Só CUDA trace.

Scripts e saídas brutas em `opt/profile_work/` (`analyze_fork.py`, `ubatch_fork.py`, `decode_fork.py`, `analyze_up.py`, `*_report.txt`). Os caches grandes foram apagados. Para rodar de novo: `python3 load.py <sqlite> fork.npz` e `python3 load.py <sqlite> up.npz`.

Definições:
- Ocupada = união dos intervalos de kernel daquela GPU (todos os streams). Cópias contadas à parte.
- Janelas do fork: prefill 4,2590 a 30,6065 s (26,348 s, do primeiro ao último kernel do prefill), decode 32,6867 a 34,1997 s (1,513 s, inclui a avaliação de 4 tokens do prompt).
- Estado do host = chamada CUDA de nível mais alto em curso na thread principal (única thread que chama a API). Fora de chamada = "código de CPU", detalhado pelas amostras.
- `StreamSync(stream GPU1)` é `cudaStreamSynchronize` no stream 29 da GPU1. No prefill esse stream está preso por `cudaStreamWaitEvent` ao trabalho da GPU0, então na prática o host espera a GPU0 terminar o ubatch (a GPU1 está parada durante 9,9 s dessa espera).

Ressalva: o CUPTI encarece cada chamada de API. Os tempos de host (launch, CPU entre launches) estão inflados em relação a uma execução sem trace. Os tempos de GPU não mudam.

## 1. Resumo

| Janela | GPU0 ocupada | GPU1 ocupada | as duas | só GPU0 | só GPU1 | nenhuma |
|---|---|---|---|---|---|---|
| fork prefill 119K | 67,5 % | 39,3 % | 17,6 % | 49,8 % | 21,6 % | 10,9 % |
| fork decode | 38,2 % | 35,9 % | 0,0 % | 38,2 % | 35,9 % | 25,9 % |
| upstream prefill 307K | 60,2 % | 40,2 % | 16,0 % | 44,1 % | 24,2 % | 15,7 % |
| upstream decode | 37,3 % | 45,1 % | 0,0 % | 37,3 % | 45,1 % | 17,7 % |

Com cópias somadas, fork prefill fica 68,5 % / 42,2 % e decode 39,8 % / 41,0 %.

Maiores causas de tempo ocioso (fork):

| # | Causa | Fase | Custo | O que muda para recuperar |
|---|---|---|---|---|
| 1 | Passagem GPU0→GPU1 serializada pelo host em cada ubatch: espera a GPU0 acabar, copia a ativação via host (D2H+H2D 2×8 MB), sobe a entrada dependente do KV por memória paginável e só então enfileira a GPU1 e depois o próximo ubatch da GPU0 | prefill | 13,8 ms por ubatch, 5,64 s = 66 % do ocioso da GPU0 = 21 % da janela | cópia GPU0→GPU1 assíncrona (escrita P2P no stream da origem, ou staging em memória fixada com eventos) sem `cudaStreamSynchronize`, para o host enfileirar o ubatch i+1 da GPU0 sem esperar o ubatch i. Ciclo vira limitado pela GPU0 (37,9 ms em vez de 52,7 ms, cerca de +35 % no prefill) |
| 2 | Desequilíbrio de carga: GPU0 tem 24 camadas e 37,9 ms de kernel por ubatch, GPU1 tem 16 camadas e 21,4 ms. A GPU1 fica parada 82 % do tempo ocioso dela com a GPU0 trabalhando | prefill | GPU1 ociosa 60,7 % da janela | depois do item 1, rebalancear pelo custo medido por camada (1,58 ms na GPU0, 1,34 ms na GPU1, os experts IQ3_S da GPU0 custam 1,5× os IQ4_XS da GPU1): cerca de 18 a 19 camadas na GPU0 dá ciclo de ~30 ms, cerca de +75 % sobre hoje, se a VRAM permitir |
| 3 | Fronteira de batch (`-b 2048`, a cada 8 ubatches): `cudaEventSynchronize` esperando a GPU1 drenar mais ~10 ms de CPU montando o próximo batch | prefill | 64 × 37,4 ms, 2,40 s = 28 % do ocioso da GPU0 = 9,1 % da janela (o excedente sobre um ubatch normal é 1,5 s) | `-b` maior (8192 ou mais corta 3/4 das fronteiras) e não drenar a GPU1 no fim do `llama_decode` |
| 4 | Serialização estrutural do split por camadas no decode: com uma sequência, uma GPU sempre espera a outra (as duas juntas = 0 %) e o MTP roda só na GPU1 | decode | GPU0 parada 45 % do passo (alvo na GPU1 + MTP), GPU1 parada 42,5 % (alvo na GPU0) | só split tensorial (as duas GPUs na mesma camada) remove. No split por camadas não há sobreposição possível |
| 5 | Trabalho serial de host entre grafos no decode: D2H de 2 MB de logits, amostragem na CPU sobre o vocabulário inteiro, montagem das entradas do MTP, `set_input_kpool`, realocação do grafo | decode | nenhuma GPU ativa 25,9 % da janela (~2,1 ms dos 11,2 ms do passo) | amostragem na GPU (só o id volta ao host), entradas do MTP montadas na GPU, os dois grafos do MTP fundidos, reutilizar alocação do grafo, cópias pequenas em memória fixada |

O embedding PLE na CPU (`per_layer_token_embd`) não é causa relevante: 125 amostras na thread principal no prefill inteiro (~0,11 s, 0,24 ms por ubatch, 0,4 % da janela), todas com a GPU0 ociosa, e 1.186 amostras nas 7 threads do pool rodando em paralelo. No decode, 1 amostra.

## 2. Fork, prefill (26,348 s, 118.693 tokens, 4486 tok/s)

### 2.1 Ocupação e pipeline

| GPU | kernel ocupada s | % | kernel+cópia s | % | ociosa s | % |
|---|---|---|---|---|---|---|
| 0 | 17,780 | 67,5 | 18,057 | 68,5 | 8,567 | 32,5 |
| 1 | 10,352 | 39,3 | 11,110 | 42,2 | 15,996 | 60,7 |

| Estado | s | % |
|---|---|---|
| as duas ocupadas | 4,649 | 17,6 |
| só GPU0 | 13,131 | 49,8 |
| só GPU1 | 5,703 | 21,6 |
| nenhuma | 2,865 | 10,9 |

### 2.2 Lacunas por duração

GPU0, 8,567 s ociosos em 821.276 lacunas:

| Classe | n | s | % do ocioso | % da janela |
|---|---|---|---|---|
| <5 us | 819.722 | 0,499 | 5,8 | 1,9 |
| 5-20 us | 1.059 | 0,006 | 0,1 | 0,0 |
| 20 us-5 ms | 22 | 0,017 | 0,2 | 0,1 |
| 5-20 ms | 409 | 5,650 | 65,9 | 21,4 |
| >20 ms | 64 | 2,396 | 28,0 | 9,1 |

GPU1, 15,996 s ociosos em 449.716 lacunas:

| Classe | n | s | % do ocioso |
|---|---|---|---|
| <5 us | 449.021 | 0,115 | 0,7 |
| 0,1-5 ms | 132 | 0,153 | 1,0 |
| 5-20 ms | 3 | 0,019 | 0,1 |
| >20 ms | 465 | 15,707 | 98,2 |

Quase todo o ocioso está em uma lacuna por ubatch. Na GPU0, o par (kernel anterior → seguinte) `rms_norm` → `k_bin_bcast` (fim de um ubatch → início do próximo) responde por 464 lacunas e 7,850 s (91,6 %). Na GPU1, `cpy/concat` → elementwise (405 lacunas, 12,698 s) e `dsv4_hc_post` → elementwise (59, 2,816 s), também fim → início de ubatch.

### 2.3 O que o host faz enquanto a GPU está ociosa

| Estado do host | durante ocioso GPU0 s | % | durante ocioso GPU1 s | % | com as duas ociosas s | % |
|---|---|---|---|---|---|---|
| código de CPU (fora da API) | 2,941 | 34,3 | 0,936 | 5,9 | 0,574 | 20,0 |
| launch de kernel | 2,146 | 25,1 | 4,900 | 30,6 | 0,158 | 5,5 |
| StreamSync(stream GPU1) | 2,076 | 24,2 | 9,898 | 61,9 | 1,962 | 68,5 |
| EventSync | 0,928 | 10,8 | 0,010 | 0,1 | 0,010 | 0,4 |
| StreamSync(stream GPU0) | 0,217 | 2,5 | 0,030 | 0,2 | 0,030 | 1,1 |
| cudaMemcpy* | 0,142 | 1,7 | 0,117 | 0,7 | 0,045 | 1,6 |
| alloc/free/register | 0,083 | 1,0 | 0,080 | 0,5 | 0,080 | 2,8 |
| total | 8,567 | | 15,996 | | 2,865 | |

Tempo da thread principal no prefill inteiro: launch 10,73 s (40,7 %), StreamSync 10,23 s (38,8 %), código de CPU 3,99 s (15,1 %), EventSync 0,93 s (3,5 %), memcpy 0,30 s. Foram 1.612.565 launches (3.539 kernels por ubatch), mediana 1,54 us por chamada. 40.991 chamadas acima de 20 us somam 6,76 s: são launches bloqueados por fila cheia, quase todos (12,65 ms por ubatch) com a GPU0 ocupada, ou seja, o host está à frente da GPU0 nesse trecho.

Funções de CPU (amostras fora da API) com a GPU0 ociosa, 3.157 amostras: kernel do SO 388, `set_input_kpool` 273, `ggml_cuda_graph_update_required` 229, `ggml_cuda_mmq_get_config_ampere` 174, `cudaGetDevice` 147, `ggml_backend_sched_split_graph` 145, get_rows do PLE 125, `ggml_format_name` 93, `ggml_gallocr_alloc_graph` 85. Com as duas ociosas (606 amostras): `ggml_cuda_graph_update_required` 110, kernel do SO 97, `set_input_kpool` 43, `cudaFuncSetAttribute` 35, heurísticas do cublasLt (SSS/TSS) 40, PLE 18.

Cópias no prefill: H2D para a GPU1 11,96 GB em 0,731 s (inclui 2×8 MB por ubatch da ativação vinda da GPU0 via host e a entrada de ~6,6 MB dependente do KV a ~7 GB/s, velocidade de memória paginável), D2H da GPU0 7,86 GB, P2P GPU1→GPU0 5,64 GB em 0,219 s (entradas do ubatch seguinte para a GPU0). No sentido GPU0→GPU1 não há P2P, tudo passa pelo host.

### 2.4 Linha do tempo de um ubatch (256 tokens)

Segmentação por lacunas >3 ms: 474 segmentos na GPU0 (464 ubatches mais alguns cortes no início), 409 ubatches normais e 64 de fronteira de batch.

| ms, ubatches normais (n=409) | mediana | média | p10 | p90 |
|---|---|---|---|---|
| ciclo (início GPU0 → início GPU0 seguinte) | 53,38 | 52,73 | 47,60 | 58,18 |
| GPU0 kernel ocupada | 38,41 | 37,86 | 34,66 | 40,95 |
| passagem: fim GPU0 → primeiro kernel GPU1 | 3,91 | 5,44 | 3,02 | 4,80 |
| GPU1 kernel ocupada | 21,80 | 21,42 | 19,22 | 23,44 |
| GPU0 ociosa (fim → próximo início) | 13,96 | 13,79 | 11,80 | 15,97 |
| início GPU1 → início GPU0 seguinte | 10,02 | 9,97 | 8,81 | 11,17 |
| sobreposição GPU1(i) com GPU0(i+1) | 12,07 | 13,37 | 10,90 | 12,73 |

| ms, ubatches de fronteira (n=64) | mediana | média |
|---|---|---|
| ciclo | 76,61 | 74,41 |
| GPU0 ocupada | 38,29 | 35,83 |
| GPU1 ocupada | 26,51 | 24,61 |
| GPU0 ociosa | 36,99 | 37,43 |

Sequência observada num ubatch normal (t=15,0 s):
1. Host enfileira os ~2.087 kernels da GPU0 em ~21 ms. GPU0 roda 38 ms.
2. Host bloqueia ~18 ms em `cudaStreamSynchronize` do stream da GPU1 (preso ao evento da GPU0).
3. Fim da GPU0. D2H 8 MB da GPU0 (31 us) e H2D 8 MB para a GPU1 (149 us), duas vezes, cada uma com sync. H2D de 6,6 MB para a GPU1 (0,93 ms) e sync de 2,2 ms esperando essa cópia.
4. Primeiro kernel da GPU1 ~3,9 ms depois do fim da GPU0.
5. Host enfileira os ~1.285 kernels da GPU1 e prepara o ubatch seguinte (grafo, split, alocação, `set_input_kpool`, cópias P2P de entrada para a GPU0): ~10 ms com a GPU0 parada.
6. Só então o ubatch seguinte começa na GPU0. A GPU1 termina o ubatch i já sobreposta a ele.

Host nas janelas (média por ubatch):

| Janela | ms | sync | CPU | launch | memcpy | outros |
|---|---|---|---|---|---|---|
| passagem [fim GPU0, início GPU1] | 5,44 | 3,74 | 1,03 | 0,16 | 0,06 | 0,44 |
| [início GPU1, início GPU0 seguinte] | 9,97 | 0,46 | 5,19 | 4,07 (1,65 bloqueado por fila cheia da GPU1) | 0,20 | 0,05 |
| fronteira de batch, GPU0 ociosa | 37,43 | 6,70 + EventSync 14,50 | 10,27 | 4,25 | 0,51 | 1,20 |

Amostras na janela [início GPU1, início GPU0 seguinte] (4.412): launch 1.831, `set_input_kpool` 232, `cudaStreamSynchronize` 212, `mmq_get_config` 135, `sched_split_graph` 125, `graph_update_required` 119, PLE 109, `cudaGetDevice` 109, `ggml_format_name` 79, `gallocr_alloc_graph` 75. Nas fronteiras (2.635): `cudaEventSynchronize` 1.035 (GPU1 ocupada 99 % desse tempo), `cudaStreamSynchronize` 477, launch 300.

Evolução com o contexto: ubatches 0-50 ciclo 41,9 ms (GPU0 29,7, GPU1 16,4), 200-250 ciclo 52,7 ms (37,9 / 21,5), 400-464 ciclo 58,3 ms (41,1 / 23,5). A GPU0 ociosa por ubatch fica entre 11 e 16 ms o tempo todo.

Conta do ocioso da GPU0 (8,567 s):

| Parcela | s | % do ocioso | % da janela |
|---|---|---|---|
| passagem serial em ubatch normal (409 × 13,8 ms) | 5,64 | 65,9 | 21,4 |
| dessa: espera da GPU0 + staging + upload paginável + syncs (5,4 ms) | ~2,2 | | |
| dessa: host enfileirando a GPU1 e preparando o próximo ubatch (8,4 ms) | ~3,4 | | |
| fronteira de batch (64 × 37,4 ms) | 2,40 | 28,0 | 9,1 |
| dessa: EventSync esperando a GPU1 | 0,93 | | |
| bolhas entre kernels <5 us | 0,50 | 5,8 | 1,9 |
| resto | 0,03 | 0,3 | 0,1 |

### 2.5 Kernels (soma das durações)

GPU0, 17,905 s, 1.000.633 kernels:

| Categoria | s | % | n | média us |
|---|---|---|---|---|
| MMQ experts MoE IQ3_S (mmq_x=8) | 5,680 | 31,7 | 22.272 | 255,0 |
| MMQ experts MoE Q4_K (mmq_x=8) | 2,423 | 13,5 | 11.136 | 217,6 |
| MMQ densa/compartilhada Q8_0 (mmq_x=128) | 2,337 | 13,1 | 113.964 | 20,5 |
| FlashAttention | 1,771 | 9,9 | 5.580 | 317,5 |
| MMQ stream-k fixup Q8_0 | 0,839 | 4,7 | 114.144 | 7,4 |
| lightning indexer | 0,646 | 3,6 | 2.790 | 231,4 |
| GDN | 0,567 | 3,2 | 16.722 | 33,9 |
| conv (ssm_conv/im2col) | 0,549 | 3,1 | 8.835 | 62,2 |
| hyper-connection pre/post | 0,492 | 2,7 | 44.640 | 11,0 |
| elementwise | 0,456 | 2,5 | 224.662 | 2,0 |
| quantização de ativação q8_1 | 0,351 | 2,0 | 147.846 | 2,4 |
| roteamento/redução MoE | 0,346 | 1,9 | 55.728 | 6,2 |
| norm | 0,342 | 1,9 | 60.450 | 5,7 |
| top-k | 0,237 | 1,3 | 30.312 | 7,8 |
| GEMM cuBLAS | 0,232 | 1,3 | 32.070 | 7,2 |

GPU1, 10,538 s, 641.515 kernels:

| Categoria | s | % | n | média us |
|---|---|---|---|---|
| MMQ experts MoE IQ4_XS (mmq_x=8) | 2,518 | 23,9 | 7.424 | 339,2 |
| MMQ experts MoE Q4_K (mmq_x=8) | 1,691 | 16,0 | 7.658 | 220,8 |
| MMQ densa/compartilhada Q8_0 | 1,560 | 14,8 | 75.976 | 20,5 |
| FlashAttention | 1,277 | 12,1 | 3.956 | 322,8 |
| MMQ stream-k fixup Q8_0 | 0,553 | 5,2 | 76.096 | 7,3 |
| lightning indexer | 0,435 | 4,1 | 1.978 | 219,7 |
| GDN | 0,386 | 3,7 | 11.148 | 34,6 |
| hyper-connection pre/post | 0,339 | 3,2 | 30.232 | 11,2 |
| top-k | 0,165 | 1,6 | 21.443 | 7,7 |

Por camada e por ubatch, o GEMM dos experts custa 0,51 ms (IQ3_S) + 0,22 ms (Q4_K) na GPU0 e 0,34 ms (IQ4_XS) + 0,23 ms (Q4_K) na GPU1. Contagem por ubatch: GDN 36 vs 24 kernels (12 vs 8 camadas GDN), hyper-connection 48 vs 32,5 chamadas. Divisão efetiva 24/16 camadas e 64/36 do trabalho de GPU, não 57/43. Os experts usam mmq_x=8 porque cada expert recebe ~8 tokens de um ubatch de 256: o GEMM de MoE fica limitado pela leitura de pesos.

## 3. Fork, decode (1,513 s, 256 tokens, 133 passos do alvo, 1,92 tokens por passo)

| Segmento por passo (ms) | mediana | média | % do ciclo |
|---|---|---|---|
| alvo na GPU0 (span) | 4,768 | 4,747 | 42,5 |
| dele, kernel ocupado | 4,327 | 4,251 | 38,0 |
| passagem GPU0 → GPU1 | 0,215 | 0,244 | 2,2 |
| alvo na GPU1 (span) | 3,417 | 3,539 | 31,7 |
| dele, kernel ocupado | 3,257 | 3,267 | 29,2 |
| fim do alvo → primeiro kernel do MTP (D2H de logits, amostragem, entradas do MTP) | 0,679 | 0,690 | 6,2 |
| MTP na GPU1 (dois grafos e a lacuna entre eles) | 1,558 | 1,540 | 13,8 |
| dele, kernel ocupado | 0,814 | 0,794 | 7,1 |
| fim do MTP → início da GPU0 | 0,336 | 0,419 | 3,8 |
| ciclo | 10,968 | 11,180 | 100 |

O alvo roda em 8 grafos CUDA na GPU0 e 6 na GPU1, o MTP em 2 grafos na GPU1 (89 kernels, 0,21 ms e 102 kernels, 0,60 ms por passo). Lacunas internas entre grafos: 0,5 ms por passo na GPU0 e 0,27 ms na GPU1.

| Estado | s | % |
|---|---|---|
| as duas ocupadas | 0,000 | 0,0 |
| só GPU0 | 0,578 | 38,2 |
| só GPU1 | 0,543 | 35,9 |
| nenhuma | 0,392 | 25,9 |

Lacunas: GPU0 tem 133 lacunas de 5-20 ms (0,856 s, 91,5 % do ocioso), uma por passo, cobrindo alvo da GPU1 + MTP. GPU1 tem 134 de 5-20 ms (0,742 s, 76,5 %) cobrindo o alvo da GPU0, e 265 de 0,1-1 ms (0,187 s, 19,3 %), que são as lacunas de host em volta do MTP.

Host com as duas GPUs ociosas (0,392 s): código de CPU 0,172 s (43,9 %), StreamSync 0,160 s (40,7 %, esperando cópias: D2H de logits 2,05 MB por passo em 0,29 ms, 46 cópias H2D pequenas por passo), gestão de grafo 0,022 s, memcpy 0,016 s. Amostras de CPU nesse estado: `std::vector::_M_fill_append` 26, `llama_token_data_array_partial_sort_inplace` 24, `set_input_kpool` 23, `common_sampler_sample` 21, `ggml_gallocr_*` 15, `llm_graph_result::~llm_graph_result` 7, `ggml_backend_sched_split_graph` 6. Na thread principal, 79,6 % das amostras do decode estão em `cudaStreamSynchronize`.

Host por segmento do passo (ms): passagem 0,24 (sync 0,17), fim do alvo → MTP 0,69 (sync 0,34, CPU 0,30), dentro do MTP 1,54 (CPU 0,82, sync 0,66), fim do MTP → GPU0 0,42 (CPU 0,30).

Kernels do decode (soma): GPU0 0,626 s, com MMVQ densa Q8_0 0,213 s (34,0 %), MMVQ experts IQ3_S 0,056 s, elementwise 0,048, get_rows 0,044, quantização q8_1 0,037, MMVQ experts Q4_K 0,031, construção de índice esparso do FA 0,030, FA 0,016, GDN 0,013, indexer 0,012. GPU1 0,633 s, com MMVQ densa Q8_0 0,156 s (24,7 %), MMVQ Q6_K 0,115 s (18,1 %, saída/lm_head, 431 us por chamada), MMVQ experts IQ4_XS 0,041, Q4_K 0,026, FA 0,015, indexer 0,010.

## 4. Upstream (nível grosso)

Prefill 4,731 a 96,318 s (91,587 s, 307.122 tokens). Decode 96,649 a 98,559 s (1,911 s, 128 tokens, aceitação do MTP 0,456).

| Prefill | GPU0 | GPU1 |
|---|---|---|
| kernel ocupada | 55,10 s (60,2 %) | 36,79 s (40,2 %) |
| ociosa | 36,49 s | 54,80 s |
| ocioso em lacunas >5 ms | 96,3 % | 96,1 % |
| ocioso <5 us | 1,33 s (3,6 %) | 0,31 s (0,6 %) |
| host: StreamSync(stream GPU1) | 14,56 s (39,9 %) | 35,89 s (65,5 %) |
| host: código de CPU | 10,24 s (28,1 %) | 3,62 s (6,6 %) |
| host: launch | 7,37 s (20,2 %) | 14,75 s (26,9 %) |
| host: EventSync | 2,75 s (7,5 %) | 0,02 s |
| outra GPU ocupada durante o ocioso | 60,6 % | 73,8 % |

Por ubatch (1.206 ciclos, 1.056 normais e 150 de fronteira, a cada 8 ubatches): ciclo 64,7 ms, GPU0 45,7 ms, GPU1 26,4 ms, GPU0 ociosa 18,0 ms (passagem 5,7 ms). Na fronteira o ciclo vai a 151,6 ms, GPU0 ociosa 105,2 ms e GPU1 ocupada 58,1 ms. As fronteiras custam 13,3 s a mais (14,5 % da janela). Ciclo cresce com o contexto: 45,0 ms nos ubatches 0-100, 63,6 ms em 500-600, 80,9 ms em 1100-1200.

Mesma estrutura do fork (staging GPU0→GPU1 pelo host, host serial), mais dois custos que o fork já removeu:
- dequantização do KV q4_0 para F16 antes do FA: 3,53 s na GPU0 e 2,90 s na GPU1 no prefill, e no decode 0,325 s na GPU0 (43,9 % do kernel) e 0,259 s na GPU1.
- H2D para a GPU1 de 71,7 GB em 7,61 s (8,3 % da janela, ~60 MB por ubatch), entrada dependente do KV maior a 300K. No fork são 11,96 GB em 0,73 s.

Decode upstream: as duas juntas 0 %, nenhuma 17,7 %, GPU0 37,3 %, GPU1 45,1 %. GPU1 com FA 0,391 s (30,5 %), dequantização do KV 0,259 s e Hadamard (fwht) 0,187 s. Host 82,4 % em StreamSync.

## 5. Por que um modelo denso ocupa mais

O custo de host por ubatch é quase fixo: ~13,8 ms de passagem serial mais ~5 ms amortizados de fronteira de batch, e o enfileiramento de ~3.500 kernels por ubatch (roteamento MoE, GDN, hyper-connection, indexer, top-k). Com 3B ativos, a GPU0 trabalha só 37,9 ms por ubatch, então esse custo fixo vira 26 % do ciclo (13,8 de 52,7 ms) e a GPU1 fica limitada a 21,4 de 52,7 ms. Um denso de 32B com o mesmo `-ub` tem várias vezes mais trabalho de GPU por ubatch e menos kernels por camada, então a mesma passagem serial pesa proporcionalmente menos. Isso é inferência a partir destes traces. Não há trace de modelo denso aqui.

## 6. O que mudar, em ordem de ganho estimado

1. Passagem GPU0→GPU1 assíncrona no prefill: cópia da ativação sem passar pelo host (escrita P2P no stream da GPU0, já que o sentido GPU1→GPU0 funciona por P2P) ou staging com buffer fixado duplo e `cudaStreamWaitEvent`, sem `cudaStreamSynchronize`. Entrada dependente do KV em memória fixada (ou montada na GPU) e sem sync. Com isso o host enfileira o ubatch i+1 da GPU0 antes de esperar o ubatch i, que é o pipeline do sched. Ciclo limitado pela GPU0: 52,7 → ~38-40 ms (cerca de +35 % no prefill). O custo de host por ubatch medido (~15-17 ms de launch e CPU, com o trace) fica abaixo do tempo da GPU0.
2. Rebalancear as camadas pelo custo medido depois do item 1: ~18-19 camadas na GPU0 dá ~30 ms por GPU, cerca de +75 % sobre hoje. Limitado pela VRAM dos experts e do KV a 655K.
3. `-b` maior no prefill e sem drenagem da GPU1 a cada `llama_decode`: hoje 1,5 s (5,7 %) acima de um ubatch normal, ~0,4 s com `-b 8192`.
4. Decode, dentro do split por camadas: tirar o host do caminho entre grafos (amostragem na GPU, MTP com entradas na GPU e um só grafo, sem realocação por passo). Teto de recuperação 25,9 % da janela, 11,2 → ~8,3 ms por passo no limite.
5. Decode, estrutural: as duas GPUs nunca trabalham juntas em split por camadas (0 %). Só split tensorial muda isso.
