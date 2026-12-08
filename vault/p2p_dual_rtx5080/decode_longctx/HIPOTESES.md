# Geração lenta em contexto longo: hipóteses (2026-12-03, antes de qualquer medição)

Sintoma: layer, servidor real (np4, --kv-unified, KV q4_0): 63,8 tok/s a 0, 54,2 a 32K, ~14 a 313K, 7,9 a 637K.
Ajuste: 15,7 ms fixos + 0,175 ms por 1K de contexto. Tráfego mínimo do cache: 18.432 B por token de contexto
(16 camadas de atenção x K,V x 4 cabeças x 256 x 18/32 B). Banda efetiva da atenção ~105 GB/s (~11% de 960 GB/s).

Fontes: análise estática do código local (6d8a888) e pesquisa web (links no fim).

H1 (principal). --kv-unified liga o caminho kv_rows (src/llama-context.cpp:394, 729-731; llama-graph.cpp:114-126, 3216).
  Com kv_rows o despacho vai sempre para o kernel MMA f16 (ggml-cuda/fattn.cu:721-724, antes da regra
  "quantizado e batch <= 2 vai para VEC", :743-746). K e V q4_0 são convertidos inteiros para f16 a cada camada de
  cada token (fattn-common.cuh:1369-1377, 1397; convert.cu dequantize_block_q4_0). Tráfego por token de contexto e
  camada: 1152 lidos + 4096 escritos + 4096 relidos = 9344 B (8,1x o mínimo). Gap medido 9,1x: já está no limite de
  banda, mas sobre tráfego inflado.
  Sinal no nsys: por camada, 2x dequantize_block_q4_0<half> com grid ~2,55M a 637K, flash_attn_mask_to_KV_max,
  flash_attn_ext_f16<256,256,1,8>, fixup de stream-k.
  Sinal no llama-bench: com f16 a 128K a inclinação cai para ~0,077 ms/1K, sem kernels de dequantize.
  Correção upstream: PR #32520 (commit 5b1ba66, 2026-12-01) faz o VEC ler kv_rows com KV quantizado do mesmo tipo
  (Qwen3-4B q8_0 34K: 7,97 para 3,02 ms/token). Alternativas: rodar sem --kv-unified (-np 1), ou
  LLAMA_KV_ROWS_DISABLE=1 (llama-context.cpp:392).
  Relato igual: discussão #32226, Qwen3.8-27B 64K: kvu + q8_0 12,6 t/s, sem kvu 15,4, kvu + f16 15,8.
H2. A conversão é limitada por latência e lançamento (~82M blocos de 1 warp por token). Sinal: dequantize > 56% do
  tempo da atenção. Correção: blocos largos com loads vetoriais, ou dequant dentro do kernel MMA (PR #31802, rascunho:
  Qwen3.8-27B q4_0 ~120K numa 4090, 59,8 para 91,9 t/s).
H3. Se o kv_rows estiver desligado, o kernel VEC relê K/V para cada uma das 6 cabeças de consulta (grid z = cabeça Q,
  fattn-vec.cuh:108-114): 6912 B lógicos por token de contexto e camada, salvo dedupe pela L2.
  Teste A/B barato: LLAMA_KV_ROWS_DISABLE=1 contra o padrão. Correção: agrupar as cabeças GQA por bloco.
H4. Vários slots: a conversão cobre todas as células usadas do pool, não só a sequência ativa. Sinal: a geração de um
  slot fica mais lenta quando os outros slots enchem.
H5. CPU reconstrói rows + máscara a cada token (~3,8 MB enviados por GPU, GPU1 em x4). Estimativa < 3%.

Restrição de memória: a 637K só o q4_0 cabe (11,7 GB). f16 = 41,7 GB, q8_0 = 22 GB.
MTP (draft-mtp, o GGUF tem 1 camada nextn): verificação com batch > 1 também cai no caminho de conversão (issue #29935).
Relatos de MTP: 78 t/s a 32K, 65 a 128K (5090 Laptop, q4_0), quebra a 262K; 12,6 t/s após 261K (PRO 4000).

Plano de medição (depois da avaliação do QA, GPU livre):
 1. nsys de uma geração a ~300K no servidor real: confirmar H1 pelos nomes de kernel e frações de tempo.
 2. llama-bench -d 0,65536,131072 -n 32 com KV q4_0: padrão vs LLAMA_KV_ROWS_DISABLE=1 vs f16 (onde couber).
 3. Servidor com -np 1 sem --kv-unified a ~300K e 600K.
 4. Build com 5b1ba66 (PR #32520) aplicado no clone de teste, mesma medida.
 5. MTP --spec-type draft-mtp em 32K/128K/300K/600K, com e sem a correção.

Links: https://github.com/ggml-org/llama.cpp/discussions/32226 https://github.com/ggml-org/llama.cpp/pull/32520
https://github.com/ggml-org/llama.cpp/pull/31802 https://github.com/ggml-org/llama.cpp/issues/29935
https://github.com/ggml-org/llama.cpp/issues/27623 https://github.com/ggml-org/llama.cpp/issues/24166

## Resultado 1 (2026-12-03 00:57-01:15): A/B no servidor real, layer, 1 pedido, 128 tokens gerados, temp 0
decode_ab.sh, results/decode_ab.txt. Geração (tok/s, timings do servidor) e md5 do texto gerado:
| Variante | 121.531 tokens | 307.122 tokens |
|---|---|---|
| prefa_kvu (servidor de hoje: -np 4 --kv-unified, sem correção) | 27,30 (45886db2) | 14,54 (5c8c9f04) |
| fix_kvu (porte do PR #32520, -np 4 --kv-unified) | 35,99 (6d2bc152) | 21,79 (5c8c9f04) |
| fix_np1 (-np 1, sem KV unificado) | 38,11 (6d2bc152) | 23,76 (5c8c9f04) |
| fix_kvu_rowsoff (-np 4 --kv-unified, LLAMA_KV_ROWS_DISABLE=1) | 38,11 (6d2bc152) | 23,77 (5c8c9f04) |
Prefill igual em todas (~2390 tok/s a 121K, ~1505 a 307K).
- H1 confirmada: tirar a conversão q4_0 para f16 dá +32% (121K) e +50% (307K).
- fix_kvu, fix_np1 e rowsoff geram o mesmo texto: a correção leva ao mesmo caminho numérico do uso sem KV unificado
  (kernel vec), que é o caminho padrão do llama.cpp. prefa diverge a 121K (caminho MMA com conversão).
- LLAMA_KV_ROWS_DISABLE=1 mantém os 4 slots com KV unificado e chega à velocidade do -np 1 com 1 pedido. Custo
  provável: com vários slots ativos, a atenção percorre células de todos os slots (H4). Medir com 4 agentes.
- Ainda abaixo do piso: a 307K o piso de banda é ~19,6 ms/token (~51 tok/s), medido 42 ms (~47%). Candidato: H3,
  o kernel vec relê K/V uma vez por cabeça de consulta (6x).

## Resultado 2 (2026-12-03 01:40-01:59): MMA com dequant fundido (porte do PR #31802) no caminho kv_rows
Build: porte PR #32520 + porte PR #31802 (+ helper get_ncols2 do #32626, que o PR exige) + rota kv_rows: MMA fundido
quando aplica, senão vec. Primeira versão deixou o prefill mais lento (2390 -> 2265 a 121K; 1505 -> 1376 a 307K):
o dequant fundido em ubatch grande perde para uma conversão amortizada. Corrigido com limite de batch
(GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH, padrão 32): prefill voltou a 2406 / 1505.
| Variante (servidor real, layer, -np 4 --kv-unified) | 121K tg | 307K tg | md5 121K / 307K |
|---|---|---|---|
| servidor de hoje (prefa_kvu) | 27,30 | 14,54 | 45886db2 / 5c8c9f04 |
| vec (PR #32520) | 35,94 | 21,76 | 6d2bc152 / 5c8c9f04 |
| MMA fundido + limite de batch (final) | 45,53 | 32,76 | 45886db2 / 5c8c9f04 |
- +67% (121K) e +125% (307K) sobre o servidor de hoje, prefill igual.
- O texto gerado é idêntico ao do servidor de hoje nas duas profundidades: o MMA fundido faz exatamente as mesmas contas
  do caminho com conversão (mesmo kernel MMA f16, só sem a cópia). Nenhuma mudança numérica.
- nsys do vec a 307K (nsys/layer_fix_p300k): por token, flash_attn_ext_vec 13,0 ms por GPU (8 camadas, grid 1x7x24,
  ~218 GB/s efetivos), mul_mat_vec_q 7,3 + 6,9 ms (~920 GB/s, no limite). O vec relia K/V por cabeça de consulta.
- 637.695 tokens (contexto do QA de estresse + pergunta), MMA fundido: geração 21,67 tok/s, prefill 901 tok/s.
  Referência: o QA de estresse no servidor de hoje gerou a 7,87-7,90 tok/s nesse mesmo contexto (2,75x).

## Resultado 3 (2026-12-03 08:33-09:36): tensor com todos os patches + FA fused, contra layer fused, mesma sessão
Servidor real (decode_ab2.sh), -np 4 --kv-unified, ctx 675840, 1 pedido, 128 tokens, temp 0.
OOM inicial do tensor com flags P2P: buffers ov_bf16 (2x16 MiB/GPU) + p2p_rx somavam +38 MiB; o tensor a 675840 tem ~40 MiB
de folga na GPU0 (plain: 15852 MiB após carga, pico 15892). Correção: copy_bytes 16 MB quando P2P copy/híbrido
(env GGML_CUDA_AR_COPY_MAX_BYTES), dev_tmp+ov_bf16 = 32 MB = VRAM do original. Pico com todos os patches: 15894 MiB.
Backup antes da correção: llama_p2p_ar/allreduce.cu.v5_pre_memfix_backup.

| ctx | layer fused tg / pp | tensor todos os patches tg / pp | tensor plain tg / pp |
|---|---|---|---|
| 121K | 45,57 / 2404 | 66,67 (+46%) / 2058 (-14%) | 65,75 / 1381 |
| 307K | 32,88 / 1508 | 51,35 (+56%) / 1433 (-5%) | 50,82 / 1070 |
| 637K | 21,75 / 902 | 35,78 (+65%) / 924 (+2,5%) | 35,53 / 761 |

md5: 121K e 307K idênticos nos três. 637K: os três diferentes (layer b0c1bcd8, todos os patches e7df2273,
plain bdddd5a4). plain diverge do layer no caractere 50, todos os patches no 36: bifurcação de quase empate
na continuação do prompt bruto, presente já no tensor exato (sem Q8). Texto coerente nos três.

## Resultado 4 (2026-12-03 11:18-12:46): MTP (cabeça nextn do próprio GGUF) e contexto cheio
A/B curto (mtp/mtp_ab.sh, ctx 131072, chat, t=0): melhor n-max = 3. Tensor+MTP3: código 147, edição 174, 121K 126 tok/s
(layer base 62 / 61 / 46). ngram-mod sozinho +3-5% (só ganha quando o modelo copia texto do contexto). MTP+ngram = MTP.
Não cabia a 675840: o MMA com conversão reserva no compute buffer um scratch F16 do cache inteiro
(FLASH_ATTN_EXT de 12,6 MB alocado com 2652 MB, get_alloc_size). Fused em todos os batches
(GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000) zera o scratch: compute 3,4 -> 0,8 GB/GPU, MTP3 cabe (tensor 14,6 GB/GPU).

| ctx | layer fused (base) tg / pp | tensor fused-all tg / pp | tensor fused-all + MTP3 tg / pp | layer fused-all + MTP3 tg / pp |
|---|---|---|---|---|
| 121K | 45,57 / 2404 | 66,70 / 1969 | 119,70 / 1700 | 98,62 / 1796 |
| 307K | 32,88 / 1508 | 51,44 / 1323 | 104,93 / 1107 | 77,19 / 1062 |
| 637K | 21,75 / 902 | 35,74 / 822 | 72,56 / 683 | 54,19 / 612 |

md5: MTP com t=0 dá o mesmo texto do não-MTP em 307K/637K (tensor) e 637K (layer); 121K diverge (bifurcação
de lote na verificação, mesmo fenômeno tensor x layer). Custos de prefill: fused-all -4/-12/-9% (tensor) e MTP
mais -14 a -17% (a camada MTP processa o prompt depois de cada lote, de forma síncrona).

## Resultado 5 (2026-12-03 13:20-14:26): perfil do prefill (nsys) e três tentativas
Perfil tensor fused-all, p128k (nsys/mtp_nosync_fa.sqlite; CUDA graphs contados à parte dos kernels):
GPU ocupada 65 % de 63 s. Ocioso 21,5 s: 16,1 s esperando os dados do all-reduce (Q8, 1,6 MB por metade a 6,3 GB/s
no x4: limite do link), 4,2 s antes de lançamentos de CUDA graph, 0,7 s nas fronteiras de ubatch.
MTP3 soma ~9,6 s ociosos (host: o contexto do rascunho processa cada lote do alvo de forma síncrona) para ~1,6 s de kernel.
p300k (nsys/mtp_p300k_fa.sqlite): máscara KQ densa custa 14,1 s de cópia H2D para a GPU1 (100,7 GB pelo x4) e
~14,6 s de CPU preenchendo-a (buracos de ~6,5 ms por ubatch), de 235 s.

1) start() sem cudaEventSynchronize no host (allreduce.cu, ggml_cuda_ar_acquire_slot_start; GGML_CUDA_AR_START_SYNC=1
   volta ao antigo): tensor 121K 2058 -> 2103, MTP3 1700 -> 1765, md5 iguais. MANTIDO.
2) Conversão F16 compacta das linhas de kv_rows (gather): -2 % em tudo. Código mantido, DESLIGADO
   (GGML_CUDA_FATTN_KV_ROWS_GATHER=1 liga).
3) Máscara gerada na GPU a partir das posições (op nova GGML_OP_KQ_MASK_POS, um nó por camada, só prefill):
   md5 idêntico, H2D da GPU1 22,4 -> 7,6 GB, mas no layer a GPU0 passa a esperar a GPU1 entre ubatches
   (com a máscara do host as duas trabalham em paralelo em ubatches vizinhas): 121K 2396 -> 1615. No tensor a reserva
   dos nós de máscara não cabe a 675840 (OOM). Código mantido, DESLIGADO (LLAMA_KQ_MASK_POS_MIN=16 liga).
   Pendente: achar a dependência nova entre GPUs (traces nsys/layer_host.sqlite x nsys/layer_kqpos.sqlite).

Binário padrão validado depois disso (121K): layer 2397/45,63 md5 45886db2; tensor 2100/66,64 md5 45886db2;
tensor fused-all+MTP3 1765/119,51 md5 25b5c510.

## Resultado 6 (2026-12-03 14:34-15:40): prefill INCREMENTAL com o cache cheio (incr_ab.sh, results/incr_ab.txt)
Turno de agente: contexto em cache (cache_prompt, slot 0) + ~5K tokens novos + até 256 gerados, temp 0, 3 turnos.
Prefill incremental (média dos 3 turnos, tok/s) e tempo de um turno com 256 gerados:
| ctx | layer (base) | tensor fused-all | tensor fused-all + MTP3 |
|---|---|---|---|
| 121K | 1463 | 1373 (-6 %) | 1162 (-21 %) |
| 307K | 802, turno 14,3-14,5 s | 814 (+1 %) | 685 (-15 %), turno 10,0-10,1 s |
| 637K | 444, turno 23,3-23,9 s | 471 (+6 %), turno 18,0-18,5 s | 398 (-10 %), turno 16,1-16,6 s |
Tensor com gate de batch 32 (sem fused-all) deu OOM ao instanciar CUDA graph a 307K depois dos turnos de 121K
(folga ~40 MB): no uso real o tensor tem de rodar com GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000.

## Resultado 7 (2026-12-03 16:40-18:17): máscara posicional no FA + overlap entre ubatches (lanes), mesma sessão
Pesquisa web: referencias/pesquisa_prefill_2026-12-03.md. Diff: llama_p2p_ar/p2p_ar_v7_posmask_lanes.diff.
1) Máscara posicional (LLAMA_FA_POS_MASK_MIN=32): ggml_flash_attn_ext aceita máscara I32 [n_kv + n_tps] (posição de cada
   célula, INT32_MAX = invisível, depois a posição de cada token); o kernel MMA gera o tile 0/-inf a partir delas
   (fattn-mma-f16.cuh load_mask, sinal = stride negativo) e o KV_max vem de flash_attn_pos_to_KV_max. Some a máscara
   densa F16 (preenchida na CPU, copiada H2D para cada GPU, 652 MB por ubatch a 637K, e de novo no contexto MTP).
2) Lanes (LLAMA_SPLIT_OVERLAP=1, porte do PR #17 de Piggidragon/llama.cpp): ubatches >= 64 tokens alternam entre dois
   meta backends com streams próprios; eventos por subgrafo ordenam o estado (KV, GDN) entre lanes; o all-reduce de um
   ubatch sobrepõe o cálculo do seguinte. Rascunho MTP fica na lane 0.
Prefill frio, tok/s (md5 idêntico ao da mesma divisão: 121K 45886db2/25b5c510, 307K 5c8c9f04, 637K layer b0c1bcd8,
tensor e7df2273 como sempre):
| ctx | layer (base) | layer + máscara pos | tensor antes / agora | tensor+MTP3 antes / agora | tg MTP3 agora |
|---|---|---|---|---|---|
| 121K | 2429 | 2492 (+2,6 %) | 2007 / 2723 (+12 % vs layer) | 1765 / 2261 (-7 % vs layer) | 117,0 |
| 307K | 1538 | 1614 (+4,9 %) | 1323 / 1659 (+7,9 %) | 1107 / 1447 (-5,9 %) | 99,1 |
| 637K | 916 | 989 (+8,0 %) | 822 / 964 (+5,2 %) | 683 / 878 (-4,2 %) | 71,9 |
Geração tensor sem MTP: 66,4 / 50,4 / 34,6 (antes 66,7 / 51,4 / 35,7, -1 a -3 %).
-ub 256: tensor com P2P+Q8 dá EOS no 1o token de p128k; KLD c32768 ub256 BF16 0,002555 x Q8o1 0,002568 (= ub512):
empate numérico, não bug. -ub > 512 no layer não cabe a 675840 (compute 4,17 GB GPU0).
Incremental com cache cheio (incr_ab.sh, média de 3 turnos de ~5K tokens; turno = 5K lidos + 256 gerados), mesma sessão:
| ctx | layer (base) | layer + máscara pos | tensor + lanes | tensor+MTP3 + lanes (antes) |
|---|---|---|---|---|
| 121K | 1495 | 1535 (+2,7 %) | 1628 (+8,9 %) | 1401 (-6,3 %) (antes 1162, -21 %) |
| 307K | 824, turno 14,2 s | 866 (+5,1 %), 13,9 s | 906 (+10,0 %) | 816 (-1,0 %), turno 8,5 s (antes 685, 10,0 s) |
| 637K | 449, turno 23,4 s | 486 (+8,2 %), 22,6 s | 509 (+13,4 %), 17,5 s | 468 (+4,2 %), turno 14,1 s (antes 398, 16,3 s) |
Energia e custo: power/RESUMO.md.
