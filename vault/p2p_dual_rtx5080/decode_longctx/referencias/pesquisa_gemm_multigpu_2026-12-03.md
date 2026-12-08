# Pesquisa: GEMM, FA, GDN e multi-GPU no prefill (2026-12-03)

Escopo: Qwen3.8-27B UD-Q3_K_XL, 2x RTX 5080 (sm_120), fork sobre 6d8a888. Pesquisa web e leitura local somente leitura.
Complementa pesquisa_prefill_2026-12-03.md (MTP no prefill, split-overlap, BIOS, ik -sm graph), sem repetir o que lá está.

Legenda: [V] verificado na fonte primária (página do PR, abstract do paper, whitepaper, código ou perfil local).
[S] secundário (snippet de busca, blog, relato sem página lida). Números de PR são do autor do PR, salvo indicação.

## 0. Fatos locais que mudam o ranking [V]

1. O GGUF não é majoritariamente k-quant. Composição por elementos (gguf-py, sem blk.64/nextn):
   IQ4_XS 34,8 %, IQ3_S 30,5 %, IQ3_XXS 8,8 %, Q3_K 7,5 %, Q5_K 6,3 %, IQ2_S 4,8 %, Q4_K 4,2 %, IQ2_XS 1,3 %,
   Q2_K 0,7 %, IQ2_XXS 0,7 %, IQ4_NL 0,3 %, Q8_0 0,1 %. Tipos IQ somam cerca de 81 %.
2. Tempo de MMQ por tipo (nsys/layer_fix_p300k.sqlite, soma das 2 GPUs, 89,5 s de MMQ):
   IQ3_S 31,3 s, IQ4_XS 30,4 s, IQ3_XXS 8,6 s, IQ2_S 6,3 s, Q4_K 3,9 s, Q3_K 3,5 s, IQ2_XS 1,8 s, Q5_K 1,1 s, Q2_K 1,1 s.
   Tipos IQ = cerca de 79 % do tempo de MMQ. k-quants = cerca de 11 %.
3. Participação no prefill, perfis v7 com --cuda-graph-trace=node, GPU0 (-ub 512 padrão):
   | perfil | wall prefill | FA | MMQ | GDN | AR (quant+add) | quantize_mmq_q8_1 |
   |---|---|---|---|---|---|---|
   | v7_tensor_p128k (121K) | 45,4 s | 17,8 s | 18,7 s | 2,6 s | 3,6 s | 1,4 s |
   | v7_exp_p128k (121K, MTP3) | 54,6 s | 18,8 s | 19,0 s | 2,5 s | 3,0 s | 1,2 s |
   | v7_tensor_p300k (307K) | 186,2 s | 117,6 s | 47,9 s | 6,8 s | 9,6 s | 3,5 s |
   | v7_exp_p300k (307K, MTP3) | 211,9 s | 124,8 s | 48,8 s | 6,3 s | 8,0 s | 3,2 s |
   A 121K FA e MMQ empatam (cerca de 37 % cada). A 307K FA = 62 % e MMQ = 24 %.
   MTP custa +20 % de wall a 121K e +14 % a 307K. No exp a 121K a GPU0 tem 56,2 s de span contra 48,1 s de kernels
   (cerca de 8 s ociosos). No tensor sem MTP a soma de kernels supera o span (overlap funcionando).
4. Eficiência da FA a 307K (tensor): 9,27e15 FLOP por GPU em 117,6 s = 79 TFLOPS.
   Whitepaper RTX Blackwell, RTX 5080 denso: FP16 com acumulação FP32 112,6, FP16 com acumulação FP16 225,1,
   FP8 com acum. FP16 450,2, FP8 com acum. FP32 225,1, INT8 450,2 TOPS, FP4 900,4. [V]
   fattn-mma-f16.cuh local: KQ acumula em float (T_C_KQ = tile<...,float>), VKQ em half2. KQ roda no teto de 112,6.
   Teto misto KQ+VKQ = 150 TFLOPS, logo a FA está em cerca de 52 % do teto atingível.
5. GDN em -sm tensor usa o kernel recorrente (gated_delta_net_cuda, 28.896 chamadas a 307K), nunca o chunked
   (gdn_single). Em -sm layer o chunked roda (gdn_single, 6,4 s nas 2 GPUs a 300K). Causa provável, não testada:
   select_gdn_mma_path exige H_k == 16 e H em {16,32,48,64}. O shard por GPU tem 8 heads K e 24 heads V.
6. MMQ em sm_120 para k-quants e IQ usa a tabela Ampere (mmq-config-blackwell.cuh só tem MXFP4/NVFP4):
   256 threads, occupancy 1, I = 128, J até 128, stream-k ligado. Nenhum ajuste específico de Blackwell para estes tipos.
7. A árvore local já tem: chunked GDN (#29353), few-row MMQ (mmq-few.cu, #31533), fused q8_0/q4_0/f8_e4m3 KV
   no MMA FA (fattn-fused-load.cuh, mesma ideia do #31802). Não tem KQ em INT8 na FA.
8. nvcc local 13.5. O bug de extração de bytes em IQ1_S/IQ2_S/IQ3_S no sm_120 (PR #28784, fechado sem merge) afeta
   nvcc 13.2.0 e 13.2.1, passa em 13.2.2 e 13.4.2 segundo bisect no PR. Não rebuildar com 13.2.0/13.2.1. [V]

## 1. Ranking por ganho esperado e esforço

| # | Alavanca | Ganho e2e esperado | Esforço | Exatidão | Evidência |
|---|---|---|---|---|---|
| 1 | Cortar o custo do MTP no prompt-sync (cabeça/LM head, janela do draft) | até 14-20 % (é o custo medido) | médio | alvo inalterado, aceitação pode cair | local [V], TheTom #147 e rdna-boosts #143 (ver pesquisa_prefill) |
| 2 | KQ da FA em INT8 MMA (Q -> q8 no kernel, K q4_0 já inteiro) sobre o fused-load local | +6-11 % a 121K, +10-21 % a 307K se FA ficar 1,2-1,5x | alto | não bit-exato, KLD levemente maior | #29846 [V], teto KQ 112,6 -> 450,2 [V] |
| 3 | Retune da config MMA FA D=256 para sm_120 (nbatch_fa, nwarps, ncols, stages) | +3-8 % (estimativa) | baixo-médio | ordem de soma muda, KL ~0 | FA a 52 % do teto [V], retune nbatch_fa no sirxsniper [S] |
| 4 | Tabela MMQ própria de sm_120 para IQ4_XS/IQ3_S/IQ3_XXS/IQ2_S + staging cp.async dos tiles IQ | +2-6 % (estimativa) | médio | tile I/J sem stream-k é exato, stream-k muda ordem | config Ampere em uso [V], torad-labs #101 [V] |
| 5 | Chunked GDN no shard de -sm tensor (aceitar H_k=8, H=24) | +1,5-2,5 % | baixo-médio | KL vs recorrente 0,000463 (upstream) | local [V], #29353 [V] |
| 6 | dequant temporário -> cuBLAS FP16 para tipos de bloco 16 (IQ2_S, IQ2_XS, Q3_K, Q2_K) | < 1 % | baixo | não bit-exato | ik #559 [V] |
| 7 | All-reduce abaixo de 8 bits | <= 2-3 % a 121K, menos a 307K | médio | com perda | arXiv 2411.09510, 2412.04964 [V abstract] |
| 8 | Fusões pequenas (short conv, concat) | < 1 % | baixo | exato | #33595, #33504 [V] |

Descartados: pesos k-quant/IQ em FP4/FP6/FP8 nativo (seção 2.2), ik_llama R4 em CUDA, context parallel,
#33427 (só Q8_0, já coberto pelo fused-load), #33426 (-0,78 % no próprio teste com Qwen3.8-27B).

## 2. Detalhes por pergunta

### 2.1 PRs recentes de prefill CUDA (llama.cpp e ik_llama.cpp)

llama.cpp, MMQ e Blackwell:
- #31533 few-row MMQ (2-24 colunas), merge 2026-11-12. Qwen3.8-27B Q4_K_M, 7 tokens draft: 5090 141,50 -> 170,67 tok/s
  (+20,6 %). Determinístico, sem stream-k fixup. O autor testou MMQ reestruturado com fatias K por warp: -4,8 a -5,4 %
  do tempo de matmul Q4_K, não enviado. Follow-ups prometidos: MUL_MAT_ID, fusão, novo padrão de carga de ativação no MMQ.
  Já está na árvore local. Afeta verificação do MTP, não o prefill grande. [V]
- #33584 few-row MMQ para pesos F8_E4M3, aberto 2026-12-03. Irrelevante para este GGUF. [V título]
- #33351 force_tiling no MMQ MoE, aberto 2026-11-30. Só MoE. [V título]
- #26704 CUTLASS W4A4 para MXFP4/NVFP4 denso em SM120, aberto (último push 2026-11-06). Pro 6000 Qwen3.6-27B NVFP4
  pp2048 4.732 -> 5.299 (+12 %). 5090 comentarista: 2.860-2.880 -> 3.730-4.089. Gaessler contra na forma atual.
  Não cobre k-quants nem IQ. [V]
- #22196 caminho nativo NVFP4 MMQ no sm_120 (relatado como presente desde b8967). Comparativos de comunidade em 5090,
  27B denso: NVFP4 vs Q4_K_M pp512 +29 a +42 % (5081 vs 3947, 5415 vs 3826). [S]
  Na árvore local o caminho NVFP4 quantiza a ativação para NVFP4 (quantize_mmq_nvfp4), logo é W4A4. [V]
- Nenhum PR upstream de 2026 encontrado que reajuste tiles MMQ de k-quant ou IQ para sm_120. [S, busca]
- #28784 correção IQ1_S/IQ2_S/IQ3_S em nvcc 13.2, fechado sem merge 2026-09-22. [V]

llama.cpp, FA (relevante porque a FA domina em contexto longo):
- #29846 fused KV dequant em fattn-mma-f16 com KQ em tensor core INT8 (Q quantizado para q8 no kernel, K desintercalado
  para int8), fechado 2026-10-02 sem merge. pp1024@d32768: RTX 3090 llama 8B q8_0 1,71x (ub8), 1,24x (ub64), 1,03x
  (ub512), q4_0 1,74/1,26/1,08. RTX 5070 Laptop (sm_120) llama 8B q8_0 2,01x (ub8), 1,52x (ub512). Qwen35 27B no 3090
  0,98x a ub512. Spill de 384 B em D=256 no Blackwell, pior caso -23 %, -5 % após retune. KLD llama 8B q8_0 0,000624
  vs 0,000574. Gaessler: "Don't make new PRs for this. I'm not going to review them." [V]
- #31802 fused q8_0/q4_0/f8_e4m3 KV no MMA FA, draft, 2026-12-01 voltou a draft após revisão de Gaessler. Bit-idêntico,
  "-2...-8 % fused-prefill cost on quant arms". Testado em 5080 e 5090. Gaessler prefere #31234 como modelo. [V]
- #31234 KV quantizado nativo no flash_attn_tile (dp4a, decode e lotes pequenos). Prefill grande mantém conversão. [S]
- #33425 corrige a soma de correção Q8_1 no FA vec para K q4_0/q4_1/q5_0/q5_1, aberto 2026-12-01. NMSE de teste
  0,8 -> <= 3e-5, erro mediano 43-60 % menor. Questão de exatidão do decode com K q4_0, não de velocidade. Vale conferir
  se o caminho vec local tem o mesmo defeito. [V]
- #33427 conversão f16 só das linhas usadas com -kvu, merge 2026-12-01. Só Q8_0. [V]
- 2x4ever #6 (fork) tiles Q4_0 direto no MMA FA, D=256, Qwen3.8-27B em 2x3090: -698 MiB por GPU, prefill -2 a -3 %. [V]

ik_llama.cpp (2026-11-27 em diante e relevantes):
- #2868 W4A4 NVFP4 MMQ em tensor core FP4 (sm_120/121, testado só GB10), merge 2026-11-09. Llama-3.1-8B pp2048 7.078
  (W4A4) vs 3.378 (int8) vs 6.020 (llama.cpp). KLD contra BF16 0,039 -> 0,072. Só NVFP4_KS. [V]
- #3051 (2026-11-30) e #3079 (2026-12-03) KV q8_0/q4_0 lido no lugar no MMA FA para lotes de verificação até 32 linhas.
  Logits FP32 bit-iguais. Ganho só em decode especulativo (+10 a +28 %). Sem ganho de prefill. [V]
- #3023 Q3_K_R4 e #3044 Q4_K_R4/Q5_K_R4 para -rtr em CUDA: regressão. Llama 8B Q4_K_M pp512 8.147 vs Q4_K_R4 2.059.
  O mantenedor: "better to just not have it". [V]
- #2575 IQ6_K no kernel MMA Q6_K de escala inteira: -3,5 % de tempo de mul_mat_q, não bit-idêntico. [V]
- #559 (2025) para tipos de bloco 16 (Q2_K, Q3_K, Q6_K, IQ2_XS, IQ2_S...) dequant + cuBLAS vence MMQ em lote grande.
  Q2_K a partir de 384 tokens (4080), demais cerca de +10 % a 4K tokens. Q2_K 70B ub4096 509 -> 723 t/s. [V]
- Sem PR de MMQ k-quant/IQ para sm_120 no ik entre 2026-11-27 e 2026-12-03 (páginas 1 e 2 da lista). [V]
- README ik: k-quants sem implementação CUDA row-interleaved. Nenhum benchmark direto ik vs mainline em k-quant/IQ
  no prefill de RTX 40/50 encontrado. [S]

### 2.2 k-quant/IQ -> FP4/FP6/FP8 com escala de bloco: exatidão e ganho

Representação exata dos níveis inteiros (análise própria sobre os formatos, conferir antes de implementar):
- e2m1 representa 0, ±0,5, ±1, ±1,5, ±2, ±3, ±4, ±6. Q3_K (q em [-4,3]) cabe exato. Q4_K (q-8 em [-8,7]) não cabe
  (5, 7). IQ4_XS/IQ4_NL (codebook -127..113) não cabem.
- e3m2 e e4m3 representam todo inteiro até 8 e até 16, respectivamente. Q4_K centrado cabe em e3m2/e4m3, Q5_K centrado
  ([-16,15]) cabe em e4m3, Q6_K ([-32,31]) não cabe.
- Escalas: d*sc de Q3_K/Q4_K (fp16 x inteiro de 6 bits) não é potência de 2, logo não cabe em UE8M0. Em UE4M3 só cabe
  se d sair para o epílogo por super-bloco e |sc| for <= 16 ou par até 32. Q4_K ainda tem o termo dmin*m, que exige a
  soma da ativação por sub-bloco, como o MMQ já faz.
- Ganho de vazão: no 5080 o kind::f8f6f4 com escala de bloco roda na taxa do FP8 com acum. FP16 (450,2), igual ao INT8
  (450,2). Na 5090 o mma FP8 com acum. FP32 mede 512 TFLOPS e o kind::mxf8f6f4 com escala unitária 1.021, bit-idêntico
  (tilelang #3790). Logo FP6/FP8 não ganha nada sobre o INT8 atual. [V]
- Só o FP4 (kind::mxf4, kind::mxf4nvf4) tem 2x (900,4). Esses kinds exigem e2m1 nos dois operandos
  (mma.cuh local: ".e2m1.e2m1"). Ativação em FP4 é com perda: ik #2868 KLD 0,039 -> 0,072. [V]
- Ativação FP8 e4m3 (3 bits de mantissa) tem menos precisão que q8_1 (int8 por bloco de 32) e roda na mesma taxa.
- Nenhum projeto encontrado que converta k-quant ou IQ para NVFP4/MXFP4/MXFP6 sem perda. NVFP4 em GGUF vem de checkpoint
  já NVFP4 ou exige calibração. [S]
Conclusão: com o critério de saída idêntica ou KL no erro, não há caminho de tensor core FP4/FP6 que acelere este GGUF.
O espaço de ganho no GEMM é software (33 % do pico INT8 com tipos IQ dominando, tile loading com lookup de codebook).

Observação lateral útil: o mesmo raciocínio de taxa vale para a FA. KQ hoje roda em FP16 com acum. FP32 (112,6).
INT8 (450,2) é 4x. K q4_0 já é inteiro em [-8,7], então só Q é quantizado (q8 por bloco de 32 em D), igual ao caminho
vec do decode upstream. Referências de atenção INT8: SageAttention (QK INT8, cerca de 2,1x sobre FlashAttention2,
"almost no end-to-end metrics loss"), SageAttention2 (QK INT4, PV FP8, cerca de 3x sobre FA2 na RTX 4090),
INT-FlashAttention (72 % mais rápido em Ampere). [V abstracts] Detalhe de suavização de K e acumulação PV no v1 [S].

### 2.3 Gated DeltaNet no llama.cpp

- #29353 GDN chunked (MMA), merge 2026-10-14. Prefill, -b 2048 -ub 2048: 5090 Qwen3.8-27B Q4_K_M +5,5 % (2048) e
  +5,8 % (4096), 4090 +3,1/+3,2 %, Pro 6000 Q8_0 +6,4/+5,8 %. KL médio 0,000463, top-1 98,824 %. Habilitado só em
  arquiteturas testadas (local inclui GGML_CUDA_CC_BLACKWELL). Com MTP/EAGLE3/DFlash (K > 1) não rodava, o caminho de
  replay de tokens pendentes da árvore local cobre parte disso. Follow-ups citados: scan CUDA cerca de metade da
  velocidade do Vulkan em protótipo, sugestão de reviver #22587. [V]
- #26001 (anterior, WMMA) fechado 2026-10-06 em favor do #29353. Ganho +18,7 % em GB202 (Qwen3.6 27B Q4_K_M), mas
  PPL +0,27 %, top-1 96,8 %. Um testador AMD mediu GDN em cerca de 19 % do prefill no MI210. [V]
- Participação local: GDN = 2,2 % (layer, 300K, chunked) e 3,0-5,5 % (tensor, recorrente). Ver item 5 do ranking.
- #33595 fusão do short conv (CONCAT/CPY/SSM_CONV) no prefill com estado lido no lugar, aberto 2026-12-03, KLD 0,
  +3,6 a +5,9 % em Inkling 2. #33504 (merge 2026-12-02) libera a fusão quando past é a célula de estado. Para Qwen3.8 o
  teto local é concat + ssm_conv = 1,8 s de 213 s a 307K (cerca de 0,9 %). [V]
- #32337 RFC "ragged batching for GDN hybrid models", aberto 2026-11-15. Não lido. [S título]
- ik_llama: #2913 kernel de prompt delta-net em tiles (offload parcial), #2783 sigmoid+mul fundido, #2751/#2757 prefill
  de contexto longo para Qwen3.8-Flash-Next (MoE). [V README]

### 2.4 Multi-GPU com link lento

- Pipeline parallel (-sm layer, n_batch > n_ubatch), PR #6017: llama 7B F16, n_batch 8192, 2 GPUs ub 256 vs 1 GPU
  ub 4096: pp2048 1,64x, pp4096 1,88x, pp8192 1,90x. slaren: "-ub 256" melhor para F16, n_batch 2048 já pega quase tudo.
  GGML_SCHED_MAX_COPIES padrão 4 (CMake local), mais cópias = mais buffer de compute. [V]
- Condições locais (llama-context.cpp): n_devices > 1, n_gpu_layers > n_layer_all, split LAYER, offload_kqv, sem
  tensor overrides, sem MoE cache, e todos os backends com async e events. Se a reserva falhar ele desliga o PP. [V]
- Medido local a 307K sem MTP: layer 199,2 s, tensor (fa_pm_so) 184,7 s. Tensor já vence. [V]
- Upstream TP (meta backend, #19378) entre 2026-11 e 2026-12: #33479 MoE cache com TP, #33080 recusa tensor em modelos
  com Hadamard dobrado, #32461 TP em CPU por NUMA, #32740 compact bias na FA. Nada de prefill denso. [V títulos]
- Piggidragon após #17: #18 --allreduce host|p2p (README: pp 866 -> 1181), #15 attention split no main, #19 workspace por
  fase, #20 MMVQ Ampere/Ada, #24 --prefill-budget, #25 --concurrent-prefill, #32 cache unificado com listas de células e
  máscara compacta (93K: 716-730 -> 751-756), #44 uma sincronização por split nas cópias de entrada do scheduler,
  #46-#59 MTP/DFlash. Abertos desde setembro: #5 KV no host por head, #7 attention split separado, #8 pipeline da entrega
  do KV do host. Nenhum novo de AR ou overlap depois do #18. [V]
- ik -sm graph: -grt (tipo do reduce) padrão f16, opções q8_0/bf16/f32, só para lotes > 32 tokens. [S] Discussão #1247:
  4x3090 Llama-3-70B Q4_0 PP 1.803 (ik graph) vs 288 (mainline tensor, fevereiro). [V] Issue #1730: Qwen3.6-27B em
  2x 5070 Ti caiu de cerca de 40 para 13 tps com -sm graph. [S]
- AR abaixo de 8 bits: arXiv 2411.09510, compressão 3,5-4,5x, TTFT até 2x, "negligible" degradação. arXiv 2412.04964
  (Flash Communication), TTFT cerca de 2x, comunicação 3x+, "nearly no sacrifice". Nenhum dos dois é sem perda. [V abstract]
  Localmente o AR já está sobreposto (soma de kernels > span no tensor), então o ganho se limita aos kernels de quantize/add
  (4-8 % do tempo de kernel) e ao que vazar do overlap.
- Context/sequence parallel: inviável. O GGUF tem 13,1 GB, cada GPU teria o modelo inteiro e ficaria sem espaço de KV.

### 2.5 -b / -ub para prefill longo com MTP

- Medido local: tensor com overlap rende melhor com -ub 256 (README do Piggidragon também manda usar metade do ubatch
  com --split-overlap). Layer + MTP: -ub 512 -b 16384. -b 2048 -ub 256 cortou a penalidade do MTP. (pesquisa_prefill)
- Restrições verificadas no código: chunked GDN exige n_tokens >= 64. MMQ satura com J = 128. A config MMA FA D=256
  usa no máximo 64 colunas por bloco (linhas 80-83 e 102-105 de fattn-mma-f16.cuh). Acima disso o ubatch maior só
  amortiza lançamentos, stream-k fixup e quantização de ativação. Com o fused-load local a conversão de KV por ubatch
  já não existe, então a dependência FA x ubatch é mais fraca que no upstream.
- #29846 mostra que o ganho de KQ INT8 cai com ubatch maior (1,71x em ub8 para 1,03x em ub512 no 3090). Qualquer
  mudança na FA precisa de nova varredura de -ub.
- Nenhuma medição pública CUDA de ubatch vs eficiência da FA em head_dim 256 encontrada. Única varredura achada é SYCL
  (Arc B60, Qwen3-4B): -ub 512 deixa 25-30 % de PP contra 2048, -ub 4096 colapsa. [S]
- Proposta de medição: llama-bench -fa 1 -d 131072,262144 -p 2048 -ub 256,512,1024,2048 em -sm tensor com o overlap,
  separando tempo de FA e MMQ no nsys com --cuda-graph-trace=node.

## 3. Próximos passos concretos (ordem sugerida)

1. Medir o custo do draft no prefill por componente (FA da camada MTP = +586 chamadas de FA a 307K, ociosidade de 8 s
   a 121K) e aplicar as opções já levantadas em pesquisa_prefill (item 3 de lá).
2. Teste barato para o item 5: relaxar a condição H_k/H do select_gdn_mma_path para o shard 8/24 e comparar
   gated_delta_net_cuda vs gdn_single em -sm tensor, com KL contra o layer.
3. Varredura de config da FA D=256 em sm_120 (ncols, nwarps, nbatch_fa) e da tabela MMQ para os 4 tipos IQ dominantes,
   ambas medidas a 121K e 307K.
4. Protótipo de KQ INT8 no MMA FA aproveitando fattn-fused-load.cuh (K q4_0 já desempacotado em registrador), começando
   pelo trecho de #29846, com gate de KL antes de qualquer medição de vazão.

## 4. Fontes

- llama.cpp: [#31533](https://github.com/ggml-org/llama.cpp/pull/31533) [#26704](https://github.com/ggml-org/llama.cpp/pull/26704)
  [#29846](https://github.com/ggml-org/llama.cpp/pull/29846) [#31802](https://github.com/ggml-org/llama.cpp/pull/31802)
  [#33425](https://github.com/ggml-org/llama.cpp/pull/33425) [#33426](https://github.com/ggml-org/llama.cpp/pull/33426)
  [#33427](https://github.com/ggml-org/llama.cpp/pull/33427) [#33595](https://github.com/ggml-org/llama.cpp/pull/33595)
  [#29353](https://github.com/ggml-org/llama.cpp/pull/29353) [#26001](https://github.com/ggml-org/llama.cpp/pull/26001)
  [#28784](https://github.com/ggml-org/llama.cpp/pull/28784) [#6017](https://github.com/ggml-org/llama.cpp/pull/6017)
  [#19378](https://github.com/ggml-org/llama.cpp/pull/19378) [#31234](https://github.com/ggml-org/llama.cpp/pull/31234)
- ik_llama.cpp: [README](https://github.com/ikawrakow/ik_llama.cpp) [#2868](https://github.com/ikawrakow/ik_llama.cpp/pull/2868)
  [#3079](https://github.com/ikawrakow/ik_llama.cpp/pull/3079) [#3023](https://github.com/ikawrakow/ik_llama.cpp/pull/3023)
  [#3044](https://github.com/ikawrakow/ik_llama.cpp/pull/3044) [#2575](https://github.com/ikawrakow/ik_llama.cpp/pull/2575)
  [#559](https://github.com/ikawrakow/ik_llama.cpp/pull/559) [disc. #1247](https://github.com/ikawrakow/ik_llama.cpp/discussions/1247)
  [issue #1730](https://github.com/ikawrakow/ik_llama.cpp/issues/1730)
- Forks: [Piggidragon](https://github.com/Piggidragon/llama.cpp) [torad-labs #101](https://github.com/torad-labs/llama.cpp/pull/101)
  [2x4ever #6](https://github.com/2x4ever/llama.cpp/pull/6) [sirxsniper](https://github.com/sirxsniper/llama-cpp-turboquant)
  [tilelang #3790](https://github.com/tile-ai/tilelang/pull/3790) [evanwtf #322](https://github.com/evanwtf/local-llm/issues/322)
- NVFP4 vs Q4_K_M em 5090 [S]: [LibertAI](https://huggingface.co/LibertAIDAI/Qwen3.8-27B-NVFP4-GGUF)
  [openclawdc](https://openclawdc.com/blog/nvfp4-vs-q4-k-m/)
- Whitepaper: [NVIDIA RTX Blackwell GPU Architecture v1.1](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf), tabela 4 (RTX 5080)
- Papers: [SageAttention 2410.02367](https://arxiv.org/abs/2410.02367) [SageAttention2 2411.10958](https://arxiv.org/abs/2411.10958)
  [INT-FlashAttention 2409.16997](https://arxiv.org/abs/2409.16997) [Comm. compression TP 2411.09510](https://arxiv.org/abs/2411.09510)
  [Flash Communication 2412.04964](https://arxiv.org/abs/2412.04964)
- SYCL ubatch [S]: [sanmai](https://sanmai.github.io/slop/2026/05/08/llama-cpp-batch-size-arc-b60.html)
- Perfis locais: decode_longctx/nsys/v7_{exp,tensor}_p{128k,300k}.sqlite, layer_fix_p300k.sqlite. Código: src/ggml/src/ggml-cuda.
