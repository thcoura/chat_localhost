# Pesquisa: atenção no prefill de contexto longo (RTX 5080, fattn-mma-f16, Qwen3.8-27B)

Data: 2026-12-03. Base do fork: llama.cpp 6d8a888 (2026-11-27) com #31802 portado.

Legenda: **[V]** conferido na fonte primária nesta pesquisa (PDF, PR, código, paper). **[S]** de segunda mão (fórum, blog de terceiro, agregador) ou dedução minha ainda não medida.

Gate de aceitação usado no ranking: saída idêntica, ou KLD/PPL iguais dentro do erro.

---

## 0. Ranking por ganho esperado e esforço

Lei de Amdahl com FA = 85 % do tempo a 307K: FA 1,33x dá prefill 1,27x. FA 1,5x dá 1,39x. FA 2,0x dá 1,74x.

| # | Mudança | Ganho esperado no kernel FA | Esforço | Passa no gate? | Evidência |
|---|---|---|---|---|---|
| 1 | Tirar o padding de GQA: razão 6 roda hoje com ncols2=8 (6 de 8 colunas úteis). Usar ncols2=2 (ou 6) | até 1,33x (25 % do MMA é trabalho em cabeça falsa) | baixo (seleção de ncols2, instâncias já compiladas) | sim, só muda ordem de soma do stream-k | [V] PR #31641 (1,33x em razão 6, D=256, batch 512, sm_86), [V] código do fork, [V] issue rdna-boosts #381 |
| 2 | KQ com acumulação FP16 (ou dois níveis: FP16 dentro de k=64, soma em FP32) | teto MMA 150 → 225 TFLOPS (1,5x) se continuar limitado por MMA | médio | incerto, exige medir KLD (logits altos em Qwen) | [V] taxas do whitepaper. Nenhum PR de llama.cpp encontrado |
| 3 | KQ em INT8: Q quantizado em blocos de 32 (como MMQ), K q4_0 vira int8 sem perda, escala por bloco em FP32 | teto 150 → 300 TFLOPS (2x) em teoria. Na prática D=256 não mostrou ganho no único PR que existe | alto | provável (KLD +9 % relativo em q8_0 no PR #29846) | [V] PR #29846 (fechado sem merge) |
| 4 | Conferências baratas: spill/stack frame em D=256 (`-Xptxas -v`), contagem de blocos do stream-k com 84 SMs, rotação K/V (#32407) ativa no caminho q4_0 fundido | 0 a 1,4x conforme o que aparecer | baixo | sim | [V] PR #33161, [V] issue #30784, [V] PR #32407 |
| 5 | MTP: draft ingere só a cauda do prompt, sem readback de nextn antes da cauda, `verify_h` copiando só a última linha | +1 % a +12 % no prefill total | baixo a médio | saída do alvo idêntica (aceitação do draft cai) | [V] rdna-boosts PR #143, #206. [V] turboquant #147 |
| 6 | PV em FP8 com acumulação FP16 (estilo SageAttention2++) | metade PV 225 → 450 | alto | duvidoso (P em e4m3 tem 3 bits de mantissa) | [V] SageAttention core.py, paper |
| 7 | Biblioteca cuDNN AOT sm120 (FP16, D=256, PackGQA 6) | provável perda ou empate (acumula em FP32 nos dois GEMMs) | médio | sim | [V] doc cuDNN, [S] números do 5090 |
| 8 | Atenção esparsa (MInference, FlexPrefill, XAttention, SpargeAttn) | 1,5x a 13,5x na atenção | alto | **NÃO** | [V] papers |
| 9 | FlashAttention-3/4 | não se aplica (wgmma e tcgen05 ausentes em sm_120) | n/a | n/a | [S] |

Conclusão curta: o kernel atual já está perto do teto de precisão mista. O ganho exato e barato que sobra é o padding de GQA. Acima disso só se ganha mexendo na precisão do acumulador de KQ ou no tipo de operando, e isso tem que passar por KLD.

---

## 1. Throughput oficial do tensor core da RTX 5080 (GB203)

Fonte: NVIDIA RTX Blackwell GPU Architecture, Appendix B, Table 4, p. 49-50. [V]
https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf

Valores denso/esparso, no boost de 2617 MHz, 84 SMs, 336 tensor cores de 5a geração:

| Precisão | RTX 5080 denso | esparso | RTX 5090 denso (Table 3) |
|---|---:|---:|---:|
| FP4 com acum. FP32 | 900,4 | 1801 | 1676 |
| FP8 com acum. FP16 | 450,2 | 900,4 | 838 |
| FP8 com acum. FP32 | 225,1 | 450,2 | 419 |
| FP16 com acum. FP16 | 225,1 | 450,2 | 419 |
| FP16 com acum. FP32 | 112,6 | 225,1 | 209,5 |
| BF16 com acum. FP32 | 112,6 | 225,1 | 209,5 |
| TF32 | 56,3 | 112,6 | 104,8 |
| INT8 (TOPS) | 450,2 | 900,4 | 838 |
| FP32 não tensor | 56,3 | | 104,8 |

Nota de rodapé 2 do PDF: o segundo número é "Effective TOPS / TFLOPS using the Sparsity Feature". A tabela não traz linha de MXFP4/NVFP4 separada. O FP4 listado é o block-scaled usado pelo DLSS/NVFP4.

**Hipótese de meia taxa com acumulação FP32: CONFIRMADA.** [V] FP16 e BF16 com acum. FP32 rodam a 112,6, metade dos 225,1 com acum. FP16. FP8 com acum. FP32 também é meia taxa (225,1 contra 450,2). INT8 roda a taxa cheia, 450,2 TOPS, igual a FP8 com acum. FP16 e 4x o FP16 com acum. FP32.

Confirmações adicionais:
- [V] PR #30672 (merge 2026-11-18, autores da NVIDIA) muda a escolha de precisão do cuBLAS por SKU "without imposing the FP32-accumulation throughput penalty on GeForce", e diz que RTX PRO e DGX Spark têm a mesma taxa para acum. FP16 e FP32. https://github.com/ggml-org/llama.cpp/pull/30672
- [S] gau-nernst escreveu FA do zero no 5090 com mma.sync e acum. FP32. Teto usado 209,5 TFLOPS. Melhor kernel próprio 197,7 TFLOPS (94,4 %), cuDNN 203,6 (97,2 %), flash-attn 190,6. D=128, bs=1, 8 cabeças, q=4096, kv=8192, 400 W. https://gau-nernst.github.io/fa-5090/
- [S] Fórum NVIDIA: usuário relata GEMM com `HMMA.16816.F32` passando o spec em ~10 % (clock real acima do boost nominal). Sem resposta oficial. https://forums.developer.nvidia.com/t/rtx-5090-specs-fp16-tensor-tflops-is-ambiguous/351063

### Leitura dos números medidos (dedução, [S])

O fattn-mma-f16 faz KQ em FP16 com acum. FP32 (112,6) e VKQ em FP16 com acum. FP16 (225,1). Com FLOPs iguais nas duas metades o teto combinado é 2/(1/112,6 + 1/225,1) = **150 TFLOPS** no boost nominal.

| Configuração de precisão | Teto MMA (TFLOPS) | vs atual |
|---|---:|---:|
| Tudo com acum. FP32 (cuDNN, FA2 padrão) | 112,6 | 0,75x |
| Atual: KQ acum. FP32, VKQ acum. FP16 | 150,1 | 1,00x |
| KQ acum. FP16, VKQ acum. FP16 | 225,1 | 1,50x |
| KQ INT8, VKQ FP16 acum. FP16 | 300,2 | 2,00x |
| KQ INT8, PV FP8 acum. FP16 | 450,2 | 3,00x |

Os 105 TFLOPS medidos a 121K valem 70 % de 150 se contam só cabeças úteis. Com o padding de GQA (seção 3.1) o hardware executa 8/6 disso, cerca de 140 TFLOPS, ou 93 % do teto nominal (uns 85 % se o clock real ficar perto de 2,85 GHz, não medido). Ou seja, o kernel está limitado por MMA na precisão atual. Vale confirmar com Nsight Compute (`sm__pipe_tensor_op_hmma_cycles_active`) antes de investir.

---

## 2. Atenção INT8/FP8/FP4 em GPU de consumo

### 2.1 SageAttention

Repositório: https://github.com/thu-ml/SageAttention . Versão pip atual 2.2.0 (inclui 2++). Código do SageAttention3 publicado em 2025-09-27. [V]

Despacho em `sageattention/core.py` (main, lido nesta pesquisa) [V]:
- `sm120` e `sm121`: `sageattn_qk_int8_pv_fp8_cuda(..., qk_quant_gran="per_warp", pv_accum_dtype="fp32+fp16")`. Comentário no código: "sm120 has accurate fp32 accumulator for fp8 mma and triton kernel is currently not usable on sm120".
- `head_dim > 128` gera `ValueError("Unsupported head_dim")`. **D=256 não é suportado.** Para usar a ideia em D=256 seria preciso kernel próprio (por exemplo KQ como soma de duas metades de 128).
- Suporta causal (`is_causal`), GQA e comprimentos diferentes de q e kv.

| Versão | Esquema | Precisão relatada | Velocidade relatada |
|---|---|---|---|
| SageAttention 1 (ICLR 2025, arXiv 2410.02367) | QK INT8 com K suavizado (menos a média), PV FP16 com acum. FP16 | sem perda de métricas end-to-end | ~2,1x sobre FA2 (paper) [S] |
| SageAttention2 (arXiv 2411.10958) | QK INT4 ou INT8 por thread, Q e K suavizados, PV FP8 e4m3 com acumulador FP22 e buffer FP32 | Llama3.1 WikiText PPL 6,013 → 6,019 (8b) / 6,256 (4b). LongBench 49,40 → 49,59 / 48,79. MMLU 0,635 → 0,634 / 0,607. Llama-3-262k InfiniBench 43,05 → 43,06 (FA3-fp8: 41,53). Cos sim 99,45 % média, 96,72 % pior camada (CogVideoX) | RTX4090 até 481 TOPS, 2,93x sobre FA2. TTFT Llama3.1 48K no 4090: 9,2 s → 5,7 s (8b). 100K no L20: 39,9 s → 25,4 s [V] |
| SageAttention2++ | igual ao 2, PV FP8 com acum. FP16 de dois níveis (`fp32+fp16`) | mesma precisão do 2 (README) | README: "560T, 2.7x faster than FlashAttention2" no RTX5090 [V] |
| SageAttention3 (NeurIPS 2025, arXiv 2505.11594) | NVFP4 microscaling em QK e PV, escala em dois níveis para P | cos sim 99,55 %. Só difusão/vídeo end-to-end. Nenhum resultado de PPL em LLM para inferência FP4. README recomenda o 2 para casos sensíveis a precisão | RTX5090: FA2 214, Sage2 (8 bit) 643, Sage3 1038 TOPS. HunyuanVideo 490 s → 164 s [V] |

- [S] ComfyUI discussion #11583: SageAttention 2.2 no 5090 ~30-35 % mais rápido em geração de imagem fim a fim. https://github.com/Comfy-Org/ComfyUI/discussions/11583
- [S] Blog NVIDIA descreve o SageAttention3 como NVFP4 feito para o SM 120.

Relevância: o caminho sm120 do Sage (QK INT8 + PV FP8 acum. FP16) é exatamente a linha "KQ INT8, PV FP8" da tabela da seção 1. A parte INT8 de QK é a de menor risco. A parte FP8 de P é a que mais pesa no erro.

### 2.2 INT8 para KQ dentro do llama.cpp / forks

**PR #29846 (Abai), "CUDA: fuse KV cache dequantization into fattn-mma-f16", fechado sem merge em 2026-10-02** [V]. https://github.com/ggml-org/llama.cpp/pull/29846
- Faz exatamente o que se procura: com KV q8_0 ou q4_0, D=128 e 256, e `nstages==2` (ubatch grande), KQ roda em IMMA. Q é quantizado em blocos q8 dentro do kernel e K é "deinterleaved to int8".
- PPL wikitext-2, Qwen3.5-27B Q4_0 (qwen35, mesma família do alvo), n_ctx 32768, RTX 3090: q4_0/q4_0 6,3941 → 6,3963 (± 0,042). q8_0/q8_0 6,3813 → 6,3811.
- KLD contra f16 (Llama 8B, 3090): q8_0 0,000574 → 0,000624. q4_0 0,012990 → 0,012844. Top-1 igual 98,85 % → 98,74 % (q8_0).
- Velocidade em pp1024@d32768, ub512: Qwen 27B no 3090 **0,98x** (q8_0) e 1,02x (q4_0). Gemma 2B (D=256) no RTX 5070 Laptop (sm_120) 0,97x / 1,01x. Llama 8B (D=128) no 5070 Laptop 1,52x / 1,73x, mas isso inclui a remoção do buffer de conversão que o fork já tem por #31802.
- Autor relata 384 B de spill em D=256 q8_0 no sm_120 e regressão de até -23 %, reduzida para -5 % com 256 threads e ocupação 1.
- Maintainers recusaram pelo tamanho (JohannesGaessler: "Don't make new PRs for this. I'm not going to review them."). Código e benchmarks no fork https://github.com/Abai/llama.cpp (branches `feature/cuda-fattn-...` e `benchmark/cuda-fattn-mma-fused-dequant`).
- Leitura: INT8 em KQ é viável em precisão. Em D=256 não houve ganho com aquela implementação, e a causa provável é pressão de registradores, não o teto do tensor core.

Outros achados [V]:
- Issue #31766 (fork marcelromano/lcpp-mi50-3090, commit f7712de7c): q8_0 K / q4_0 V com MMA int8/f16 e split-K, D=256, GQA 6, sm_86. Decode a 129K 13,9 → 30,0 t/s. "Prefill shows no speedup." https://github.com/ggml-org/llama.cpp/issues/31766
- O kernel vec já usa Q em q8_1 com `dp4a` contra K quantizado (só decode).
- Issue #29371 (fused dequant) fechada como stale em 2026-12-03.
- Busca no ik_llama.cpp por INT8 em FA: nada encontrado.

Desenho que passaria no gate (dedução, [S]): K q4_0 vale int4 × escala FP16 por bloco de 32 em D. int4 → int8 é exato. Com Q em blocos de 32 (como o MMQ já faz em todas as matmuls do modelo), cada `mma.m16n8k32.s8` cobre exatamente um bloco. Depois de cada mma aplica-se dK[linha,b]·dQ[coluna,b] ao int32 e acumula em FP32. Para D=256 são 8 FMAs FP32 por elemento de saída por tile, cerca de 1 operação FP32 a cada ~21 operações de tensor. A 450 TOPS isso ocupa ~37 % do pipe FP32 (56,3 TFLOPS), que também faz o softmax. Este overhead mais a pressão de registradores explicam por que D=256 não ganhou no #29846.

### 2.3 Acumulação FP16 ou BF16 em KQ no FA MMA

- Nenhum PR de llama.cpp encontrado que ofereça acumulação FP16 em KQ no fattn-mma-f16. O kernel ignora `GGML_PREC` (conferido no fork). [V]
- PR #17746 (JohannesGaessler, merge 2025-12) corrigiu overflow do acumulador FP16 de VKQ somando ln 8 ao máximo do softmax. Diz que FP32 ou BF16 resolveria, mas com custo de registradores ou falta de suporte. [V] https://github.com/ggml-org/llama.cpp/pull/17746
- PR #26675 (merge 2026-09-08) criou a API `ggml_prec_set_acc / ggml_prec_set_src` para declarar acumulador por op. Gancho natural para um modo FP16 opcional em FA. [V] https://github.com/ggml-org/llama.cpp/pull/26675
- PR #26856 (stew675) BF16 em tiles de FA para RDNA, fechado sem merge upstream: +5-15 % prefill, PPL perto de F32. Não é NVIDIA MMA. [V]
- PR #15261 (bf16 em fattn CUDA, WIP) fechado. [V]

### 2.4 PRs de throughput do fattn-mma-f16 (nov-dez 2026)

| PR | Estado | Conteúdo | Número | No fork? |
|---|---|---|---|---|
| #32407 (gaugarg-nv) | merge 2026-11-17 | rotaciona a ordem de leitura K/V para blocos concorrentes do stream-k compartilharem L2. Só com nstages > 1 | Qwen3.8-27B Q4_K_M no 5090: pp512@d131072 1290 → 1822 (1,41x), @d65536 1,25x, @d32768 1,07x | sim (`rotate` em fattn-mma-f16.cuh:2117) [V] |
| #32459 (Grouped Stream-K) | fechado sem merge, coberto por #32407 | grupos de 4 blocos em sub-filas | 5080 (protótipo): Qwen 1,069x, Llama 1,828x a 128K | n/a [V] |
| #31641 | aberto | ncols2 com menor padding de cabeça para batch ≥ 32 | razão 6, D=256, batch 512: 1,33x (sm_86). Qwen2.5-1.5B pp512@d16384 1,14x | **não** [V] |
| #32626 (JohannesGaessler) | merge 2026-11-28 | função única para ncols2 | o fork já espelha | sim [V] |
| #33161 | aberto | comprimento constante de carga de V quando DVp == DV | D=512: stack frame 272 B → 16 B, pp32000 650 → 1700 t/s (A6000) | verificar D=256 [V] |
| #32901 | merge 2026-11-25 | refatoração do carregamento de dados de FA | neutro | sim [V] |
| #33427 | merge 2026-12-01 | conversão f16 só das linhas usadas com kv_rows | +16 % em multi-slot | n/a [V] |
| #25635 | merge 2026-08-31 | swizzle XOR nos tiles K/V em smem | ganho em contexto alto (DGX Spark) | sim [V] |
| #30202 (am17an) | aberto, PoC | dequant on-the-fly q8/q4 no MMA | Qwen3.8-27B 128K, 8 tokens: 1,35-1,39x no RTX PRO 6000 | equivalente ao #31802 [V] |

Issue #30784 [V]: no 5090 o stream-k usava 340 blocos e 256 tiles e perdia 37-40 % a 128K. Um comentário mediu o **RTX 5080**: max_blocks = 2·84 = 168, ntiles_dst = 128, e forçar 256 deixou 24 % mais lento a 128K. O default 168 é o melhor no 5080 para aquele modelo. Fechada em 2026-12-02 como resolvida por #32407.

---

## 3. Métodos exatos para reduzir trabalho de atenção no prefill em chunks

### 3.1 GQA packing: o padding de 6 para 8 (maior ganho exato encontrado)

- No fork (`fattn.cu`, `get_ncols2`), em NVIDIA: `gqa_ratio > 4` → ncols2 = 8. Com 24 Q / 4 KV (razão 6) cada tile de 64 colunas leva 8 tokens × 8 slots de cabeça e 2 slots são lixo. [V]
- rdna-boosts issue #381 descreve o mesmo para Qwen3.8-27B em `-sm tensor` (12 Q / 2 KV por GPU): "pads the GQA group of 6 to 8: a quarter of its prefill attention work is padding (256 blocks of 64 columns per launch at ub 1024 instead of 192)". [V] https://github.com/stew675/llama-cpp-rdna-boosts/issues/381
- PR #31641 escolhe ncols2 em {2, 4, 8} pelo menor padding quando batch ≥ 32. Razão 6 → ncols2 = 2, ncols1 = 32, mesmas 64 colunas por tile, nenhum slot vazio. Medido 1,33x em razão 6 / D=256 / batch 512 e 1,24-1,42x de 32 a 2048 tokens, só em sm_86. [V] https://github.com/ggml-org/llama.cpp/pull/31641
- Custo: K/V de cada cabeça KV é lido por 3 tiles em vez de 1. Com a rotação do #32407 os três tendem a pegar o mesmo bloco no L2. Leitura de máscara cresce 4x por tile, mas o fork usa máscara posicional, então isso não pesa. [S]
- Numericamente cada linha (cabeça, token) faz o mesmo produto em D e o mesmo softmax por nbatch_fa. Muda só o número de tiles e, com isso, onde o stream-k corta e a ordem do fixup. Espera-se diferença só de arredondamento. [S]
- Alternativa: ncols2 = 6 com ncols1 = 8 (48 colunas) ou 16 (96). Precisa de nova instância de template. Não traz reuso maior que ncols2 = 2 com 64 colunas. [S]

### 3.2 Tiles maiores de Q por carga de K/V

- Config Ampere+ do fork para D=256, ncols=64: 128 threads, ocupação 2, nbatch_fa 32, 2 estágios. [V] (fattn-mma-f16.cuh:83)
- Subir para 128 colunas reduz pela metade o tráfego K/V por FLOP, mas dobra os acumuladores VKQ. Só ajuda se o kernel estiver limitado por memória ou smem. Pela conta da seção 1 ele está perto do teto de MMA, então o ganho esperado é baixo. [S]

### 3.3 Stream-K e split-KV

- O FA MMA do llama.cpp já usa stream-K com fixup, que equivale a split-KV dinâmico no prefill. PR #29435 (merge 2026-10-05) prefere tiles inteiros em kernels de 2 estágios com eficiência ≥ 75 %. No DGX Spark o hit de L2 foi de 41,8 % para 96,1 %. [V] https://github.com/ggml-org/llama.cpp/pull/29435
- No 5080 o default de 168 blocos foi o melhor medido (issue #30784). Depois de mudar ncols2 o número de tiles muda (ub512 com 24 cabeças: 256 → 192. Em tensor split com 12 cabeças por GPU: 128 → 96), então vale repetir a varredura de blocos e de `-ub`. [V]/[S]

### 3.4 FlashAttention-3/4 em sm_120

- FA3 é Hopper (wgmma + TMA). FA4 (CuTeDSL) saiu para SM80/SM90/SM100/SM110 sem SM120. sm_120 não tem wgmma nem tcgen05. O tensor core é acessado por `mma.sync` (com variantes novas block-scaled FP8/FP6/FP4 em m16n8k32/k64). Há TMA (`cp.async.bulk`). Smem de ~99 KB por bloco contra 228 KB no SM100. [S]
  - https://gist.github.com/solatticus/aab6ec3a0436748b021cbbdd12e8c739
  - https://github.com/lna-lab/blackwell-geforce-nvfp4-gemm
  - https://forums.developer.nvidia.com/t/fragment-layout-for-mma-sync-aligned-m16n8k64-with-fp4-e2m1-and-block-scaling-on-sm120/364020
  - pacote da comunidade com PRs não mergeados: https://huggingface.co/SecondNatureComputing/flash-attn-4-sm120
- Consequência: em sm_120 o FA2-like com mma.sync, que é o caminho do llama.cpp, já é a família certa. FA4 não traz instrução nova para essa GPU.

### 3.5 cuDNN SDPA em sm_120

- Biblioteca experimental `libcudnn_frontend_aot_sm120.so`, pré-compilada, feita para llama.cpp/ggml (citam ~30 ms por grafo novo como motivo). FP16/BF16 prefill com D 64/128/256, causal bottom-right, PackGQA pré-compilado para razões 2/4/6/8. KV quantizado q8_0/q4_0 só no backend flash-decode (n_q ≤ 8). Sem tensor de máscara, sem LSE, só `sm_120a`, só Linux. Sem números de desempenho na página. [V] https://docs.nvidia.com/cudnn/operations/Attention/aot_sm120_attention
- cuDNN BF16 no 5090 atinge 97,2 % de 209,5, ou seja, acum. FP32 nos dois GEMMs. [S] (gau-nernst). No 5080 isso dá teto de 112,6 contra 150 do kernel atual. Para prefill com q4_0 ainda exigiria dequant prévio para FP16. Não deve ganhar. Serve como referência de corretude e de teto FP32.

---

## 4. Aceleração aproximada de prefill longo (NÃO passa no gate de saída idêntica)

Todos mudam a saída. Nenhum foi avaliado em modelo híbrido com Gated DeltaNet, onde só 16 de 64 camadas têm atenção cheia e cada uma carrega mais da recuperação de longo alcance. [S]

| Método | Ganho relatado | Precisão relatada | Fonte |
|---|---|---|---|
| MInference (NeurIPS 2024) | até 10x no prefill, 1 A100. Base: 1M tokens ~30 min para 8B | "accuracy maintained" em InfiniteBench, RULER, PG-19, NIAH. Em comparação de terceiros a 128K: RULER 54,12 contra 76,89 do denso (Llama-3.1-8B, tabela do XAttention). WikiText 10,631 contra 6,013 (tabela do SpargeAttn) | [V] https://arxiv.org/abs/2407.02490 |
| FlexPrefill (ICLR 2025) | números de speedup só em figura (A100 80 GB) | RULER 128K: Llama 78,13 → 79,09, GLM 81,97 → 83,41, Yi 66,35 → 56,97, Qwen2 17,79 → 20,67 | [V] https://arxiv.org/abs/2502.20766 |
| XAttention (ICML 2025) | até 13,5x na atenção a 256K (densidade ~7 %) contra FlashInfer | RULER 128K Llama-3.1-8B: denso 76,89, XAttention 72,31 (stride 8), FlexPrefill 74,67, MInference 54,12 | [V] https://arxiv.org/abs/2503.16428 |
| SpargeAttn (ICML 2025) | Llama3.1 128K: ~4,5x na atenção com esparsidade 0,54. L40 fim a fim 52 s → 29,98 s. Construído sobre SageAttention 8 bit | Llama3.1 128K: WikiText 6,013 → 6,020, LongBench 38,68 → 39,06, NIAH 0,907 → 0,909 | [V] https://arxiv.org/abs/2502.18137 |

SpargeAttn é o de melhor relação precisão/ganho entre os aproximados. Também tem D ≤ 128 herdado do Sage. Nada disso foi encontrado em llama.cpp para CUDA. Os PRs de "sparse FA" no llama.cpp (DSA, QSA, MSA) servem modelos treinados com esparsidade e não se aplicam a Qwen3.8-27B denso.

---

## 5. Draft MTP (nextn) mais barato no prefill

**turboquant issue #147** (2026-05, fechada por stale em 2026-07-09) [V] https://github.com/TheTom/llama-cpp-turboquant/issues/147
- Causa: o servidor tratava a necessidade de hidden state do MTP como modo embedding completo. Cada token do prompt virava linha de saída e havia trabalho de head final desnecessário.
- RTX 3090, Qwen3.6-35B-A3B: input 1461 → 481 t/s a 1K e 1813 → 1194 t/s a 128K com draft-mtp2. Com o fix (PR #149, não aceito por ser gerado por IA, branch `claude-eric-steiner/llama-cpp-turboquant` `codex/mtp-prefill-hidden-state-fix`): 1190 t/s a 1K e 3528 t/s a 8K com mtp2, perto do sem MTP.

**rdna-boosts PR #143** (merge 2026-10-13, entrou em r52) [V] https://github.com/stew675/llama-cpp-rdna-boosts/pull/143
- 0001, opt-in `LLAMA_MTP_INGEST_TAIL=<tokens>`: o draft ingere só as últimas N posições do prompt. Saída do alvo inalterada (sha greedy igual). Aceitação 0,763 → 0,739 em prompt de 9,4K, igual em 32,6K.
- 0002, sempre ligado: em batches de prompt, `draft_mtp` copia só a última linha de hidden state para `verify_h` (antes ~84 MB por ubatch de 2048).
- Prefill em 31,5K: +9,6 % (r49) e +11,6 % (r50) com tail 4096. Na medição do mantenedor (3x R9700): +4,8 % no prefill, -4,4 % no decode, aceitação 0,821 → 0,715. Por isso ficou opt-in.

**rdna-boosts PR #206** (merge 2026-10-23, em r118) [V] https://github.com/stew675/llama-cpp-rdna-boosts/pull/206
- Com o tail ligado, o alvo ainda lia de volta o nextn de cada linha do prompt (~21 MB por ubatch de 2048) e `llama_get_embeddings_nextn()` chamava `ctx->synchronize()` nos dois backends após cada batch. O PR adiciona `llama_set_embeddings_nextn_from(ctx, seq_id, pos)` e pula as duas coisas antes da cauda.
- +1,9 % (IC95 +0,6 a +3,2) no autor. +1,24 % a +1,42 % no mantenedor. Hashes greedy idênticos. KLD de logits do prefill 0,000000.

**Atualizações após 2026-12-01** [V]
- rdna-boosts #418 (aberta 2026-12-03): ~1 % de perda de tg com MTP em Qwen3.8-27B desde o rebase 81a22ceb7, atribuída ao upstream #30139 (+289 nós no grafo). É decode, não prefill.
- Upstream: issues #33399 (Metal, prefill -3 % com draft-dflash2 desde #30139) e #33121 / #33084 (SYCL, prefill 2-3x mais lento com draft-mtp desde #31669, GDN replay ausente em SYCL). Nada novo para CUDA no prefill do MTP.
- turboquant: nenhuma atualização de MTP no prefill depois de 2026-11-15.

Para o fork (dedução, [S]): conferir se o caminho MTP3 marca todas as linhas do prompt como saída, copia o hidden state inteiro por ubatch ou sincroniza os dois GPUs a cada batch de prompt. Os três itens são saída-idêntica para o alvo. O tail opt-in troca aceitação por prefill e só vale com prompts muito longos.

---

## 6. Próximos passos sugeridos, em ordem

1. Medir com Nsight Compute o kernel D=256 do prefill a 121K e 307K: tensor pipe ativo, smem, L2 hit e spill. Confirmar se está limitado por MMA (seção 1).
2. Portar a seleção de ncols2 do #31641 para razão 6 (ncols2 = 2). Gate: PPL/KLD e varredura de `-ub`. Esperado até 1,33x no FA (~1,27x no prefill a 307K).
3. Compilar com `-Xptxas -v` e procurar stack frame/spill nas instâncias D=256 com q4_0 fundido (lição do #33161 e do #29846).
4. Protótipo de KQ com acum. FP16 em dois níveis atrás de flag. Medir KLD contra o baseline em contexto longo antes de qualquer conta de velocidade.
5. Só depois: KQ INT8 (reaproveitar o fork do Abai) com atenção à pressão de registradores em D=256.
6. Em paralelo, auditar o prefill do MTP3 contra os três pontos da seção 5.
