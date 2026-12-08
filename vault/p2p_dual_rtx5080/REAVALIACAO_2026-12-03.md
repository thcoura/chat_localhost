# Reavaliação do trabalho de otimização (2026-12-03, 23h)

Qwen3.8-27B UD-Q3_K_XL em 2x RTX 5080 (GPU1 em PCIe 4.0 x4 pelo chipset), contexto 675840, KV q4_0, 4 slots.
Todo o código está no clone `llama_p2p_ar/src` (base 6d8a888). O `$LLAMA_UPSTREAM_DIR` do usuário não foi tocado.
Detalhe de cada medição: `decode_longctx/HIPOTESES.md`. Pesquisa web: `decode_longctx/referencias/`.

## 1. Veredito

Progresso: SIM, contínuo. Cada rodada trouxe ganho medido contra o layer da mesma sessão.
Ainda há margem. O perfil da v7 mostra kernels longe do pico (FA 44 %, MMQ 26 %) e a pesquisa desta noite achou um
ganho exato que ninguém tinha aplicado aqui: o FA desperdiçava 25 % da conta com o padding de GQA (v8, seção 4).

## 2. Linha do tempo (prefill frio tok/s e geração tok/s, servidor real, mesma sessão em cada linha)

| etapa | prefill 121K | prefill 307K | prefill 637K | geração 121K / 307K / 637K |
|---|---|---|---|---|
| servidor do usuário antes de tudo (layer, np4) | ~2390 | ~1505 | n/m | 27,3 / 14,5 / 7,9 |
| PR #32520 + MMA fundido (layer) | 2404 | 1508 | 902 | 45,6 / 32,9 / 21,7 |
| tensor + all-reduce P2P Q8 próprio | 2058 | 1433 | 924 | 66,7 / 51,4 / 35,8 |
| tensor + MTP3 (fused-all) | 1700 | 1107 | 683 | 119,7 / 104,9 / 72,6 |
| v7: máscara posicional + lanes, tensor+MTP3 | 2261 | 1447 | 878 | 117 / 99 / 72 |
| v8: + ncols2=2 no FA, tensor+MTP3 | 2446 | 1687 | n/m | 124,7 / 99,5 / n/m |
| base da sessão v8: layer + máscara pos | 2495 | 1617 | n/m | 45,7 / 33,0 |
| layer + máscara pos + ncols2=2 (saída idêntica no servidor) | 2732 | 1878 | n/m | 45,7 / 32,9 |

n/m = não medido nesta etapa. A geração do MTP3 depende do texto gerado (aceitação do rascunho): com o ncols2=2 o texto a
307K mudou (empate numérico) e a geração foi de 106,9 para 99,5 sem mudança no kernel de geração.

## 3. Onde vai o tempo hoje (perfil nsys da v7, trace por nó de CUDA graph, GPU0, prefill frio)

| perfil | janela | ocupada | FA | MMQ | all-reduce | GDN |
|---|---|---|---|---|---|---|
| tensor 121K | 45,7 s | 92 % | 39 % | 46 % | 8 % | 6 % |
| tensor 307K | 186,6 s | 96 % | 63 % | 29 % | 5 % | 4 % |
| tensor+MTP3 121K | 55,0 s | 79 % | 34 % | 38 % | 5 % | 5 % |
| tensor+MTP3 307K | 212,4 s | 88 % | 59 % | 25 % | 4 % | 3 % |

Tetos medidos (`cuda_tests/mmapeak.cu`, 3142 MHz, igual nas duas GPUs, TFLOPS ou TOPS):
FP16 com acumulação FP32 135, FP16 com acumulação FP16 270, BF16 135, INT8 541, FP8 com acumulação FP32 270,
FP8 com acumulação FP16 541, FP4 block-scaled 1082. A proporção bate com o whitepaper (112,6 / 225,1 / 450,2 / 900,4 a 2617 MHz).
O FA do llama.cpp acumula KQ em FP32 e VKQ em FP16: teto combinado 180 TFLOPS.

Eficiência medida (v7): FA 79 a 83 TFLOPS úteis = 44 a 46 % de 180. Com o padding de GQA o hardware executa 8/6 disso
(cerca de 105 TFLOPS, 59 %). MMQ 140 TOPS = 26 % do INT8. O modelo é 81 % i-quants (IQ4_XS 35 %, IQ3_S 31 %), e eles
ocupam 79 % do tempo de MMQ.

Leitura: sem MTP o tensor já mantém as GPUs ocupadas 92 a 96 % do tempo. O ganho que sobra está dentro dos kernels
(FA e MMQ) e no custo do MTP no prefill (+20 % de tempo a 121K, +14 % a 307K, quase todo GPU ociosa esperando o host).

## 4. Revisão das hipóteses

| hipótese | estado | evidência |
|---|---|---|
| H1 conversão q4_0 para f16 a cada token domina a geração | CONFIRMADA e resolvida | Resultado 1-2, geração +67 a +125 % |
| H3 kernel vec relê K/V por cabeça | confirmada, contornada pelo MMA fundido | Resultado 2 |
| all-reduce no x4 limita o tensor no prefill | CONFIRMADA (16 s ociosos a 121K na v5), resolvida em boa parte | Resultado 5 e 7 (lanes), ociosidade agora 4-8 % |
| máscara densa F16 custa H2D e CPU | CONFIRMADA e resolvida | Resultado 5 e 7 (máscara posicional) |
| o FA já está no teto do hardware | REFUTADA | 59 % do teto contando o padding, 44 % útil |
| o FA desperdiça trabalho com GQA 6 (ncols2=8) | CONFIRMADA | v8: +8 a +17 % no prefill, seção 5 |
| FP4/FP6/FP8 nativo acelera o MMQ | REFUTADA para este modelo | FP6/FP8 têm a taxa do INT8, FP4 exige ativação FP4 com perda |
| MTP no prefill custa por trabalho de GPU | PARCIAL | a 307K: +7 s de FA (camada nextn) e +17 s de GPU ociosa (sincronização do host) |
| GDN chunked roda no tensor | REFUTADA | o tensor usa o kernel recorrente (exige H_k=16, o shard tem 8) |
| prefill é o gargalo do uso real | REFUTADA no uso medido | log do servidor exp: prefill 315 s, geração 1517 s em 149 pedidos |

O último ponto é do log real (`qwen38_server.log`, sessão do Claude Code até 443K tokens): 2 prefills frios grandes
(227K em 130 s e 65K em 69 s) e 147 incrementais de mediana 207 tokens (115 s no total). A geração ficou com 83 % do
tempo de serviço. Um reinício do servidor obriga a refazer o prefill frio da sessão inteira.

## 5. v8: ncols2=2 no FA (GGML_CUDA_FATTN_GQA_NCOLS2=2)

Mudança: `fattn.cu`, para lotes de 64 tokens ou mais usa 2 cabeças de consulta por tile (32 tokens x 2) em vez de 8
(8 tokens x 8, das quais só 6 existem). Mesma ideia do PR #31641 (aberto upstream). Backup `fattn.cu.pre_gqa2`.

| config (mesma sessão, 22:30-22:54) | 121K | 307K | md5 121K / 307K |
|---|---|---|---|
| layer + máscara pos | 2495 → 2732 (+9,5 %) | 1617 → 1878 (+16,1 %) | iguais / iguais |
| tensor + lanes | 2710 → 2942 (+8,6 %) | 1662 → 1936 (+16,5 %) | difere / difere |
| tensor + MTP3 + lanes | 2270 → 2446 (+7,7 %) | 1469 → 1687 (+14,8 %) | igual / difere |

KLD contra a referência layer (`llama_p2p_ar/results_g2/kl_progress.txt`, corpus da documento de teste):
tensor c32768 0,002595 → 0,002606 (± 0,00005), c131072 0,003372 → 0,003405 (± 0,00004), PPL igual dentro do erro.
layer c131072 0 → 0,003285 (no perplexity o layer não fica bit-idêntico, a diferença é do mesmo tamanho da de tensor
contra layer, que já foi aceita como ordem de soma). Aceito.
Promovido: `serve_qwen38_exp.sh` agora usa `bin_v8` com a variável (backup `.pre_v8`). Diff: `p2p_ar_v8_gqa2.diff`.

## 6. O que a pesquisa web trouxe (ranking para este sistema)

Fontes e marcação verificado/secundário: `referencias/pesquisa_atencao_prefill_2026-12-03.md` e
`referencias/pesquisa_gemm_multigpu_2026-12-03.md`.

| # | alavanca | ganho esperado | passa no critério? | estado |
|---|---|---|---|---|
| 1 | padding de GQA no FA (PR #31641) | 1,33x no FA | sim | FEITO (v8) |
| 2 | MTP no prefill: tirar a sincronização do host, rascunho só na cauda, sem readback antes da cauda (rdna-boosts #143/#206, turboquant #147) | até 14-20 % (custo medido) | alvo idêntico, aceitação pode cair | próximo |
| 3 | KQ com acumulação FP16 (teto 180 → 270) | até 1,5x no FA | só com KLD | a prototipar atrás de flag |
| 4 | KQ em INT8 (Q em q8, K q4_0 já inteiro) | teto 2x no FA, mas o PR #29846 mediu 0,97-1,02x em D=256 (spill) | KLD passou no PR | alto esforço |
| 5 | retune da config do FA D=256 para sm_120 e checagem de spill (`-Xptxas -v`) | 3-8 % | sim | barato |
| 6 | tabela MMQ própria de sm_120 para i-quants + cp.async | 2-6 % | sim | médio |
| 7 | GDN chunked no shard do tensor (H_k=8, H=24) | 1,5-2,5 % | KLD | barato |
| 8 | salvar o KV do slot em disco (`--slot-save-path`) antes de reiniciar | elimina o prefill frio após reinício (443K: ~4-6 min para ~8 GB lidos) | idêntico | a testar com KV unificado e estado do GDN |
| - | SageAttention | não aceita head_dim 256 | | descartado |
| - | atenção esparsa (XAttention, SpargeAttn, MInference) | 4-13x | NÃO | fora do critério |
| - | FP4/FP6/FP8 nativo nos pesos | 0 (mesma taxa do INT8) ou com perda | | descartado |
| - | FA3/FA4, cuDNN SDPA | sm_120 não tem wgmma/tcgen05, cuDNN acumula em FP32 | | descartado |

## 7. Energia

`power/sampler.py` grava GPU (NVML), CPU (RAPL) e PSU DC a 2 Hz. Ligado de novo às 22:47 (`power/sampler_20261203_2247.csv`).
Depois do reboot a PSU mudou de hwmon6 para hwmon5, e o sampler agora acha o dispositivo pelo nome.
Os perfis nsys e o A/B do ncols2=2 antes das 22:47 ficaram sem energia. Com o ncols2=2 as GPUs passam de 300 W no prefill
(o usuário viu 310-350 W, o sampler registrou 330-390 W de média de 1 s). Custo por token a calcular com `power/analyze.py`.

## 7b. Rodada 2026-12-04 00h (mesma sessão, base layer puro 2452 / 1548 tok/s a 121K / 307K)

| mudança | variável | tensor+MTP3 121K | tensor+MTP3 307K | aceite |
|---|---|---|---|---|
| v8 ncols2=2 (base desta rodada) | GGML_CUDA_FATTN_GQA_NCOLS2=2 | 2446 | 1687 | KLD ok |
| + eventos no meta backend, h_nextn no device, espera no device | GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 | 2505-2510 (+2,5 %) | 1718-1722 (+2,0 %) | md5 idêntico |
| + GDN chunked no shard do tensor (H_k=8, H=24) | GGML_CUDA_GDN_MMA_RELAX=1 | 2560 (+2,1 %) | 1748 (+1,5 %) | KLD c32768 0,002606 → 0,002570, c131072 0,003405 → 0,003461 (± 0,00005) |
| FA D=256 com 256 threads (sem spill no ptxas) | GGML_CUDA_FA256_VARIANT=1 (compilação) | 2201 (-12 %) | 1399 (-19 %) | DESCARTADO |

Contra o layer puro da mesma sessão: tensor+MTP3 2560 (+4,4 %) a 121K e 1748 (+12,9 %) a 307K.
Tensor sem MTP com GDN chunked: 3011 / 1969 (+22,8 % / +27,2 % sobre o layer puro).
Eventos: no modo tensor o meta backend não tinha eventos, e o MTP caía no caminho "extracting the h_nextn rows to host
memory" com synchronize() no host a cada lote. Implementados em ggml-backend-meta.cpp (backup .pre_events): um evento por
GPU e por lane, record nas duas lanes, wait nas duas lanes. Binários: bin_v9ev (eventos), bin_v10 (eventos + GDN).
Ociosidade que sobra no MTP (perfil v8ev_exp_p128k): espera de all-reduce, 6,5 s contra 2,5 s sem MTP a 121K.
Spill do FA (ptxas, D=256, ncols 64, K/V q4_0 fundidos): 255 registradores, 92/132 bytes de spill. Tirar o spill com
256 threads custou ocupação e ficou mais lento.

## 7c. Rodada 2026-12-04 01h (testes pausados às ~02:10 a pedido do usuário)

| teste | resultado (mesma sessão) | decisão |
|---|---|---|
| KQ com acumulação FP16 em 2 níveis (4 passos de 16 dims) | tensor 121K 2994 → 3001, 307K 1965 → 1954, KLD c32768 0,002643, c131072 0,003450 | descartado (sem ganho) |
| Nsight Compute do FA (D=256, KV q4_0, 64K, ncols 64) | tensor pipe 64,8 %, 255 regs, spill local 5,8 M req, conflito de banco 16 vias nas escritas em smem, ocupação 15,6 % | diagnóstico |
| dequant q4_0 com 1 bloco de 16 B por thread (sem conflito) | bit-idêntico, tensor 307K 1958 → 1890, MTP3 1748 → 1686 | descartado |
| -b 4096 / 8192 / 16384, -ub 1024 (tensor+MTP3, bin_v10) | -b 8192 limpo, 2 repetições: 2556 → 2709/2706 (+5,9 %) a 121K, 1742 → 1816/1813 (+4,2 %) a 307K, md5 igual. -b 16384 e -ub 1024: OOM | -b 8192 aceito |
| compilação concorrente (nice -n 19 -j 8) | tensor+MTP3 121K 2561 → 2322 (-9 %) | regra: não compilar durante medição |
| tile de 32 colunas (GGML_CUDA_FATTN_MAX_NCOLS=32) | compilado, não medido | pendente |

Estado para retomar: RETOMADA_2026-12-04.md.

## 8. Plano (ordem)

1. MTP no prefill (item 2 da seção 6), medido contra layer puro e tensor+MTP3 v8 na mesma sessão, com energia.
2. Retune da config FA D=256 e checagem de spill.
3. Protótipo KQ FP16 atrás de flag, gate de KLD.
4. GDN chunked no tensor, gate de KLD.
5. Tabela MMQ sm_120 para i-quants.
6. QA de estresse do exp (v8) e teste do `--slot-save-path`.
