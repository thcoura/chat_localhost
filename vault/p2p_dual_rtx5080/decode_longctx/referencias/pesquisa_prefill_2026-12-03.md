# Pesquisa web: alternativas para o prefill (2026-12-03, agente de pesquisa, não verificado localmente)

Prioridade sugerida pela pesquisa (ganho esperado x esforço):
1. Overlap do all-reduce de um ubatch com o compute do próximo (fork Piggidragon PR #17, `--split-overlap`, CUDA):
   4070+3060 (3060 em PCIe 3.0 x4), Qwen3.8-27B: pp2048 817 -> 1180 (+44 %), server 93K 598 -> 734; logits bit-idênticos.
   https://github.com/Piggidragon/llama.cpp/pull/17 (empilhado no #16). Literatura: ISO arXiv 2409.11155, TokenWeave 2505.11329.
2. BIOS: "PCIe Bandwidth Bifurcation Configuration" (hoje Auto) divide o PCIEX16(G5) em X8/X8 -> GPU1 sai do chipset x4.
   Precisa riser bifurcador. Evidência: dump do IFR da BIOS (privado, não incluído).
   DECISÃO DE HARDWARE DO USUÁRIO.
3. MTP no prefill: TheTom #147 (3090, 196K) MTP2 1079 -> 1478 (sem MTP 1717) fatiando hidden states e pulando a cabeça/LM
   head no prompt-sync. Tail ingest (rdna-boosts #143/#206): rascunho só ingere os últimos N tokens, +10 % com tensor,
   aceitação cai (0,821 -> 0,715). --spec-draft-device: +8 % em layer.
   https://github.com/TheTom/llama-cpp-turboquant/issues/147 https://github.com/stew675/llama-cpp-rdna-boosts/pull/143
4. Máscara KQ derivada no kernel FA (rdna-boosts, HIP): +1,7 % a 98K, byte-idêntico. ik_llama PR 2924 (preenchimento
   multi-thread) +3,7 % a 128K. Nenhum PR upstream.
5. ik_llama.cpp -sm graph: suporta QWEN35 + MTP; 2x3090 GLM-4.5-Air PP +13 % (ctx 0) / +60 % (28K) vs layer.
   Avisos: precisa P2P direto (aqui a leitura P2P é quebrada), saída corrompida relatada com CUDA graphs.
6. -ub/-b: com overlap -ub 256 melhor; layer+MTP: -ub 512 -b 16384 recomendado; -b 2048 -ub 256 cortou penalidade MTP.
7. All-reduce abaixo de Q8 (FP4/FP5): TTFT até 2x na literatura, não é perda zero.
8-12. Inviáveis/descartados: context parallel (modelo inteiro por GPU), TP+PP híbrido (upstream not planned),
   vLLM TP2 (não cabe 675K em 32 GB), ExLlamaV3 (sem dados), NVFP4 (PPL +2,8 %, arquivo maior).
Arquitetura: 64 camadas = 16 x (3 Gated DeltaNet + 1 atenção), 4 KV heads dim 256, hidden 5120.
