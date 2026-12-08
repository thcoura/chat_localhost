# Patch v4: all-reduce com fio Q8 por bloco (2026-12-02)

Implementação (allreduce.cu): GGML_CUDA_AR_Q8_BLOCK=qb (múltiplo de 32). Cada GPU quantiza a sua soma parcial em
blocos de qb valores: qb int8 + 1 escala F32 (amax/127). Quem recebe soma dequant(próprio) + dequant(peer), as duas
GPUs fazem a mesma conta e as réplicas ficam idênticas. Vale para toda redução do caminho de cópia (>= 1 MB, prefill).
A geração (1 token, 10 KB) continua no caminho em kernel com BF16. Bytes no fio: 1,125 B/valor (qb=32) contra 2 B (BF16).
Pesquisa prévia (resposta ao usuário): SCIN 2603.28239 int8 bloco 64 +0,05% PPL; Flash Communication 2412.04964 int8 g128
-0 a -0,23 ponto; Hansen-Palmus 2411.09510; Dong 2411.07942; ai-muninn (2x2080 Ti, mesmo modelo, layer 11% melhor no prefill).

## Qualidade: KL contra o layer (protocolo longctx/run_kl.sh, mesmas bases, run_kl_q8.sh, kl_progress.txt)
| Config | Contexto | PPL/base | KLD média | KLD máx | Mesmo top |
|---|---|---|---|---|---|
| tensor BF16 (v3, controle) | 32K | 1,000263 ± 0,000523 | 0,002600 | 0,634 | 98,495% |
| tensor Q8 bloco 32 | 32K | 1,000402 ± 0,000568 | 0,002980 | 0,921 | 98,501% |
| tensor Q8 bloco 128 | 32K | 1,000428 ± 0,000608 | 0,003302 | 0,609 | 98,364% |
| tensor BF16 (v3, controle) | 128K | 1,000090 ± 0,000386 | 0,003263 | 0,982 | 98,332% |
| tensor Q8 bloco 32 | 128K | 1,000115 ± 0,000405 | 0,003810 | 1,395 | 98,187% |
Controle v3 idêntico, dígito a dígito, ao T_int de longctx (o patch v3 não muda contas).
Q8/32 soma +0,0004 (32K) e +0,0005 (128K) de KLD à divergência que o tensor BF16 já tem contra o layer (+15 a 17%).
PPL sem mudança mensurável (razão dentro do erro). Concordância de top-1: igual a 32K, -0,14 ponto a 128K.
PPL c1024 (ppl_corpus): BF16 3,4864, Q8/32 3,4947, Q8/128 3,4934 (layer na mesma métrica: 3,4927).

## Velocidade, mesma sessão (tok/s, llama-bench; layer = binário original, perfil do servidor)
pp4096, -b 4096, r=3:
| Config | ub512 | ub1024 | ub2048 |
|---|---|---|---|
| layer | 3644 | 3513 | 3141 |
| tensor v3 (BF16) | 2312 | 2359 | 2480 |
| tensor Q8/32 | 2916 | 3040 | 3225 |
| tensor Q8/128 | 2995 | 3132 | 3332 |
pp512 / tg128, r=5:
| Config | pp512 d0 | tg128 d0 | pp512 d32K | tg128 d32K |
|---|---|---|---|---|
| layer | 2606 | 63,8 | 1902 | 54,2 |
| tensor v3 (BF16) | 2435 | 88,7 | 2031 | 79,8 |
| tensor Q8/32 | 3128 | 88,7 | 2478 | 79,7 |

Deriva da sessão: a geração do tensor caiu cerca de 3% em relação às rodadas anteriores em todos os binários, inclusive
o original sem patch (orig_int 89,42 antes, 86,87 agora; P2P=7 92,66 antes, 88,66 agora). O layer não mudou (63,8).
Causa não identificada (GPU a 61 °C e 3127 MHz contra 41 °C e 3142 MHz antes). Por isso as comparações acima são todas
da mesma sessão.
Uso: GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32
Binário: llama_p2p_ar/src/build/bin (não o $LLAMA_UPSTREAM_DIR). Patch: ../p2p_ar_v4_q8.diff.
Observação: primeira execução após a recompilação teve prefill de 404 tok/s (outlong_q0.err), repetida deu 2170. Execução fria descartada.
