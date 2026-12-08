# Patch v5: Q8 com outliers em BF16 + medida do fio FP32 (2026-12-02)

Implementação: GGML_CUDA_AR_Q8_OUTLIERS=k (0..4, bloco <= 256). Em cada bloco de 32, os k maiores |x| vão em BF16 +
índice uint8, o resto em int8 com a escala tirada dos valores restantes. Fio: 1,22 B/valor (k=1) contra 1,125 (Q8) e 2 (BF16).
FP32: GGML_CUDA_AR_BF16_THRESHOLD=0 (fio de 4 B/valor, mesmo binário).

## KL contra o layer (run_kl_q8o.sh, mesmas bases de longctx/kl)
| Fio | KLD 32K | Mesmo top 32K | KLD 128K | Mesmo top 128K |
|---|---|---|---|---|
| FP32 | 0,002570 ± 0,000053 | 98,599% | 0,003299 ± 0,000043 | 98,393% |
| BF16 (v3) | 0,002600 ± 0,000050 | 98,495% | 0,003263 ± 0,000042 | 98,332% |
| Q8/32 + 1 outlier | 0,002595 ± 0,000053 | 98,511% | 0,003372 ± 0,000046 | 98,238% |
| Q8/32 + 2 outliers | 0,002618 ± 0,000048 | 98,544% | não medido | |
| Q8/32 (v4) | 0,002980 ± 0,000060 | 98,501% | 0,003810 ± 0,000055 | 98,187% |
PPL/base em todos entre 0,9999 e 1,0006 (dentro do erro).
Conclusões:
- FP32 e BF16 dão a mesma KLD dentro do erro: o fio BF16 não contribui para a divergência tensor x layer.
  Os ~0,0026 (32K) / ~0,0033 (128K) vêm do cálculo dividido (ordem de soma e kernels com formas diferentes), não do fio.
- 1 outlier por bloco tira toda a perda do Q8 a 32K e 80% dela a 128K (+0,00011 sobre BF16, contra +0,00055 do Q8 puro).

## Velocidade, mesma sessão (tok/s; tensor na melhor ub de cada linha)
| Teste | Layer | Q8 puro | Q8 + 1 outlier |
|---|---|---|---|
| pp512, contexto 0 | 2598 | 3135 | 3014 (+16%) |
| pp512, contexto 32K | 1903 | 2469 | 2395 (+26%) |
| pp4096, contexto 0 | 3641 | 3223 | 3098 (-15%) |
| pp4096, contexto 32K | 2724 | 2602 | 2522 (-7%) |
| tg128, contexto 0 / 32K | 63,8 / 54,2 | 88,7 / 79,8 | 88,7 / 79,7 |
Outlier custa cerca de 4% de prefill frente ao Q8 puro.
Uso: ... GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1. Patch: ../p2p_ar_v5_q8_outliers.diff.
