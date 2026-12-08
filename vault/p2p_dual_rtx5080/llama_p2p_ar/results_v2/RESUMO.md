# Patch v3: cópia híbrida (assimetria) + sobreposição cópia/cálculo (2026-12-02)

## Diagnóstico da assimetria (cuda_tests/bidir.cu, logs bidir_*.log)
Taxa medida só na janela em que as duas transferências correm juntas (5 MiB por cópia):
| Par simultâneo | GPU0 para GPU1 | GPU1 para fora |
|---|---|---|
| ce01 + ce10 (peer copy nos dois sentidos) | 6,82 | 2,61 |
| sm01 + sm10 (kernel store) | 6,51 | 2,60 |
| ce01 + d2h1 (GPU1 escreve na RAM) | 6,82 | 1,99 |
| ce10 + h2d1 (desce como leitura DMA) | 6,50 (h2d1) | 6,50 |
| d2h1 + h2d1 (só host) | 6,50 | 6,50 |
Sozinhos: 6,8 GB/s em cada sentido. Conclusão: escritas postadas descendo para a GPU1 (vindas da GPU0)
derrubam as escritas que sobem da GPU1, qualquer motor (CE ou SM), qualquer destino (GPU0 ou RAM). Se o tráfego
que desce é completion de leitura (GPU1 lendo a RAM), os dois sentidos andam a 6,5. Menos blocos SM não
estrangulam (1 bloco já satura 6,5). É arbitragem do chipset/porta raiz, não driver nem clock.

## Correção: cópia híbrida (GGML_CUDA_AR_P2P bit 2, valor 7 = kernel P2P + híbrido)
GPU0: D2H para RAM pinned (x16, 27 GB/s). GPU1: lê com H2D (completions descendo) e empurra a sua parte por
peer copy (subindo). O link x4 passa a carregar 6,3 a 6,5 GB/s nos dois sentidos ao mesmo tempo.
Piso físico: 5,4 GB por sentido por 4096 tokens a 6,5 GB/s = 0,83 s.

## Sobreposição (GGML_META_AR_OVERLAP=K, ggml-backend-meta.cpp + start/finish em allreduce.cu)
O último nó de cada subgrafo (sempre um matmul, 127 por ubatch) é calculado em K pedaços de tokens. O
all-reduce do pedaço k corre enquanto o pedaço k+1 é calculado. Mínimo de 256 tokens por pedaço: com 128 o
matmul arredonda diferente (PPL 3,4929 contra 3,4864). Medido: 10% do tempo de cópia da GPU1 passa a ficar
sob cálculo (overlap_measure.py). Limite: só o matmul final sobrepõe, o resto do subgrafo depende do resultado.

## Corretude
- Completion 96 tokens: md5 1350dc0d em p3, p5, p7. Prompt de 2967 tokens + 64 gerados: md5 92c8683f em p3,
  p7, p7+ov2, p7+ov4.
- PPL c1024 x 40: final (p7 + ov4, mínimo 256) 3.4864 ± 0.05137, idêntico ao orig_int. c4096 ub2048: 2.7775 em p3 e p7+ov4.

## Velocidade (tok/s, -sm tensor)
pp4096, -b 4096:
| Config | ub512 | ub1024 | ub2048 |
|---|---|---|---|
| orig_int (sem P2P) | 1679 | 1704 | 1716 |
| p3 (patch v1) | 1878 | 1906 | 1911 |
| p7 híbrido | 2199 | 2255 | 2295 |
| p7 + ov2 | 2292 | 2369 | 2411 |
| p7 + ov4 (final) | 2275 | 2355 | 2438 |
| layer (referência) | 3636 | 3513 | 3133 |

llama-bench padrão, r=5 (final = p7 + ov4 + chunk 16 MiB):
| Config | pp512 d0 | tg128 d0 | pp512 d32K | tg128 d32K |
|---|---|---|---|---|
| orig_int | 1737 | 89,42 | 1519 | 80,31 |
| p3 (v1) | 1955 | 92,67 | 1681 | 82,98 |
| final v3 | 2401 ± 16 | 92,66 | 1997 ± 47 | 82,94 |
| layer (llama_ab) | 2613 | 63,85 | 1909 | 54,32 |

Variáveis: GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216
(GGML_CUDA_AR_STAGE_RANK=0: GPU cujo sentido de saída é o forte, aqui a GPU0 no slot da CPU).
Patch completo: ../p2p_ar_v3_hybrid_overlap.diff (sobre 6d8a888). Backups: ../allreduce.cu.v1_p2p_backup, ../allreduce.cu.v2_hybrid_backup.
