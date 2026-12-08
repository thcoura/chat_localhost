# Resultado do patch P2P no all-reduce interno (2026-12-02, 00:26-00:36)

Corretude: completion de 96 tokens idêntica byte a byte (md5 1350dc0d) em orig_int, patch_off, p1, p2, p3.
PPL 1024 x 40 chunks: orig_int 3.4864 ± 0.05137, patch_p3 3.4864 ± 0.05137 (idêntico).

llama-bench -sm tensor, r=5 (tok/s, média ± desvio):
| Config | pp512 d0 | tg128 d0 | pp512 d32K | tg128 d32K |
|---|---|---|---|---|
| orig_int | 1737.45 ± 3.60 | 89.42 ± 0.21 | 1519.39 ± 25.66 | 80.31 ± 0.35 |
| patch_off | 1737.53 | 89.40 | 1517.94 | 80.33 |
| patch_p1 (kernel P2P) | 1738.35 | 92.66 ± 0.16 (+3.6%) | 1518.97 | 82.95 ± 0.39 (+3.3%) |
| patch_p2 (cópia P2P) | 1955.15 ± 4.80 (+12.5%) | 89.50 | 1680.44 ± 31.32 (+10.6%) | 80.29 |
| patch_p3 (ambos) | 1954.70 (+12.5%) | 92.67 (+3.6%) | 1681.31 (+10.7%) | 82.98 (+3.3%) |

nsys decode: ggml_cuda_ar_kernel mediana 10.69 us (orig, llama_ab/nsys) para 6.94 us (p1), fração do tempo de GPU 13.4% para 9.7%.

Prefill pp4096, -b 4096 (tok/s):
| Config | ub512 | ub1024 | ub2048 |
|---|---|---|---|
| L | 3636 | 3513 | 3133 |
| T_nccl | 1804 | 1814 | 1825 |
| orig_int | 1679 | 1704 | 1716 |
| orig_int thr 256 KiB | 1678 | 1704 | 1714 |
| orig_int thr 4 MiB | 1686 | 1709 | 1712 |
| patch_p2 | 1881 | 1906 | 1911 |
| patch_p3 | 1882 | 1906 | 1911 |

Conclusões:
- P2P é ganho real e sem custo de corretude: decode +3.5%, prefill +11 a 13% no tensor.
- Ubatch e limiar de cópia não mudam o prefill do tensor (< 2%). Layer piora com ubatch maior.
- Prefill: layer continua 1.9x mais rápido que o melhor tensor (3636 vs 1911 em pp4096). O gargalo do tensor não é só o all-reduce.
