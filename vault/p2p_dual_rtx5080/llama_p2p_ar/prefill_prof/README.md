# Onde vai o tempo do prefill no tensor (2026-12-02)

Perfil nsys de llama-bench pp4096, -b 4096 -ub 512, r=1 (o tensor junta warmup + medição numa rajada, então os números do
tensor abaixo estão divididos por 2). Taxa sob nsys: L 3591 tok/s, tensor patch_p3 1877 tok/s (sem nsys 3636 / 1882).
Análise: analyze_prefill.py, saída bruta em analyze_out.txt. Link: GPU0 PCIe 5.0 x16 (CPU), GPU1 PCIe 4.0 x4 (chipset).

Por execução de 4096 tokens:
| | L GPU0 | L GPU1 | T GPU0 | T GPU1 |
|---|---|---|---|---|
| janela | 1059 ms | 1029 ms | 2252 ms | 2232 ms |
| kernels | 881 ms | 604 ms | 806 ms | 804 ms |
| cópia peer (all-reduce) | 0 | 0 | 782 ms, 5,4 GB, 6,9 GB/s | 1254 ms, 5,3 GB, 4,3 GB/s |
| ocioso | 172 ms | 415 ms | 664 ms | 162 ms |

Achados:
1. Computação igual: soma de kernels dos dois GPUs 1485 ms (L) vs 1610 ms (T). Matmul igual (1314 vs 1250).
   A diferença de ~125 ms é o gated delta net: o tensor usa gated_delta_net_cuda (152 ms por GPU), o layer usa
   gdn_single MMA (86 ms nos dois GPUs juntos).
2. O gargalo é o tráfego do all-reduce no link x4: 5,4 GB por GPU por execução (4096 tokens x 5120 x 2 B bf16 x 128
   all-reduces). GPU1 para GPU0 sai a 4,3 GB/s e leva 1,25 s, mais que todo o cálculo do GPU (0,8 s).
3. Cópia e cálculo não se sobrepõem: kernels + cópia = tempo ocupado (GPU0 1612+1565 = 3175 vs união 3175 ms em 2 execuções,
   GPU1 1608+2508 = 4116 vs 4140). Cada camada espera o all-reduce antes da próxima.
4. Layer manda só a ativação da fronteira: 4096 x 5120 x 4 B = 84 MB por execução.

Tetos estimados (não medidos):
- sobreposição perfeita de cópia e cálculo: limitado pela cópia de 1,25 s, cerca de 3300 tok/s, ainda abaixo do L (3636).
- wire em 8 bits (metade dos bytes) + sobreposição: cerca de 0,63 s de cópia, perto de 5000 tok/s, com risco de qualidade.
- ubatch e limiar de cópia não mexem nisso (medido, < 2%), porque o volume total de bytes não muda.
