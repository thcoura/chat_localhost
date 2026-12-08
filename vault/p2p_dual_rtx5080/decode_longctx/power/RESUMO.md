# Custo de energia local (2026-12-03), Qwen3.8-27B UD-Q3_K_XL, ctx 675840, np4 kv-unified
Medição: sampler.py 2 Hz (NVML por GPU, RAPL pacote CPU via sudo, PSU HX1500i "power total" = DC). Tomada = DC/0,92 (suposição
80+ Platinum, 115 V, ~43 % carga). R$ 1,16297843/kWh, US$ = R$ 5,67. Bordas de 2 s cortadas; IC 95 % por blocos de 10 s.
Análise completa: ANALISE_*.txt. Só energia (sem depreciação de hardware).
Idle sem servidor 242 W DC (GPU 63+56, CPU 59). Idle com servidor 227-246 W.
| fase | config | tok/s | W DC | US$/M tok | R$/M tok | marginal R$/M (sem idle) |
|---|---|---|---|---|---|---|
| prefill 121K | layer | 2429 | 755 | 0,019 | 0,109 | 0,074 |
| prefill 121K | tensor+lanes | 2712 | 873 | 0,020 | 0,113 | 0,082 |
| prefill 121K | tensor+MTP3+lanes | 2272 | 776 | 0,021 | 0,120 | 0,082 |
| prefill 637K | layer | 916 | 770 | 0,052 | 0,295 | 0,202 |
| prefill 637K | tensor+MTP3+lanes | 878 | 827 | 0,058 | 0,331 | 0,234 |
| geração 121K (3 rep) | layer | 45,9 | 510 | 0,687 ± 0,003 | 3,90 | 2,05 |
| geração 121K (3 rep) | tensor+lanes | 68,1 | 633 | 0,575 ± 0,012 | 3,26 | 2,01 |
| geração 121K (3 rep) | tensor+MTP3+lanes | 146,5 (*) | 615 | 0,260 ± 0,015 | 1,47 | 0,89 |
(*) ignore_eos com texto repetitivo infla a aceitação do MTP; em texto real 117 tok/s (matriz) -> ~US$ 0,33/M.
