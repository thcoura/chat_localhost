# chat_localhost

Two local LLM servers for a PC with two RTX 5080 16 GB cards, each on its own optimised llama.cpp build:
Qwen4-35B-A3B with 1M tokens of context and Qwen3.8-27B with 675K tokens of context. Both serve an
OpenAI-compatible API on port 8080. Only one runs at a time, because each uses both cards.

## Install

```bash
git clone <repository URL> chat_localhost
cd chat_localhost
./install.sh
```

`install.sh` installs the system packages, CUDA 13.5 and NCCL, prepares and builds both sources, and downloads
the models (44 GB) into `models/`. The NVIDIA driver and the P2P driver keys are separate stages:
`./install.sh --stage driver` and `./install.sh --stage p2p`. Details: [docs/INSTALL.md](docs/INSTALL.md).

## Run

```bash
tools/server.sh start qwen4      # Qwen4-35B-A3B, 4 slots, 1048576 tokens
tools/server.sh stop qwen4

tools/server.sh start qwen38     # Qwen3.8-27B, 4 slots, 675840 tokens
tools/server.sh stop qwen38

tools/server.sh status qwen4     # or qwen38
```

## Results: baseline against optimised

### Qwen4-35B-A3B UD-Q3_K_XL

Baseline: for one request, the layer-split production before the tensor-split work (q4 v23). For several agents,
the first multi-agent measurement of 2026-12-07 (binary t45), before the multi-agent work. Optimised: the
production script of today (m88, clock profile on). GPU columns: utilisation and watts of GPU0 / GPU1.

| Context | Agents | Measure | Baseline | GPU baseline | Optimised | GPU optimised |
|---|---|---|---|---|---|---|
| 977K | 1 | prefill | 3925 tok/s | below 250 W, alternating | 9071 tok/s | not logged |
| 977K | 1 | generation, temperature 0 | 228 tok/s | not logged | 274.4 tok/s, same output hash as t18 and m75 | not logged |
| ~977K summed | 4 | generation, all at full context | 395.3 / 404.5 tok/s | 67-73 % 176-179 W / 67-75 % 159-164 W | 635.9 tok/s | 90 % 214 W / 95 % 194 W |
| ~977K summed | 3 | generation, all at full context | no baseline in the log | | 499.9 tok/s | not logged |
| ~977K summed | 4 | aggregate prefill, 4 arriving together | 6741 / 6721 tok/s | 79 % 270 W / 87 % 252 W | 8446 tok/s | 96 % 325 W / 98 % 309 W |
| 3 x ~240K + 227K prompt | 4 | generation of an agent while another prefills | 5.8 tok/s | 88 % 266 W / 74 % 245 W | 26.53 tok/s | 94 % 320 W / 99 % 302 W |
| 3 x ~240K + 227K prompt | 4 | prefill of the agent that arrives | 6022 tok/s | (same row) | 7043 tok/s | (same row) |
| AIME queue, reasoning budget | 4 | generation per slot | 128.8 tok/s (m75) | 66 % 163 W / 69 % 151 W | 155.8 tok/s | 76 % 186 W / 75 % 170 W |

Sources, all in `vault/qwen4/RESULTADOS_QWEN4.md`: row 1 and 2 baseline "Promoção do t18 para a produção
(2026-12-07 15:40)". Rows 3 and 5 baseline "Vários agentes com contexto cheio: primeira medição (2026-12-07
21:45-22:36)". Rows 6 and 7 baseline "Etapa B: escalonamento entre prefill e geração (2026-12-08 00:17-01:30)", base
t51. Optimised rows 1, 2 and 8 "Promoção do m88 para a produção (2026-12-08 16:20)". Optimised rows 3 and 4 "Modo
lento intermitente ... corrigida com --lazy-mode off (2026-12-08 18:47-19:42)". Optimised row 5 the same section
for the tok/s and "Servidor de produção no ar e fechamento da sessão (2026-12-08 19:44)" for the GPU figures.
Optimised rows 6 and 7 "CORREÇÃO: geração com 4 agentes na produção é 573,6 tok/s ... (2026-12-08 17:13-18:05)".
The AIME baseline is the previous production (m75), the first multi-agent run had no AIME queue.

### Qwen3.8-27B UD-Q3_K_XL

Baseline: llama.cpp split by layers. At 637K it is the previous production profile (upstream binary, `-sm layer`,
4 slots). At 121K and 307K it is the layer split of the patched binary measured in the same session. Optimised:
the production configuration v14. Per-card GPU utilisation and watts were not logged for these runs. The energy
row is the whole system, measured at the PSU output.

| Context | Agents | Measure | Baseline | Optimised |
|---|---|---|---|---|
| 637,803 tokens | 1 | cold prefill | 898 tok/s | 1185 tok/s (v14) |
| 637,803 tokens | 1 | generation | 7.9 tok/s | 86.1 tok/s average (v14) |
| 637,803 tokens | 1 | energy, prefill / generation | 0.861 / 57.8 J/token | 0.612 / 6.04 J/token (v14) |
| 121K / 307K | 1 | cold prefill | 2502 / 1311 tok/s | 2861 / 1571 tok/s (v13, same prefill path as v14) |
| 121K / 307K | 1 | generation | 44.5 / 32.5 tok/s | 117 / 106-122 tok/s (v10, same session as the baseline) |
| 4 x 121K | 4 | round of 5K-token turns | 16.5-18.1 s (layer, same cache options), 19-84 s (layer, defaults) | 12 s (v14) |

Sources, all in `vault/p2p_dual_rtx5080/RETOMADA_2026-12-04.md`: rows 1 to 3 "QA de estresse 637K (2026-12-04
09:49-10:43) e energia" for the baseline and "Rodada final de validação (2026-12-04 16:15-16:50)" for v14. Rows 4
and 5 "QA v10 incremental (2026-12-04 09:12-09:49)" for the baseline and v10, and "MTP no prefill (2026-12-04
15:00-15:25)" for v13. Row 6 "Serviço com vários agentes (2026-12-04 14:00-14:45)" for the baseline and "Janelas do
rascunho e slots ociosos (2026-12-04 15:35-16:25)" for v14.

## More

Install stages, driver and hardware: [docs/INSTALL.md](docs/INSTALL.md). Each server: [servers/qwen4/README.md](servers/qwen4/README.md),
[servers/qwen38/README.md](servers/qwen38/README.md). Measurement records: [vault/README.md](vault/README.md).
