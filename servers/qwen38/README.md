# Qwen 3.8 server

Qwen3.8-27B UD-Q3_K_XL (GGUF, 13.1 GB) on two RTX 5080 cards with tensor split and the P2P Q8 all-reduce, MTP
draft of 3 tokens, FlashAttention with fused KV dequant and positional mask, overlap between ubatches, 4 slots
sharing 675840 tokens of KV q4_0, YaRN. Production configuration v14 (2026-12-04 16:25).

## Files

| File | What it is |
|---|---|
| `serve.sh` | the production configuration, paths relative to the repository. `CTX`, `PORT`, `HOST`, `MODEL` can be overridden |
| `build.sh` | CMake build. Output in `bin/` |
| `patches/qwen38_v14.diff` | all source changes of v14 against the upstream base, one patch (32 files) |
| `SOURCE.lock` | base commit, patch sha256 and the expected git tree, checked by `tools/verify_sources.sh qwen38` |
| `qwen38_template.jinja` | chat template used by the server (the original is in `vault/old_scripts/qwen38_template_orig.jinja`) |
| `llama.cpp/` | made by `./install.sh --stage sources`, not tracked |

## Source

Base: upstream llama.cpp commit `6d8a8886fa44a4a404c58ace93052ea680193981` (2026-11-27,
https://github.com/ggml-org/llama.cpp), plus `patches/qwen38_v14.diff`. The patch is the full difference between
that commit and the working tree that built the production binaries `bin_v14`, including one new FlashAttention
template instance (`fattn-mma-f16-instance-f16-f16-ncols1_64-ncols2_2.cu`). The sources stage fetches the base
commit with git, checks its tree (`ea37bc18`), applies the patch and checks the result: git tree
`ec4a620ec6e1965a09a92336268aa60c44f738e5`, 4818 files, equal file by file to the fork working tree.

The steps from v3 to v14 are in `vault/p2p_dual_rtx5080/RETOMADA_2026-12-04.md` and the intermediate patches in
`vault/p2p_dual_rtx5080/llama_p2p_ar/patches/`.

## Build

```bash
./install.sh --stage sources,build --only qwen38
```

## Run

```bash
tools/server.sh start qwen38    # waits for /health, log in run/qwen38.log
tools/server.sh stop qwen38
servers/qwen38/serve.sh         # in the foreground, Ctrl+C stops it
```

Without the P2P driver keys it falls back to an all-reduce through host memory (see docs/INSTALL.md).

## Measured numbers

All from `vault/p2p_dual_rtx5080/RETOMADA_2026-12-04.md`.

| Case | Result | Log section |
|---|---|---|
| cold prefill of 637,803 tokens | 1185 tok/s, 0.612 J/token (whole system) | Rodada final de validação (2026-12-04 16:15-16:50) |
| generation at ~637K | 86.1 tok/s average, 6.04 J/token, MTP acceptance 0.63 | same section |
| stress QA at ~637K, 25 questions | 25 of 25 without error, 24 correct, 1 partial, 0 invented facts | same section |
| save / restore of a 637K slot | 3.5 s (12.5 GB) / 9.8 s | same section |
| cold prefill 121K / 307K | 2861 / 1571 tok/s (v13, same prefill path as v14) | MTP no prefill (2026-12-04 15:00-15:25) |
| 4 agents at 121K, round of 5K-token turns | 12 s | Janelas do rascunho e slots ociosos (2026-12-04 15:35-16:25) |

Per-card GPU utilisation and watts were not logged for v14. Baselines and the comparison: top-level README.md.
