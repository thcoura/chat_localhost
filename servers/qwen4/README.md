# Qwen4 server

Qwen4-35B-A3B UD-Q3_K_XL (GGUF, two shards, 30.9 GB) on two RTX 5080 cards with tensor split, 4 slots sharing
1048576 tokens of KV q4_0, MTP draft of 1 token with rejection sampling, `-ub 512`. Production configuration of
2026-12-08 (binary m88, `--lazy-mode off`).

## Files

| File | What it is |
|---|---|
| `serve.sh` | the production configuration, paths relative to the repository. `CTX`, `PORT`, `HOST`, `MODEL`, `QCPU` can be overridden |
| `build.sh` | CMake build plus the MMQ variant `ur` used by the production binary. Output in `bin/` |
| `llama.cpp/` | complete source of the fork, ready to compile |
| `SOURCE.lock` | base, fork commit and the digest checked by `tools/verify_sources.sh qwen4` |

## Source

`llama.cpp/` is the working tree of fork commit `7c6bb9d11d62c5d352c177d5485f3e0c4a04d626`, which is 104 commits on
top of upstream llama.cpp tag `v1.1.1` (commit `1579b02545274244eb159d204218d8dfab37baf0`,
https://github.com/ggml-org/llama.cpp). It is vendored in full, so the build needs no network. Left out: the 19
GGUF vocabularies of the tokenizer tests in `models/` (77 MB, not used by the build). `tools/verify_sources.sh qwen4`
compares the file list with blob hashes and modes against the fork (4895 files, digest in `SOURCE.lock`).

The fork commits, one per switch, and their measurements are in `vault/qwen4/RESULTADOS_QWEN4.md`. The diff against
`v1.1.1` is also kept as `vault/p2p_dual_rtx5080/llama_p2p_ar/patches/p2p_ar_full.diff`.

## Build

```bash
servers/qwen4/build.sh            # or ./install.sh --stage build --only qwen4
```

The production binary uses a variant of `libggml-cuda`: the Q8_0 instance of the MMQ kernels
(`template-instances/mmq-instance-q8_0.cu`) compiled with `-DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1`. `build.sh` builds
the normal library, compiles that one file again with the extra flag, links the library again and puts it in `bin/`.
The reason for the variant is in `vault/qwen4/WITNESS_mul_mat_q_Q8_0_sm120.md` and `RESULTADOS_QWEN4.md`.

## Run

```bash
tools/server.sh start qwen4     # waits for /health, log in run/qwen4.log
tools/server.sh stop qwen4
servers/qwen4/serve.sh          # in the foreground, Ctrl+C stops it
```

Load took 13 s in the smoke test (model in the page cache) and 63 s with a cold page cache. The server holds
14930 MiB on each card and up to 14.9 GiB of RAM. Without the P2P driver keys it falls back to an all-reduce through
host memory (see docs/INSTALL.md).

## Measured numbers

Production script, clock profile on, about 977K tokens of context summed over the agents.
GPU columns: utilisation and watts of GPU0 / GPU1.

| Case | Result | GPU0 / GPU1 | Log section in vault/qwen4/RESULTADOS_QWEN4.md |
|---|---|---|---|
| 4 agents generating, all at full context | 635.9 tok/s, step 11.94 ms | 90 % 214 W / 95 % 194 W | Modo lento intermitente ... `--lazy-mode off` (2026-12-08 18:47-19:42) |
| 3 agents generating | 499.9 tok/s | not logged | same section |
| 4 agents arriving together, aggregate prefill | 8446 tok/s | 96 % 325 W / 98 % 309 W | same section, GPU figures in Servidor de produção no ar (2026-12-08 19:44) |
| 3 agents generating while a 4th prefills a 227K prompt | 26.53 tok/s per generating agent, 7043 tok/s prefill | 94 % 320 W / 99 % 302 W | CORREÇÃO: geração com 4 agentes ... (2026-12-08 17:13-18:05) |
| one request at 977K | prefill 9071 tok/s, generation 274.4 tok/s, same output hash as t18 and m75 | not logged | Promoção do m88 para a produção (2026-12-08 16:20) |
| AIME, 4 agents with reasoning budget | 155.8 tok/s per slot, 166 of 180 | 76 % 186 W / 75 % 170 W | same section |

Baselines and the comparison: top-level README.md.

## Known issues

From the script header and the log: one crash with "illegal memory access" (Xid 13 on GPU0) on 2026-12-08 17:21
during the prefill of one late agent alone, cause not found, the identical rerun passed. Earlier rare crashes of
the `mul_mat_q` Q8_0 kernel with `-ub 512` and one GPU0 hang on 2026-12-06, causes not found. Details in
`vault/qwen4/opt/multislot/analysis20.md` and `vault/production/serve_qwen4_exp.sh`.
