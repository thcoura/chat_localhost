# Vault

Records of the work behind the two servers. Nothing here is needed to install or run them. The records are in
Portuguese and are kept as they were written.

| Folder | What it is |
|---|---|
| `qwen4/` | Qwen4 work: `RESULTADOS_QWEN4.md` (the results log, one section per change), measurement scripts, results, profiler summaries, the multi-agent plan and reports in `opt/multislot/` |
| `p2p_dual_rtx5080/` | P2P investigation and the Qwen 3.8 work: `README.md` (index and conclusions), `RELATORIO_P2P.md`, `RETOMADA_2026-12-04.md` (state and numbers of v14), `REAVALIACAO_2026-12-03.md`, CUDA tests, driver configuration and reload scripts in `config/`, llama.cpp patches v3 to v10 in `llama_p2p_ar/patches/` |
| `production/` | the two production scripts as they run on the original machine, with their full headers: `serve_qwen4_exp.sh` (Qwen4 m88) and `serve_qwen38_exp.sh` (Qwen 3.8 v14). `servers/*/serve.sh` carry the same switches and arguments |
| `old_scripts/` | earlier server scripts and tools: layer-split profiles of Qwen 3.8, the AWQ server, the multi-agent and tensor test scripts of Qwen4, the profile selector and agent launcher, the older managers and chat GUI |
| `tests/` | early tests of parallel slots, context overflow and a synthetic needle |

Paths in the records use `$MODELS_DIR` for the original model folder and `$TOOLS_DIR` for power and cooling tools
that are not included. Files that held material of the private test context (prompts, question sets, answer keys,
needle values) are not in this repository. Test context files, model weights, binaries, profiler traces and slot
files are not included either.
