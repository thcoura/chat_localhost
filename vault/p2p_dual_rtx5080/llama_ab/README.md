# llama.cpp: -sm tensor x -sm layer, driver padrão x driver P2P

Pergunta: o P2P ou o modo de split muda a velocidade do Qwen3.8-27B nesta máquina?

## Desenho

- **Blocos de bancada:** B1 (driver P2P, `btop` aberto) -> B2 (driver padrão) -> B3 (driver P2P, sem `btop`).
  B3 repete B1 para medir reprodutibilidade.
- **Configs em cada bloco:**
  - `L`: split por camadas com as flags exatas do servidor (`-ts 33/31` e `-ot` do `serve_qwen38.sh`)
  - `T_nccl`: split por tensor, all-reduce NCCL (padrão no Linux)
  - `T_int`: split por tensor, all-reduce interno (`GGML_CUDA_ALLREDUCE=internal`)
  - `L_again`: `L` de novo no fim, para detectar deriva térmica
- **Medidas:** `llama-bench` pp512 e tg128, contexto 0 e 32768, 5 repetições, KV q4_0, flash attention.
- **Correção:** completion determinística (`--temp 0`, 96 tokens) comparada byte a byte, e perplexidade em corpus fixo.
- **Estado do sistema:** gravado antes e depois de cada bloco (`state_before.txt`, `state_after.txt`): driver,
  chaves de registro, parâmetro da UVM, clocks, temperatura, potência, processos na GPU, commit do llama.cpp.
- **Servidor real:** `S_server/` roda o perfil do servidor (np4, KV unificado, 660K) nos dois modos com o
  `bench_np.py` do agente anterior (`$MODELS_DIR/tests/bench_np.py`).

## Scripts

| Script | O que faz |
|---|---|
| `snapshot_state.sh <arquivo>` | Grava o estado do sistema que pode afetar a medição |
| `run_block.sh <bloco>` | Um bloco completo (4 benches + 3 completions). Versão usada no B1 |
| `run_block_v2.sh <bloco>` | Igual, mas manda o log do NCCL para `nccl_<config>.<pid>.log` em vez de misturar no JSON. Usada em B2 e B3 |
| `run_ppl.sh <bloco>` | Perplexidade de L, T_nccl e T_int em `ppl_corpus.txt` (40 x 1024 tokens) |
| `run_chain.sh` | Troca para driver padrão, roda B2, troca para P2P, roda B3. Para se a troca falhar |
| `run_server_ab.sh` | Sobe o servidor real em modo layer e tensor, roda `bench_np.py` em cada, para o servidor |
| `analyze.py [blocos]` | Tabela de todos os resultados (média, desvio, CV), razão contra L e comparação entre blocos |
| `../config/switch_driver.sh stock\|p2p` | Troca o driver, usado por `run_chain.sh` |

Reproduzir tudo (GPUs livres, servidor parado, `btop` fechado):

    ./run_block_v2.sh B4_p2p && ./run_ppl.sh B4_p2p     # driver atual
    ./run_chain.sh                                      # padrão e P2P (reescreve B2_stock e B3_p2p)
    ./run_server_ab.sh
    python3 analyze.py

## Dados

| Caminho | Conteúdo |
|---|---|
| `B1_p2p/`, `B2_stock/`, `B3_p2p/` | `bench_<config>.json` (llama-bench, 5 amostras cada), `out_<config>.txt` (saída determinística), `ppl_<config>.*` (perplexidade), `arbench*.txt`, `progress.txt` (linha do tempo), `state_*.txt`, logs `.err` |
| `analysis_all.txt` | Saída do `analyze.py` com os 3 blocos |
| `nsys/` | Perfil `nsys` da geração em T_int (`T_int_decode.nsys-rep`, abrir com `nsys-ui`), resumo por kernel em `kern_cuda_gpu_kern_sum.csv` |
| `S_server/` | Servidor real: `bench_np_S_layer.txt`, `bench_np_S_tensor.txt`, logs do servidor, estado antes e depois |
| `ppl_corpus.txt` | Corpus da perplexidade: docs do llama.cpp concatenados (lista em `ppl_corpus_files.txt`, sha256 em `ppl_corpus.sha256`, 156.225 tokens) |
| `feas_tensor_nccl_p2p.log` | Rodada curta de viabilidade do modo tensor, com o log do NCCL mostrando o transporte `SHM/direct` |
| `chain.log`, `chain_aborted_btop.log` | Trocas de driver. A 1a tentativa abortou porque o `btop` segurava a GPU |

## Resultados (tok/s, média de 5)

| Config | pp512 d=0 | pp512 d=32K | tg128 d=0 | tg128 d=32K |
|---|---|---|---|---|
| L | 2.613 | 1.909 | 63,9 | 54,3 |
| T_nccl | 1.881 | 1.628 | 78,1 | 72,8 |
| T_int | 1.749 | 1.531 | 89,8 | 80,6 |

Iguais em B1, B2 e B3 dentro de 0,2%. Perplexidade: L 3,4927 +/- 0,0515, T_nccl 3,4869, T_int 3,4864.

Servidor real (1 rodada por modo):

| Medida | layer | tensor |
|---|---|---|
| 1 agente | 60,4 tok/s | 82,5 tok/s |
| 4 agentes, agregado | 184,4 tok/s | 230,1 tok/s |
| Prompt frio 23K | 7,5 a 7,9 s | 15,0 a 15,4 s |
| Slot de 200K | 105 s | 163 s |

`nsys` (T_int): 128 all-reduces por token por GPU, mediana 10,7 us, 13,8% do tempo do token.
