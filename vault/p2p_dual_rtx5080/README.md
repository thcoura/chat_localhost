# P2P entre as duas RTX 5080 e o efeito no llama.cpp

Investigação feita em 2026-12-01. Esta pasta guarda tudo: configuração aplicada no sistema, testes
CUDA (fonte, binário e log), experimentos com o llama.cpp e o relatório completo.

- **RETOMAR DAQUI (2026-12-04 02h, testes pausados, v10, pendências): `RETOMADA_2026-12-04.md`**
- **Reavaliação consolidada (2026-12-03 23h, v8, hipóteses revistas, pesquisa web, plano): `REAVALIACAO_2026-12-03.md`**
- Estado anterior (2026-12-03, v7): `RETOMADA_2026-12-03.md`
- Relatório detalhado, com todas as tabelas: `RELATORIO_P2P.md`
- Testes CUDA de baixo nível: `cuda_tests/README.md`
- Experimentos com o llama.cpp: `llama_ab/README.md`

## Glossário

- **P2P (peer-to-peer):** uma GPU lê ou escreve direto na memória da outra pelo PCIe, sem passar pela RAM do host.
- **Copy engine:** unidade de cópia da GPU. É o que `cudaMemcpy*` usa.
- **Peer load / peer store:** um kernel lendo / escrevendo num endereço que fica na outra GPU.
- **UVM (Unified Virtual Memory):** memória com um ponteiro só, válido na CPU e nas duas GPUs (`cudaMallocManaged`).
  O driver decide onde cada página mora e a move (migra) quando outra GPU acessa.
- **All-reduce:** cada GPU tem um vetor, no fim as duas têm a soma. O modo tensor do llama.cpp faz 2 por camada.
- **Split por camadas (`-sm layer`):** metade das camadas em cada GPU. As GPUs trabalham em sequência.
- **Split por tensor (`-sm tensor`):** cada camada dividida entre as duas GPUs. Trabalham juntas e somam o resultado (all-reduce).
- **tok/s:** tokens por segundo. pp = processamento do prompt (prefill). tg = geração.

## Máquina

Z790-P, i9-14900K, 2x RTX 5080 (GB203), driver open 620.70.10, CUDA 13.5, kernel 7.0.0-44, llama.cpp 6d8a888,
modelo Qwen3.8-27B UD-Q3_K_XL (GGUF). GPU0 no slot da CPU (PCIe 5.0 x16). GPU1 no slot do chipset (PCIe 4.0 x4).
IOMMU (VT-d) desligado na BIOS. Resizable BAR ativo.

## Conclusões

1. **P2P ligado com o projeto rtx-p2p (chaves de registro, sem patch no driver).** No driver 620 são precisas 5 chaves
   (`ForceP2P=0x11` inclusa). Com só as 2 do README do projeto o P2P continua bloqueado.
2. **Escrita P2P funciona, leitura P2P não.** Copy engine e peer store: 0 erros em mais de 5 TB verificados, nos dois sentidos.
   Peer load: todo valor lido vem `0xffffffff`, sem erro. Causa: a plataforma Intel de desktop não encaminha leitura
   entre a porta da CPU e a do chipset. É hardware, nenhum driver muda.
3. **Leitura pode ser emulada por escrita.** Duas formas medidas, as duas corretas:
   UVM (o driver migra a página, ~30 a 42 us por fault) e `remoteget` (pedido + resposta por escrita, 3,5 us por pedido pequeno).
4. **Perigo da UVM com P2P forçado.** Com o padrão do driver, página disputada pelas duas GPUs passa a ser mapeada
   remotamente e a leitura volta `0xffffffff` sem erro. Corrigido com `uvm_perf_thrashing_enable=0` (já persistente).
5. **O P2P não muda nada no llama.cpp.** Driver P2P x driver padrão: diferença abaixo de 0,2% em todos os modos,
   saída byte a byte idêntica. O llama.cpp não faz leitura P2P e o all-reduce dele passa pela RAM do host de propósito.
6. **O que muda o llama.cpp é o modo de split.** Tensor x camadas: geração +25 a 48%, prompt frio até 2x mais lento.
   No servidor real (660K, 4 agentes): 1 agente 60,4 -> 82,5 tok/s, 4 agentes 184 -> 230 tok/s, prompt frio de 23K 7,5 -> 15,4 s.
   Os dois modos cabem a 660K. Perplexidade igual.
7. **Teto de um patch de all-reduce P2P no llama.cpp:** o all-reduce ocupa 13,8% do tempo de cada token no modo tensor (`nsys`).

## O que foi alterado no sistema

| Item | Estado | Como reverter |
|---|---|---|
| `/etc/modprobe.d/nvidia-p2p.conf` (cópia em `config/nvidia-p2p.conf`) | 5 chaves P2P no `nvidia` + `uvm_perf_thrashing_enable=0` no `nvidia_uvm` | `config/switch_driver.sh stock`, ou apagar o arquivo e reiniciar |
| BIOS | VT-d desligado (feito pelo usuário) | BIOS |

Nada mais foi alterado. Os testes de `llama_ab/` não mudaram arquivos do llama.cpp nem dos scripts do servidor.
O servidor do modelo ficou parado, como estava antes.

## Mapa da pasta

| Caminho | O que é |
|---|---|
| `RELATORIO_P2P.md` | Relatório completo: topologia, variantes de chave, medições, diagnóstico, UVM, llama.cpp |
| `config/nvidia-p2p.conf` | A configuração em uso (idêntica ao arquivo em `/etc/modprobe.d/`) |
| `config/nvidia-p2p.conf.v2_readwrite_only` | Versão anterior, sem a linha do `nvidia_uvm` (histórico) |
| `config/reload.sh` | Recarrega o driver NVIDIA. Recusa se outro processo usa a GPU. Religa `nvidia-persistenced`, perfil de GPU do `pnow` e guard de cooling |
| `config/switch_driver.sh stock\|p2p` | Troca entre driver padrão e P2P, recarrega e confere o estado |
| `external/rtx-p2p/` | Clone do projeto rtx-p2p (commit 87cd6c5), como baixado |
| `cuda_tests/` | Testes CUDA de P2P, UVM e all-reduce, com fonte, binário e log. Ver `cuda_tests/README.md` |
| `llama_ab/` | Experimentos A/B com o llama.cpp. Ver `llama_ab/README.md` |
| `early_checks/` | Primeira checagem rápida do llama.cpp (P2P via `GGML_CUDA_P2P`), antes do experimento controlado |

## Erros de medição encontrados e corrigidos no caminho

Registrados para quem for reler os logs:

- `cuda_tests/uvmlat_0to1_INVALID_no_dependency.log`: 1a versão do teste de UVM media 0,03 us para tudo. O timer era
  lido antes de a leitura terminar. Corrigido gravando o valor lido em shared memory antes do timer (SASS conferido).
- `cuda_tests/arbench.cu`: a 1a versão travava. Esperava o flag da outra GPU por igualdade, e a outra GPU podia já
  ter avançado uma rodada. Corrigido para "flag >= rodada" e com timeout de 5 s em toda espera.
- `llama_ab/B1_p2p/bench_T_*.json`: o log do NCCL saiu misturado no JSON. O `analyze.py` separa. Os blocos seguintes
  mandam o log do NCCL para arquivo próprio (`run_block_v2.sh`).
- Bloco B1 rodou com o `btop` aberto. B3 repetiu sem ele e deu o mesmo resultado.
- As primeiras recargas do driver apagaram o overclock do `pnow`. Os números do `p2pBandwidthLatencyTest` do início
  foram tirados sem ele. Desde então `config/reload.sh` reaplica o perfil.

## Ainda não medido

- Qualidade do modo tensor em contexto longo (a perplexidade foi medida com 1.024 tokens).
- Variação do teste do servidor real (1 rodada por modo).
- Um all-reduce por escrita P2P dentro do llama.cpp (só existe o teto de 13,8% e o microbenchmark `arbench`).
