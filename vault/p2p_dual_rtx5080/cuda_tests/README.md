# Testes CUDA de P2P, UVM e all-reduce

Cada teste tem o fonte (`.cu`), o binário já compilado e, quando houve uma rodada registrada, o log.
Todos verificam os dados, não só medem velocidade. Rodar com as GPUs livres (`nvidia-smi` sem processo).

Compilar qualquer um (CUDA 13.5, RTX 5080 = sm_120):

    /usr/local/cuda/bin/nvcc -O2 -arch=sm_120 <teste>.cu -o <teste>
    # p2pBandwidthLatencyTest precisa dos headers de Common/:
    /usr/local/cuda/bin/nvcc -O2 -arch=sm_120 -ICommon p2pBandwidthLatencyTest.cu -o p2p

## Testes

| Binário | Fonte | O que testa | Como rodar | Log registrado | Resultado |
|---|---|---|---|---|---|
| `p2p` | `p2pBandwidthLatencyTest.cu` + `Common/` | Banda e latência entre GPUs, com e sem P2P. Amostra oficial da NVIDIA (cuda-samples v12.8, a versão atual não traz mais este teste). Não confere dados | `./p2p` | resultados no `RELATORIO_P2P.md` | Sem P2P 7,05 GB/s e 18 us. Com P2P 6,8 GB/s e 0,34 us |
| `probe` | `probe.cu` | Valor que um kernel lê da memória da outra GPU (peer load), nos dois sentidos | `./probe` | no relatório | Sempre `ffffffff` |
| `cepaths` | `cepaths.cu` | 12 formas de cópia via copy engine (`cudaMemcpyPeer[Async]`, `cudaMemcpy[Async]` UVA, stream na origem ou no destino) | `./cepaths` | no relatório | Todas corretas |
| `p2pstress` | `p2pstress.cu` | Integridade e estabilidade: cópia bidirecional (copy engine), peer load, peer store, atômicas | `./p2pstress <segundos> <MiB> [noload]` | `stress_600s.log` (10 min, `noload`) | 4.564 GB, 0 erros |
| `storedir` | `storedir.cu` | Kernel escrevendo na outra GPU nos dois sentidos, verificado no destino | `./storedir <segundos> <MiB>` | `storedir_120s.log` | 387 GB por sentido, 0 erros, 6,59 GB/s |
| `remoteget` | `remoteget.cu` | Leitura emulada por escrita: pedido numa caixa de mensagens da outra GPU, kernel residente lá responde escrevendo de volta | `./remoteget <gpu_que_pede> <gpu_dona>` | no relatório | 3,5 us por pedido pequeno, 6,47 GB/s em bloco, 0 erros |
| `uvmread` | `uvmread.cu` | UVM como leitura transparente: modos default, read-mostly, prefetch, accessed-by | `./uvmread` e `CUDA_VISIBLE_DEVICES=1,0 ./uvmread` | `uvmread_nothrash.log` | Corretos, exceto accessed-by (`ffffffff`) |
| `uvmlat` | `uvmlat.cu` | Latência de page fault da UVM, granularidade, ping-pong, read-mostly, prefetch, banda | `./uvmlat <gpu_dona> <gpu_que_acessa>` | `uvmlat_0to1.log`, `uvmlat_1to0.log` (thrashing ligado), `*_nothrash.log` (desligado) | Fault 30 a 42 us |
| `uvmthrash` | `uvmthrash.cu` | Se a mitigação de thrashing da UVM quebra leitura (mapeamento remoto) | `./uvmthrash [rodadas]` | resultado no relatório | Thrashing ligado: `ffffffff` desde a 8a rodada. Desligado: 0 erros |
| `arbench` | `arbench.cu` | All-reduce de 2 GPUs: via RAM do host (estilo llama.cpp) x via escrita P2P | `./arbench [esquema 0/1] [n_floats]`, variáveis `ARB_BLOCKS`, `ARB_ITER` | `../llama_ab/B*/arbench*.txt` | 20 KiB: host 28 us, P2P 7,6 us |

Scripts Python (rodar com `python3`, que tem torch 2.11 + NCCL 2.28.9):

| Script | O que testa | Resultado |
|---|---|---|
| `nccl_check.py [segundos]` | NCCL entre 2 processos: all_reduce, broadcast, all_gather, send/recv, com verificação | Padrão (SHM): 0 erros, 3,9 GB/s. Com `NCCL_P2P_LEVEL=SYS`: trava |
| `torch_xdev.py` | Cópias do PyTorch entre GPUs (contígua, transposta, slice, troca de dtype) | Todas corretas |
| `bidir` | `bidir.cu` | Banda de pares de transferências simultâneas (peer copy, kernel store, D2H, H2D), medida na janela de sobreposição | `./bidir <MiB> <iter> ce01+ce10 ...` | `bidir_5MiB.log`, `bidir_5MiB_mix.log`, `bidir_overlap.log`, `bidir_hybrid.log` | Peer nos dois sentidos: 6,82 / 2,61 GB/s. Subida com descida por leitura: 6,5 / 6,5 |

## Arquivos de log

- `uvmlat_0to1_INVALID_no_dependency.log`: medição inválida, guardada como registro do erro (timer lido antes da leitura terminar).
- `dmesg_before.cnt`: contador de linhas do dmesg usado pelo stress de 10 min para achar mensagens novas. Sem outro uso.
- `Common/`: headers da cuda-samples v12.8 necessários para compilar `p2pBandwidthLatencyTest.cu`.

## Cuidados

- Peer load (kernel lendo a outra GPU) nunca deve ser usado nesta máquina: devolve `ffffffff` sem erro.
- `cuda-gdb` anexado a processo já rodando não enxergou kernels aqui ("No CUDA kernels"). Para travamento,
  os testes têm timeout interno em toda espera.
