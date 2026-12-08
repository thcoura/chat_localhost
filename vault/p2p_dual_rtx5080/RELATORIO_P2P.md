# P2P entre as duas RTX 5080 com rtx-p2p (2026-12-01)

Máquina: Z790-P, i9-14900K, 2x RTX 5080 (GB203), driver open 620.70.10, CUDA 13.5, kernel 7.0.0-44.
IOMMU (VT-d) desligado na BIOS. Resizable BAR já ativo (BAR1 = 16 GiB por placa).

## Topologia (causa de quase tudo abaixo)

- GPU0 `01:00.0` na porta raiz da CPU `00:01.0`, PCIe 5.0 x16.
- GPU1 `05:00.0` na porta raiz do chipset `00:1b.4`, PCIe 4.0 x4 (`LnkSta: 16GT/s (downgraded), Width x4`).
- O caminho GPU0 <-> GPU1 passa pela CPU e pelo DMI do chipset. Teto teórico do lado GPU1: ~7,9 GB/s.

## Configuração aplicada

Arquivo `/etc/modprobe.d/nvidia-p2p.conf` (cópia idêntica em `config/nvidia-p2p.conf`):

    options nvidia NVreg_RegistryDwords="RMDisableFeatureDisablement=1;EnableResizableBar=1;RMForceP2PType=1;RMPcieP2PType=1;ForceP2P=0x11"
    options nvidia_uvm uvm_perf_thrashing_enable=0

A 2a linha foi acrescentada depois do diagnóstico da UVM (seção "Métricas de page fault da UVM").
Ela protege contra leitura remota silenciosa e deve sair junto com a 1a.

O `nvidia.ko` não está no initramfs, então o arquivo vale no próximo boot sem regenerar initramfs.
Reverter: `config/switch_driver.sh stock` (move o arquivo para `config/` e recarrega), ou `sudo rm` do arquivo e reboot.

`config/reload.sh`: recarrega o driver. Recusa se houver processo alheio usando a GPU. Sempre religa
`nvidia-persistenced`, reaplica o perfil de GPU do pnow (`power.py gpu --apply`) e o guard de cooling.

## Variantes testadas

| Chaves | `topo -p2p r/w` | `canAccessPeer` |
|---|---|---|
| nenhuma (stock) | GNS / GNS | 0 |
| só as 2 do README (`RMDisableFeatureDisablement`, `EnableResizableBar`) | GNS / GNS | 0 |
| + `RMForceP2PType=1;RMPcieP2PType=1` | GNS / GNS | 0 |
| + `ForceP2P=0x10` (só escrita) | DR / OK | 0 (CUDA exige leitura e escrita) |
| + `ForceP2P=0x11` (leitura e escrita) | OK / OK | 1 |

No driver 620 só a combinação de 5 chaves liga o P2P, como na issue #6 do rtx-p2p (driver 595).

## Medições com a configuração aplicada

| Caminho | Correção | Desempenho |
|---|---|---|
| Copy engine (`cudaMemcpyPeer[Async]`, `cudaMemcpy[Async]` UVA, stream na origem ou no destino, 12 combinações) | 0 erros | 6,8 GB/s uni, 8,45 GB/s bi |
| Kernel escrevendo na memória da outra GPU (peer store) | 0 erros | 6,6 GB/s |
| Kernel lendo da memória da outra GPU (peer load) | **100% errado, sem erro reportado**: toda leitura devolve `0xffffffff` | n/a |
| Atômicas nativas entre GPUs | não suportadas (`NativeAtomicSupported=0`) | n/a |
| Latência de escrita P2P | | 0,34 us (antes 18 us via host) |
| PyTorch 2.11: `.to()`, `copy_`, transposto, slice, troca de dtype entre GPUs | 0 erros | |
| NCCL 2.28.9 padrão (escolhe `SHM/direct`) | 0 erros | all_reduce 256 MiB: 3,9 GB/s |
| NCCL com `NCCL_P2P_LEVEL=SYS` (força P2P) | **trava**: 2 GPUs a 100% sem progresso, com e sem `NCCL_P2P_READ_ENABLE=1` | n/a |
| vLLM 0.24 `can_actually_p2p` | detecta a falha, devolve `[False, False]`, desliga o custom all-reduce | |

Leitura `0xffffffff` em todas as posições é o padrão de uma requisição recusada no PCIe
(Unsupported Request). Escritas são "posted" e atravessam o caminho CPU <-> chipset.
Leituras precisam de completion e não voltam. Sem AER nem Xid no dmesg.

## Banda antes e depois

`p2pBandwidthLatencyTest` (cuda-samples v12.8): sem P2P, 7,05 GB/s uni, 9,3 GB/s bi, 18 us.
Com P2P, 6,8 GB/s uni, 8,45 GB/s bi, 0,34 us. A banda é limitada pelo link x4 da GPU1 nos dois casos.
O ganho real do P2P aqui é latência, não banda.

## Estabilidade

- `p2pstress 600 1024 noload`: 10 min, 4.564 GB movidos (copy engine bidirecional + kernel store), 0 erros, sem Xid/AER.
- `storedir 120 512`: kernel store GPU0->GPU1 e GPU1->GPU0, 387 GB verificados em cada sentido, 0 erros, 6,59 GB/s.

## Diagnóstico da leitura

- Toda leitura P2P (MRd) volta `0xffffffff`, nos dois sentidos. ACS desligado nas duas portas raiz. Sem UR registrado em `UESta`.
- O datasheet do PCH Intel série 700 marca P2P Mem Read e Mem Write como "No" nas portas PCIe do chipset.
  Num relato de Z690 + 12700K, a leitura P2P falha em todos os slots e recebe "unsupported request" da raiz.
  Escrita entre slot da CPU e slot do chipset funciona, como aqui.
- Conclusão: o complexo raiz da plataforma Intel de desktop não encaminha leitura peer-to-peer. Driver nenhum muda isso.

## Soluções para leitura (medidas)

1. **Memória gerenciada (UVM), transparente**: `cudaMallocManaged`, sem `cudaMemAdviseSetAccessedBy`.
   O acesso remoto gera page fault e o driver migra a página via copy engine. 0 erros nos dois sentidos
   nos modos default, `SetReadMostly` e com `cudaMemPrefetchAsync`. 1o acesso 4,0 a 6,8 GB/s, depois local.
   `SetAccessedBy` mapeia remoto e quebra (100% `ffffffff`). Não usar.
2. **Leitura emulada por escrita (`remoteget`)**: pedido por peer store na caixa de mensagens do dono,
   kernel residente no dono responde por peer store e grava flag de conclusão. 0 erros nos dois sentidos.
   Latência 3,5 us para 4 B a 1 KiB, 5,8 us para 16 KiB. Banda 6,47 GB/s a partir de 4 MiB.
   Para comparação, a cópia via host sem P2P tem 18 us de latência.
3. **Copy engine (`cudaMemcpyPeerAsync`) disparada pelo host**: já correta, serve para "puxar" blocos.

Leitura P2P direta de verdade só existe com as duas GPUs atrás de um switch PCIe próprio. Aí a leitura
não sobe até o complexo raiz. É solução de hardware, não testada aqui.

## Métricas de page fault da UVM (`uvmlat`, `uvmthrash`)

Medição dentro do kernel com `%globaltimer`. O timer só é lido depois de uma instrução que consome o
valor carregado (SASS conferido: `LDG` -> `STS` -> `CS2R`). Sem isso, a 1a versão media 0,03 us
para tudo (log `uvmlat_0to1_INVALID_no_dependency.log`).

| Métrica | GPU0 dono, GPU1 acessa | GPU1 dono, GPU0 acessa |
|---|---|---|
| 1o acesso a região fria de 2 MiB, p50 / p99 | 33 / 41 us | 42 / 55 us |
| Acesso aleatório 4 KiB em 1 GiB, só faults, p50 / p99 | 30 / 37 us | 35 / 52 us |
| Acesso já local | 0,25 us | 0,25 us |
| Granularidade | 1o fault traz 64 KiB. Faults seguintes na mesma região de 2 MiB custam 30 a 172 us (o prefetch do driver cresce) | igual |
| Escrita alternada na mesma página (thrashing desligado), p50 | 35 a 38 us por migração | 37 a 44 us |
| Read-mostly: escrita do dono (invalida cópias) / 1a leitura depois / leituras seguintes | 30 / 18,6 / 0,16 us | 32 / 29 / 0,16 us |
| Prefetch (`cudaMemPrefetchAsync`) 2 MiB / 32 MiB / 1 GiB | 0,33 / 4,9 / 157 ms (6,8 GB/s) | igual |
| Leitura em massa via fault (sem prefetch) | 4,2 a 4,8 GB/s | igual |
| Referência: `cudaMemcpyPeerAsync` disparado pelo host, 4 B / 64 KiB / 1 MiB | 10 / 17 / 184 us | |

**Perigo encontrado:** com a mitigação de thrashing da UVM ligada (padrão, `uvm_perf_thrashing_enable=1`),
depois de ~8 alternâncias a UVM fixa a página numa GPU e mapeia a outra remotamente. A partir daí as
leituras voltam `0xffffffff` sem erro (63.488 palavras erradas em 1.000 rodadas). As atômicas da GPU1
devolvem `0xffffffff` como valor antigo. Com `uvm_perf_thrashing_enable=0`: 0 erros, ~40 us por troca de dono.
Estado: `uvm_perf_thrashing_enable=0` agora persiste no boot pela 2a linha de `/etc/modprobe.d/nvidia-p2p.conf`.

## llama.cpp (gerenciador do Qwen3.8-27B, commit 6d8a888)

- Modo do servidor: `--split-mode layer -ts 33,31`. Entre as GPUs só passa a ativação na fronteira de camadas,
  por `cudaMemcpyPeerAsync` (copy engine, correto aqui).
- O all-reduce interno (`ggml-cuda/allreduce.cu`, usado no split por tensor) passa por memória pinned do host.
  Não faz leitura P2P. O NCCL só é usado no split por tensor e no padrão escolhe SHM (correto aqui).
- `llama-bench` com o mesmo perfil: sem `GGML_CUDA_P2P` pp512 2.739 / tg128 64,48 tok/s. Com `GGML_CUDA_P2P=1`
  pp512 2.751 / tg128 64,51 tok/s. Diferença dentro do ruído.
- Geração determinística (`--temp 0`, 96 tokens): saída byte a byte idêntica com e sem `GGML_CUDA_P2P=1`.
- Conclusão: o llama.cpp não lê memória da outra GPU nesse uso. Um patch com UVM ou com leitura emulada
  não tem o que substituir e não muda a velocidade.

## llama.cpp: -sm tensor x -sm layer, driver padrão x driver P2P (pasta `llama_ab/`)

Desenho: 3 blocos na ordem B1 (driver P2P) -> B2 (driver padrão) -> B3 (driver P2P de novo).
Em cada bloco: `llama-bench` pp512 e tg128, contexto 0 e 32768, 5 repetições, configs
L (split por camadas, flags exatas do servidor), T_nccl (tensor, all-reduce NCCL), T_int (tensor,
all-reduce interno, `GGML_CUDA_ALLREDUCE=internal`), L de novo no fim (deriva). Estado do sistema
gravado antes e depois (`state_before/after.txt`). Saída determinística (96 tokens, `--temp 0`) e
perplexidade (corpus fixo `ppl_corpus.txt`, sha256 508c4aa4..., 40 x 1024 tokens) por config.
B1 rodou com o `btop` aberto (lendo a GPU). B2 e B3 rodaram sem.

| Config | pp512 d=0 | pp512 d=32K | tg128 d=0 | tg128 d=32K |
|---|---|---|---|---|
| L (B1 / B2 / B3) | 2613 / 2613 / 2611 | 1909 / 1909 / 1905 | 63,85 / 63,87 / 63,87 | 54,32 / 54,35 / 54,34 |
| T_nccl | 1881 / 1883 / 1881 | 1628 / 1631 / 1631 | 78,11 / 78,08 / 78,16 | 72,83 / 72,84 / 72,86 |
| T_int | 1749 / 1748 / 1749 | 1531 / 1530 / 1531 | 89,75 / 89,76 / 89,83 | 80,63 / 80,65 / 80,67 |

(tok/s, média de 5. Coeficiente de variação <= 1,6%. L de novo no fim de cada bloco: igual a L.)

- Driver P2P x padrão: nenhuma diferença acima de 0,2% em nenhuma config. Saída byte a byte idêntica
  entre blocos para cada config. Perplexidade idêntica entre blocos.
- `btop` aberto (B1) x fechado (B3): nenhuma diferença.
- T_int x L: geração +40,6% (d=0) e +48,4% (d=32K). Prefill -33% (d=0) e -20% (d=32K).
- T_nccl x L: geração +22% / +34%. Prefill -28% / -15%. O NCCL usa `SHM/direct` (sem P2P).
- Saída de T diferente de L a partir de um token, mas coerente. Perplexidade: L 3,4927 +/- 0,0515,
  T_nccl 3,4869, T_int 3,4864. Diferença dentro do erro: é ordem de soma em ponto flutuante, não corrupção.

### Onde vai o tempo no modo tensor (`nsys`, T_int, geração de 100 tokens, driver P2P)

- 128 all-reduces por token em cada GPU (2 por camada x 64). Mediana 10,7 us cada (inclui esperar a outra GPU).
  Dado em bf16, 10 KiB por all-reduce.
- All-reduce = ~1,57 ms de 11,35 ms por token (13,8%). É o teto do que um all-reduce P2P poderia ganhar
  (parte é desequilíbrio entre GPUs, que P2P não remove).

### All-reduce via host x via escrita P2P (`arbench`, 2 GPUs, verificado)

| Tamanho | Host (laço / por lançamento) | P2P escrita (laço / por lançamento) |
|---|---|---|
| 20 KiB | 28,0 / 29,0 us | 7,6 / 8,2 us |
| 256 KiB | 78 / 91 us | 60 / 65 us |
| 1 MiB | 225 / 324 us | 241 / 256 us |
| 10 MiB | 1.948 / 2.906 us | 2.458 / 2.579 us |

Igual em B1 e B3. O esquema host deu o mesmo no driver padrão (B2). O `arbench` é uma reprodução
simplificada, não o kernel do llama.cpp: no llama o all-reduce de geração mede 10,7 us, não 28 us.
Bug meu corrigido no caminho: esperar o flag por igualdade trava quando a outra GPU já avançou uma
rodada (o llama.cpp não tem esse problema: alterna slots por chamada, `allreduce.cu:365`).

### Servidor real (np4, KV unificado, ctx 675840, q4_0, YaRN), `bench_np.py` do agente anterior, 1 rodada cada

| Medida | layer (`serve_qwen38_np4.sh`) | tensor (`-sm tensor`, all-reduce interno) |
|---|---|---|
| Carrega a 660K? VRAM por GPU | sim, 15.832 / 15.746 MiB | sim, 15.852 / 15.852 MiB |
| 1 agente, geração | 60,4 tok/s | 82,5 tok/s (+37%) |
| 4 agentes, agregado | 184,4 tok/s (46,1 cada) | 230,1 tok/s (57,5 cada) (+25%) |
| Prompt frio de 23K tokens | 7,5 a 7,9 s | 15,0 a 15,4 s (2x mais lento) |
| Prompt com cache (23K reaproveitado) | 0,9 a 1,1 s | 1,0 a 1,3 s |
| Slot de 200K tokens | 105 s | 163 s (+55%) |

Referência do agente anterior (2026-11-27, layer): 60 tok/s e 182 agregado. Reproduzido: 60,4 e 184,4.
Limite: 1 rodada por modo. Qualidade em contexto longo no modo tensor não foi medida (perplexidade só a 1024 tokens).

## Regras de uso com esta configuração

1. Mover dado entre GPUs só por copy engine (`cudaMemcpyPeer*`/`cudaMemcpy*`) ou por kernel que ESCREVE na outra GPU.
2. Nunca ler memória da outra GPU dentro de kernel: o dado vem `0xffffffff` sem erro.
3. NCCL: deixar no padrão (SHM). Não usar `NCCL_P2P_LEVEL`/`NCCL_P2P_DISABLE=0` forçando P2P: trava.
4. vLLM: o padrão já é seguro (custom all-reduce desligado pela checagem dele).

## Arquivos

Mapa completo de pastas, scripts, dados e como reproduzir: `README.md` nesta pasta.
