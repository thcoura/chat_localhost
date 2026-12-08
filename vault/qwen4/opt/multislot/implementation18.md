# Implementação 18: onde está o excesso do passo com 6 tokens (2026-12-08)

Veredito: progresso não (nada medido no passo 2). Base 3 agentes 492,8 tok/s, passo 11,35 ms, GPU0 93 % 211 W, GPU1
90 % 190 W (`full_m88n3_n3`) -> sem número novo. O rastreio mostra que o trabalho de GPU por passo é quase o mesmo com
6 e com 8 tokens (GPU1: 9,61 contra 9,97 ms de kernels em união). O único caminho que custa mais com 6 do que com 8 é a
pontuação do indexer do alvo: 1,73 contra 1,49 ms por passo (+0,24 ms, 10 camadas, kernel vetorial com 6 tokens contra
`tile_rng` com 8). Isso explica ~20 % do 1,2 ms. O resto do 1,2 ms não está num caminho: a reta entre 2 e 8 tokens não
serve de referência, porque a maior parte do passo (pesos densos, experts do MoE, troca) quase não cresce de 6 para 8.
A mudança do passo 2 foi escrita (chave `GGML_CUDA_LI_RNG_SMALL`, desligada por padrão) e NÃO foi compilada nem medida:
o servidor do segundo rastreio travou dentro do nsys e segura a memória das duas GPUs (ver "Estado final").

## Passo 1: rastreios (2 de 2)
Rastreio por nó (`GTRACE=node WINS=G WSEC=0.6`, `full_nsys.sh`, `NS=3` e `NS=4`, `bin_q4_m88`, a lista de chaves da
candidata). Janela de 0,65 s na rodada 2, 47 passos completos com 3 agentes e 45 com 4. Análise por `impl18/fam.py`:
lançamentos agrupados por correlationId, região do alvo até o grafo de amostragem do alvo, região do MTP até o grafo de
amostragem do rascunho, cada grafo custado pela mediana dos seus lançamentos completos. Valores em us por passo, soma
de kernels, GPU1 (na GPU0 com 3 agentes o CUPTI perdeu os registros do indexer e do top-k de 2 das 10 camadas de
atenção em todo passo: o tempo aparece como vão de ~197 us dentro do grafo, por isso a GPU1 é a referência).

| família | 6 tokens | 8 tokens | 6 - 8 |
|---|---|---|---|
| indexer, pontuação (alvo) | 1734 (vetorial, 173,6 us x 10) | 1494 (tile_rng, 149,8 us x 10) | +240 |
| indexer, top-k e fwht (alvo) | 635 | 639 | -4 |
| atenção esparsa (flash_attn, alvo) | 345 | 361 | -16 |
| mmq_few e sua quantização (alvo) | 1984 | 2065 | -81 |
| MoE matvec e roteamento (alvo) | 1601 | 1884 | -283 |
| mmvq densa (alvo) | 629 | 727 | -98 |
| outras matmul (alvo) | 498 | 492 | +6 |
| GDN, kernels próprios (alvo) | 326 | 366 | -40 |
| norma, elementwise, cópias (alvo) | 1110 | 1140 | -30 |
| cabeça de saída (alvo) | 259 | 270 | -11 |
| kernel do all-reduce (inclui espera) | 646 (GPU0 1055) | 865 (GPU0 1104) | -219 |
| MTP (catch-up, rascunho, amostragem) | 1042 | 866 | +176 |
| soma de kernels | 10808 | 11168 | -360 |
| GPU ocupada (união) alvo / MTP | 8687 / 926 | 9190 / 775 | |
| passo sem rastreio | 11350 | 11770 | |
| GPU1 parada por passo (passo - união) | 1740 | 1800 | -60 |
| GPU0 parada por passo (estimada) | ~1270 | 1340 | |

Leitura:
- Indexer: único caminho do alvo que fica mais caro com menos tokens. O vetorial roda uma linha de blocos por token,
  então as chaves de cada sequência são lidas e convertidas 2 vezes (os 2 tokens de cada agente). O `tile_rng` lê uma
  vez por par. Os dois estão longe do limite de memória (~18 MB de chaves Q4_0 por placa e camada em 150 us).
- MTP: os grafos do MTP têm a mesma duração com 3 e 4 agentes (soma dos lançamentos ~0,74 contra ~0,79 ms). A diferença
  vem de 3 dos 47 passos em que o MTP rodou fora do grafo CUDA (recaptura, ~60 lançamentos soltos, ~1,3 ms cada), 24,2
  contra 14,0 lançamentos por passo em média. Amostra pequena (0,65 s), não dá para dizer se é efeito de 3 agentes.
- Tempo do host: a parte parada da GPU por passo é igual com 6 e 8 tokens. Não é o host.
- Conclusão do passo 1: o caminho específico é o indexer de 3-7 tokens, com +0,24 ms por passo (~2 %). O restante do
  1,2 ms está espalhado e vem da forma não linear do custo com o número de tokens.

## Passo 2: escrito, não compilado, não medido
- `impl18/change_t89.patch` (lightning-indexer.cu, +50 linhas): com `GGML_CUDA_LI_RNG_SMALL=1` e máscara por intervalo,
  3-7 tokens vão para `lightning_indexer_kernel_tile_rng` (TOK_PB 2) em vez do vetorial, só com K Q4_0, Q8_0, F16 ou F32
  (os tipos do tile_rng). Contador por tamanho de lote (nb3..nb7) em W nos 3 primeiros eventos, a cada 20000 e na
  saída. Não foi preciso adaptar o tile do PR 33993: o fork já tem o tile com máscara por intervalo, que é o caminho dos
  8 tokens. A precisão passa a ser a do caminho de 8 tokens (K em meia precisão na memória compartilhada), então o md5
  com 3 agentes deve mudar e a decisão pede a QA de vários agentes.
- Ganho esperado (inferência do rastreio, não medido): ~0,24 ms por passo do alvo e algo no indexer do MTP, ~2 % com 3
  agentes. Fica dentro da faixa de ~2 % entre duas corridas da base. Com 4 agentes o caminho não muda (8 tokens).
- Patch guardado e árvore revertida: o fork segue em `7c6bb9d11`, `git status --short` vazio, `build/` não recompilado.

## Servidores iniciados (2 de 2 rastreios, 0 do passo 2)
| servidor | por quê | resultado |
|---|---|---|
| nsys i18k3 (3 agentes, rastreio por nó) | passo 1, 6 tokens | ok, rodada 2 com os 3 md5 da base (fdb01582, 9bdd25f8, 4089426b), parado com SIGINT, sem Xid |
| nsys i18k4 (4 agentes, rastreio por nó) | passo 1, 8 tokens (não havia rastreio guardado do código atual: o t86g é do binário do AR_GRAPH revertido) | janela coletada, depois o servidor travou |

## Travamento do servidor i18k4 (anomalia, não resolvida)
- A geração parou às 15:51:43, ~5 s depois da liberação da rodada 2, no fim da janela de 0,6 s do nsys (a janela tem
  0,65 s de kernels completos). Todas as threads em futex, GPUs a 0 %, nenhum Xid. O rastreio de 3 agentes, com a mesma
  configuração, terminou normal.
- O script mandou SIGINT às 16:02: o servidor imprimiu os contadores de saída e parou em "Collecting data..." do nsys.
  Segundo SIGINT ("terminating immediately") sem efeito. SIGINT no agente do nsys (saiu) e no nsys-launcher (vivo): sem
  efeito. 25 min depois o processo segue vivo, sem CPU.
- Uma tentativa minha de pegar as pilhas com o gdb disponível falhou e deixou o processo parado (T). Mandei
  SIGCONT e ele voltou ao estado anterior.
- Hipótese sem confirmação: o nsys sincroniza os contextos ao parar a coleta antes de esvaziar os buffers (relato no
  fórum da NVIDIA, https://forums.developer.nvidia.com/t/nsys-profile-can-hang-for-a-long-time-when-profiling-pytorch-distributed-training-runs/340759),
  e o rastreio por nó com grafos CUDA e o all-reduce entre placas pode prender aí.
- Não mandei SIGKILL (regra). PIDs: llama-server 1841521, nsys-launcher 1841520, nsys-tee 1841522. GPUs com 15584 MiB
  ocupados cada uma, 0 % de uso. Enquanto ele existir, `build_t.sh` e `ms_full_run.sh` recusam.

## Estado final
- Servidor 1841521 vivo e travado (acima), memória das GPUs ocupada. Decisão sobre encerrá-lo é do usuário.
- Fork em `7c6bb9d11`, árvore limpa, nada commitado. Nenhum Xid no `journalctl -k` desde 15:44.
- Arquivos: `results/multislot/impl18/` (`fam.py`, `fam_k3.txt`, `fam_k4.txt`, `seq_dump.py`, `seq_k3_*`, `seq_k4_g1.txt`,
  `k4_G.sqlite`, `change_t89.patch`, `envlist.txt`, `pr33993/`, saídas dos dois rastreios, `gdb_hang_k4.txt`),
  `results/multislot/full_nsys_i18k3*`, `full_nsys_i18k4*`, `full_nsys_server_i18k{3,4}.log`.
- Para retomar o passo 2 depois de liberar as GPUs: `git apply impl18/change_t89.patch`, `opt/build_t.sh t89`,
  funcional curto, decisão com 3 agentes contra `full_m88n3_n3`, e os passos 3 e 4 do pedido.
