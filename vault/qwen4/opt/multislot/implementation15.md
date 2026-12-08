# Implementação, rodada 15: all-reduce dentro do grafo CUDA da placa (2026-12-08 10:50 a 12:10)

Veredito: progresso não. 4 agentes gerando com contexto cheio (~977K somados): 620,2 -> 584,5 tok/s (-5,8 %), passo 12,03 -> 12,79 ms, GPU0 96 % 212 W -> 90 % 206 W, GPU1 89 % 189 W -> 91 % 188 W, pico de VRAM 15556 -> 15558 MiB. Saída idêntica (os 8 md5 da base). Chave `GGML_META_AR_GRAPH=1` revertida, nada commitado. Fork em 0c5f04fad, árvore limpa, `build/` recompilado do HEAD. O patch ficou guardado em `results/multislot/impl15/ar_graph_t86.patch`.

## O que foi escrito (binário `bin_wip_t86_ur`, revertido)

- `ggml/src/ggml-cuda/allreduce.cu`: kernel novo `ggml_cuda_ar_kernel_seq`, mesma conta do `ggml_cuda_ar_kernel`. O número da chamada fica na memória da placa (um contador por bloco em cada placa, `seq_ctr`). A thread 0 de cada bloco lê o contador, tira dele a vaga (seq % pool) e o token (seq + 1) e grava seq + 1 no fim. Todos os argumentos de um ponto de chamada ficam fixos. Com a chave, todo all-reduce do caminho do kernel usa esse kernel, sem espera no host, sem evento e sem `call_count` (só os caminhos de cópia usam as vagas de eventos). `ggml_cuda_ar_capturable` diz se um all-reduce só põe kernels no fluxo de computação. `GGML_CUDA_AR_SPIN_MAX` vale igual, e `GGML_CUDA_AR_SPIN_MAX_CAPTURED` (teste) dá o limite dos kernels gravados num grafo.
- `ggml/src/ggml-cuda/ggml-cuda.cu`: grafo por grupo (`ggml_backend_cuda_group_prepare`, `_capture_begin`, `_capture_end`, `_launch`). Um executável por chave (primeiro e último nó dos subgrafos), relançado quando os subgrafos são da mesma montagem (mesmos uid) ou têm as mesmas propriedades de nó. Durante a captura do grupo, `ggml_backend_cuda_graph_compute` avalia os nós direto na captura.
- `ggml/src/ggml-backend-meta.cpp`: com a marca do chamador, o grafo inteiro vira um grafo CUDA por placa: as esperas de todas as lanes vão antes do grafo, os toques de todos os subgrafos ficam registrados como do último, cujo evento é gravado depois do grafo. Os dois grafos são lançados um depois do outro sem espera do host no meio. Grafo inelegível (algum all-reduce fora do caminho do kernel, sobreposição de cópia) ou primeira execução de uma montagem nova segue o caminho antigo.
- `src/llama-context.cpp`: marca os ubatches de até 16 tokens (alvo, catch-up e rascunho). Prompt fica no caminho antigo.
- Cabeçalhos novos `ggml/include/ggml-meta-ar-graph.h` e `ggml/src/ggml-cuda/ar-graph.cuh`.

## Lançamentos por decode (contados pelos contadores da corrida de decisão)

- Decode do alvo: antes 81 lançamentos de grafo por placa e 80 chamadas de all-reduce (160 kernels separados nas duas placas). Depois 1 lançamento por placa com os 80 all-reduces dentro. 1146 de 1533 decodes do alvo (74,8 %) foram assim (1137 relançados, 9 capturas). 387 foram pelo caminho antigo (montagem nova cujas propriedades não batiam com o grafo guardado).
- Catch-up e rascunho do MTP: antes 3 lançamentos por placa e 2 all-reduces, depois 1 lançamento. 2161 de 2940 (73,5 %), 42 capturas, 779 pelo caminho antigo.

## Corridas

| corrida | o que | resultado |
|---|---|---|
| funcional `i15fa` (prep_fallback_test, ~3K tokens por pedido, limite de espera 2^24) | caminho novo e md5 | PASS, fase D d2922ff3 ec4d811a bbc3e562 e2a54014 e fase E 33a0091a d90cb8aa ac7d4ccb eae9210e, iguais à t75/t85. Alvo 281 de 327 grafos como grafo único, MTP 536 de 607. Nenhum erro, nenhum Xid |
| decisão `i15` (comando da base, `--ids2`) | 4 agentes, ~977K | 584,5 tok/s, passo 12,79 ms, GPU0 90 % 206 W, GPU1 91 % 188 W, VRAM 15558 MiB, prefill da rodada 1 6715 tok/s (base 6725), os 8 md5 iguais |
| curtas `i15s_off/seq/grp` (ms_bench, 4 pedidos de ~2K tokens, 1000 gerados) | localizar a perda | desligada 564,1 tok/s passo 12,00 ms GPU0 88 % 185 W GPU1 85 % 174 W. Só contadores na placa 565,0, 11,76 ms, 86 % 187 W, 87 % 174 W. Chave inteira 591,1, 11,83 ms, 89 % 183 W, 83 % 169 W. Em contexto curto não há perda. Os md5 das três diferem entre si: o ms_bench não fixa a chegada dos pedidos (classe composição), então não provam nem negam identidade |

A perda só aparece em contexto cheio. Causa não medida. Inferência: em 25 % dos decodes do alvo a montagem muda e o grafo guardado não serve (0 acertos por propriedades no alvo), e esses decodes pagam duas conferências de propriedades (a do grupo e a dos subgrafos), e o grafo único espera a montagem anterior inteira pelo evento da lane gravado no fim. Achar a causa pede um rastreio nsys do t86 no regime (1 corrida). Não fiz, pela regra das corridas.

## Travamento: raciocínio e o que foi testado

- Ordem dos all-reduces: cada placa roda os mesmos kernels na mesma ordem dentro do seu grafo. O kernel de uma placa espera o token da outra no mesmo pipeline e na mesma posição. Os dois grafos são lançados em seguida, sem espera do host entre eles, então nenhum all-reduce de uma placa depende de trabalho que o host ainda não enfileirou na outra.
- Esperas entre lanes: as esperas antecipadas apontam para trabalho enfileirado antes (eventos de outras lanes já gravados), e o evento gravado depois do grafo só atrasa quem vem depois. Ordem total pela ordem de envio, sem ciclo.
- Reuso de vaga sem espera do host: a chamada N + pool de uma placa só começa depois de a chamada N + pool - 1 dela ver o token do par, que o par grava depois de terminar a chamada N (o último uso da vaga). Mesma prova do `GGML_CUDA_AR_KERNEL_NO_WAIT`, agora com o contador na placa.
- PDL: os kernels do all-reduce são lançados sem o atributo de PDL. Um kernel com PDL depois deles só começa no fim do all-reduce (gatilho implícito na saída), igual no fluxo e no grafo.
- Testado: a funcional curta com limite de espera de 2^24 consultas (falha em ~2 s se travasse) e a corrida de decisão, as duas sem travamento, sem erro e sem Xid. O teste forçado do limite dentro do grafo não foi feito: ele estava previsto só na validação, que não ocorre porque a mudança saiu.

## Pedido do coordenador: orçamento de raciocínio com `-t 1 -tb 1` (bin_wip_t85_ur, chaves da candidata m85)

ms_bench chat, `--budget 28672 --n 4 --npredict 2000`, contexto curto, temperatura 0, servidor novo em cada:

| | por pedido (média) | por pedido | soma do servidor | passo | GPU0 | GPU1 | CPU da thread principal |
|---|---|---|---|---|---|---|---|
| `-t 1 -tb 1` | 122,8 tok/s | 111,9 / 124,6 / 122,0 / 132,8 | 491,3 | 14,92 ms | 61 % 149 W | 62 % 140 W | 85 % |
| padrão (8 threads) | 143,0 tok/s | 131,4 / 144,0 / 142,9 / 153,6 | 571,9 | 12,81 ms | 74 % 163 W | 71 % 154 W | 99,7 % |

Os 4 md5 são iguais nas duas. A queda é da thread: `-t 1 -tb 1` custa 14 % por pedido com orçamento. Terceira corrida não foi preciso. Conflito: sem orçamento, no regime do objetivo, `-tb 8` perdeu ~4 % (rodada 14). Inferência: o amostrador do vocabulário inteiro usa o pool de threads, o caminho dos candidatos top-64 não. A escolha para a produção fica com o usuário. Uma chave que escolhe as threads pelo caminho do amostrador resolveria os dois casos (ideia própria, sem fonte).

## O que sobra no passo

Das candidatas de research2: A (`-t 1 -tb 1`) e B (pacote de host) entraram na rodada 14. C (este trabalho) perdeu em contexto cheio. Com evidência sobra só a preparação do rascunho durante o catch-up (até ~1 %, inferência da rodada 12) e, se os agentes usarem orçamento de raciocínio, a escolha de threads acima (14 % medido nesse caminho). Se o usuário quiser insistir em C, o próximo passo é o rastreio do t86 em contexto cheio.

## Corridas de GPU

8 servidores iniciados, 7 chegaram à GPU: 1 funcional curta, 1 de decisão, 3 curtas de localização (as três que restavam do orçamento de 4 funcionais), 2 do pedido do coordenador. 1 partida falhou antes de carregar (script sem permissão de execução, corrigido). Compilações: t86 e a recompilação de `build/` do HEAD.

## Estado final

- Binário a usar: `$MODELS_DIR/qwen4/bin_wip_t85_ur` com o conjunto da rodada 14. `bin_wip_t86` e `_ur` têm a chave revertida: não usar.
- Fork: HEAD 0c5f04fad, árvore limpa, nada commitado. `build/`: libllama, libggml-cuda e libggml-cpu iguais por cmp a `bin_wip_t85`, libggml-base difere (hash de commit embutido).
- Nenhum `llama-server` rodando. nvidia-smi: GPU0 1 MiB, 0 %, 58 W, gpu_recovery_action None. GPU1 1 MiB, 0 %, 54 W, None. Nenhuma linha "NVRM: Xid" desde 11:51. Swap 0.
- Logs de servidor desta rodada (todos terminam nos contadores de saída, sem linha de erro fora das duas benignas): `results/multislot/full_server_i15fa_n4.log`, `full_server_i15_n4.log`, `server_i15bud1.log`, `server_i15bud8.log`, `server_i15s_off.log`, `server_i15s_seq.log`, `server_i15s_grp.log`. `server_i15bud_t1.log` só tem a linha de permissão negada.
- Arquivos novos: este arquivo, `results/multislot/impl15/` (watchdog, filas, scripts de servidor copiados, saídas, patch), `results/multislot/full_i15*`, `bench_i15*`, `results/build_t86.log`. `live_slot0..3.txt` receberam os textos (acrescentados).
