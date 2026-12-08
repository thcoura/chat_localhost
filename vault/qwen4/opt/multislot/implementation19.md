# Implementação 19: o que o host faz com as placas paradas entre os decodes (2026-12-08 16:45 a 17:12)

Veredito: progresso não, e a linha fecha no passo 1. Base 634,5 tok/s, passo 11,77 ms, GPU0 86 % 212,5 W, GPU1 89 % 193,9 W (`full_g17_n4`) -> sem número novo, nada implementado. Medido sem rastreio CUDA, por marcas de tempo no host: entre o fim de um decode e o lançamento do seguinte o host deixa as placas paradas só ~92 us por passo (antes do alvo). Antes do rascunho o host gasta 228 us, mas as placas estão ocupadas com o catch-up do MTP por 234 us nesse intervalo. Da pausa de ~92 us, o que poderia sair da frente do lançamento soma no máximo ~37 us por passo (0,3 %), muito abaixo dos ~2 % que separam duas bases. Pela regra da tarefa (nada móvel de tamanho que uma corrida distinga), o passo 2 não foi feito. As pausas longas do rastreio por nó (0,7 a 1,15 ms) não existem sem rastreio: o passo rastreado era 14,5 ms (654 ms / 45 passos) contra 11,77 ms.

## Como foi medido

- Marcas de tempo no host atrás de `LLAMA_GEN_TRACE=1` (desligado por padrão), código em `results/multislot/impl19/host_gap_t90.patch` (revertido do fork). Cabeçalhos próprios `common/gen-trace.h` e `src/llama-gen-trace.h`. 19 marcas por iteração do servidor (update_slots, pre_decode, rascunho MTP, decode do alvo, catch-up, post_decode), 6 somas dentro do post_decode e o instante do primeiro `graph_compute` de cada decode (rascunho, alvo, catch-up), lido em `process_ubatch_exec`. Contam só as iterações com os 4 slots gerando e sem token de prompt. Médias impressas a cada 250 iterações.
- Duas medidas extras do próprio rastreio: uma sincronização no contexto do MTP logo depois do lançamento do rascunho (a amostragem do rascunho faz a mesma sincronização logo em seguida), que dá o instante em que o rascunho termina nas placas. E, em 1 de cada 32 iterações (fora das médias), uma espera pelo catch-up logo depois da sincronização do alvo, que dá a duração do catch-up nas placas depois do fim do alvo.
- `perf record --call-graph lbr` em todas as threads do servidor durante a rodada 2 (composição por função, não velocidade).
- Comando da base com `LLAMA_GEN_TRACE=1` e `--npredict2 3000` (rodada 2 de ~18 s para caber o perfil).

## Tabela do passo 1 (corrida h19q, 1250 iterações contadas, passo contado 11,52 ms)

Ciclo visto pelo host: fim do alvo -> (A) -> primeiro compute do rascunho -> rascunho nas placas 625 us -> (B) -> primeiro compute do alvo -> alvo até a sincronização ~10,58 ms -> fim do alvo.

### A: fim do alvo (sincronização volta) até o primeiro compute do rascunho, 228 us de host

As placas rodam o catch-up do MTP nesse intervalo: 234 us depois do fim do alvo (40 amostras, máximo 255 us). O catch-up é lançado 195 us depois de `llama_process` do alvo voltar, ainda com o alvo nas placas. O host chega ao compute do rascunho em média ~6 us antes de o catch-up acabar. Placa parada por causa do host em A: ~0.

| us por passo | o que o host faz | precisa vir antes do lançamento do rascunho? |
|---|---|---|
| 38,6 | fim do `yield_to_queue` do decode do alvo (espera a thread worker terminar a tarefa corrente) | não pelo dado, sim pelo protocolo do laço |
| 41,8 | amostragem e aceitação das linhas do alvo, 4 slots (`common_sampler_sample_and_accept_n_rejection`) | sim, dá o token que o rascunho lê |
| 7,9 | `common_speculative_accept` (linha h do MTP baixada quando rejeita) | sim |
| 19,9 | contagens, tokens no prompt do slot, `seq_rm` do alvo | em parte (posição e token) |
| 15,5 | `common_sampler_clone` (o clone só é lido no ramo de checkpoint, que não roda aqui) | não |
| 10,3 | texto do token, `process_token` (paradas), envio do pedaço do stream | não, salvo a decisão de parada |
| 0,3 + ~1 | `print_timings_tg` e resto do post_decode | não |
| 7,3 | volta do laço e pre_decode até o rascunho | sim |
| 85,4 | rascunho até o primeiro compute: retune do amostrador, lote, `decode_dft` (lote, KV, entradas com a linha h) | sim |

O que não precisa vir antes soma ~65 a 105 us, mas em A não há placa parada a ganhar: o host termina antes ou junto com o catch-up.

### B: rascunho termina nas placas até o primeiro compute do alvo, 91,9 us, placas paradas

| us por passo | o que o host faz | precisa vir antes do lançamento do alvo? |
|---|---|---|
| 21,2 | amostragem do rascunho dos 4 slots | sim, são os tokens do lote do alvo |
| 0,3 | fim do lambda do rascunho | |
| 28,9 | fim do `yield_to_queue` do rascunho (espera a thread worker) | não pelo dado, sim pelo protocolo do laço |
| 8,3 | `seq_rm` do MTP dos slots que rascunharam | não, pode ir depois do lançamento |
| 3,8 | lote do alvo e entrada no decode | sim |
| 28,3 | `llama_process` do alvo até o compute (decode preparado: escreve os tokens e lança) | sim |

Mais a latência de lançamento do primeiro subgrafo, não medida. Teto do que pode sair da frente: 28,9 + 8,3 = 37 us por passo (0,32 % de 11,52 ms). O yield só sai mudando o protocolo entre a thread principal e a worker.

### C: trabalho de host que já roda com as placas ocupadas

| us por passo | o que | sob qual trabalho de placa |
|---|---|---|
| 414 | `llama_decode_prepare` do alvo (LLAMA_DECODE_PREP) | rascunho, 625 us do primeiro compute até o fim |
| 287 deles | `pslot_diag_ubatch` (LLAMA_KPOOL_SLOT_DIAG=1, só diagnóstico, presente no comando da base, ausente da produção) | idem, escondido |
| 9785 | `llama_process` do alvo, 77 % da thread principal em espera ativa do evento do all-reduce (8,9 ms por passo) | alvo |
| 818 | catch-up (lote, lançamento) e leitura das linhas h que esperam o alvo | fim do alvo |

Perfil da thread principal (h19q, perf preso nas CPUs 16-31, 6 s, 99,6 % de CPU): espera do all-reduce 77,2 %, `ggml_backend_cuda_synchronize` 5,1 %, `cudaGraphLaunch` 2,9 %, diagnóstico de slots 2,8 %, lançamentos do all-reduce 1,3 %, cada outro grupo abaixo de 1 %. Espera em futex fora da CPU ~0,4 % (~50 us por passo, as voltas do yield).

### Onde está o resto da ociosidade

Uso pelo nvidia-smi na h19q: 91 % e 91 %, ~1 ms por passo sem kernel. Entre decodes o host explica ~0,1 ms (B mais lançamento). O resto fica dentro dos decodes: transições entre os ~80 subgrafos e kernels de all-reduce de cada placa por decode do alvo, com o host à frente das placas (ele espera o all-reduce de duas chamadas antes). Isso não é trabalho de host numa pausa. A tentativa estrutural sobre essas transições (all-reduce dentro de um grafo por decode, rodada 15) perdeu 5,8 %.

## Corridas

| corrida | binário | o que | rodada 2 (3000 tokens por agente, não comparável à base de 1500) | GPU0 | GPU1 | md5 rodada 1 |
|---|---|---|---|---|---|---|
| `full_h19p_n4` | `bin_wip_t90_ur` (marcas grossas) | rastreio + perf em todas as threads por 12 s, perf solto | 563,0 tok/s, passo 13,21 ms (perf na CPU 14 tirou 12 % da thread principal) | 83 % 201 W | 84 % 183 W | os 4 da base |
| `full_h19q_n4` | `bin_wip_t91_ur` (marcas finas, compute) | rastreio + perf nas CPUs 16-31 por 6 s a 2999 Hz | 639,7 tok/s, passo 11,68 ms | 91 % 217 W | 91 % 197 W | os 4 da base |

- md5 da rodada 1 nas duas: d885f7f1 fb480d8e 3bcdfe47 45a50448, iguais à base. Rodada 2 (3000 tokens) igual entre as duas: 0a4ba24b ac0a77ed 4946e6d0 9016918d. O rastreio não muda a saída.
- Aceitação 0,851 nas duas. Pico de VRAM 15558 MiB nas duas.
- As médias da h19q antes do perf (n=750) e com ele (n=1250) diferem em até ~15 us por intervalo. A tabela usa n=1250.
- Contadores na saída dos dois servidores como na base (`GGML_BACKEND_SYNC_SKIP_IDLE: 29976 done, 906908 skipped`, prólogo GDN 23472/23760 fundidos). Logs terminam com os contadores de saída. Nenhuma linha de erro, abort, assert ou acesso ilegal fora das benignas de sempre.

## Servidores e compilações

2 servidores, ambos do passo 1: h19p (perfil e marcas grossas) e h19q (marcas do primeiro compute de cada decode, para separar a pausa de A e B da duração do catch-up e do rascunho, e perf preso fora da CPU 14, que a h19p perturbou). Passo 2 não rodou. Compilações: t90, t91 e `build/` recompilado do HEAD (`libllama` e `libggml-cpu` iguais por cmp aos de `bin_q4_m88`, `libggml-cuda` igual ao de `bin_wip_t88`, `libllama-common` e `libllama-server-impl` com o hash do commit embutido).

## Estado final

- Fork em 7c6bb9d11, `git status --short` vazio. Nada commitado. Diff do rastreio (código da t91, que contém o da t90) em `results/multislot/impl19/host_gap_t90.patch` (aplica limpo, `git apply --check`).
- Nenhum `llama-server` rodando. nvidia-smi às 17:11: GPU0 1 MiB 0 % 57,1 W, GPU1 1 MiB 0 % 53,7 W. Nenhuma linha "NVRM: Xid" desde 16:45.
- Arquivos: este relatório, `results/multislot/impl19/` (patch, `prof_round2.sh`, `stacks.py`, `sub2.py`, dados e classificações do perf, logs de compilação), `results/multislot/full_h19p_n4.*`, `full_h19q_n4.*`, `full_server_h19{p,q}_n4.log`, `results/build_t90.log`, `results/build_t91.log`. `bin_wip_t90*` e `bin_wip_t91*` têm só o rastreio: não usar para medir velocidade.

## O que sobra (ideias, sem fonte, não medidas)

- B: soltar o fim do yield do rascunho e passar o `seq_rm` do MTP para depois do lançamento do alvo, teto 37 us por passo (0,3 %). Só uma série de corridas distinguiria.
- `LLAMA_KPOOL_SLOT_DIAG=1` no comando de medida custa 287 us de host por passo, hoje escondido sob o rascunho com folga de ~210 us. Tirá-lo do comando de medida não muda a velocidade enquanto a folga existir.
