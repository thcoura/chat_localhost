# Implementação 21: indexer com 3 a 7 tokens no caminho em bloco (2026-12-08)

Veredito: progresso não. Mudança revertida, nada commitado.
- 3 agentes, contexto cheio, rodada 2: 448,4 -> 488,5 tok/s (+8,9 %), passo 12,46 -> 11,70 ms, aceitação 0,835 -> 0,865.
  Placas na geração: base GPU0 80 % 203 W, GPU1 88 % 180 W. Candidata GPU0 85 % 199 W, GPU1 83 % 175 W.
- 4 agentes, candidata contra `full_z1prod_n4`: 635,8 -> 543,5 tok/s (-14,5 %), passo 11,95 -> 13,44 ms, aceitação
  0,826 -> 0,763. Placas: z1prod GPU0 94 % 221 W, GPU1 96 % 199 W. Candidata GPU0 83 % 206 W, GPU1 88 % 182 W.
- md5 com 4 agentes: 1 de 8 igual ao z1prod. O passo 4 do pedido falhou nos dois critérios (md5 e velocidade).
  Passo 5 (perguntas) não rodou.
- Os dois resultados não sustentam ganho do kernel. A diferença de +8,9 % com 3 agentes está fora da faixa de ~2 %,
  mas vem junto com mudança de texto e de aceitação, e com 4 agentes o sinal se inverte. O ganho esperado do
  rastreio (0,24 ms por passo) é menor que a variação do passo causada só pela mudança do texto.

## Estado das placas antes da primeira corrida
- Limite de potência: 400 W nas duas.
- Sob carga (funcional curto e prefill da base): SM 3135 / 3127 MHz e 3127 / 3120 MHz, memória 16051 MHz nas duas.
- Memória das placas livre antes de começar. Nenhum servidor de outra sessão.

## A mudança
- `results/multislot/impl18/change_t89.patch` aplicado sobre `7c6bb9d11` sem conflito, compilado como t92
  (`bin_wip_t92`, `bin_wip_t92_ur`, build 18:46:49 sem erro). Chave `GGML_CUDA_LI_RNG_SMALL=1`.
- Cópia do script de produção: `results/multislot/impl21/serve_i21.sh`. `diff` com `serve_qwen4_exp.sh`: só a linha
  `BIN=` (passa a `BIN=${BIN:-$MODELS_DIR/qwen4/bin_q4_m88}`). Precisou de `chmod +x` (a primeira tentativa
  do funcional falhou com "Permission denied" antes de subir servidor).
- Atenção: `ms_full_run.sh` põe `BIN=bin_wip_t45_ur` no ambiente antes das atribuições do chamador. Com a cópia, a
  base sem `BIN=` explícito rodaria o t45. A base foi lançada com `BIN=$MODELS_DIR/qwen4/bin_q4_m88` e o
  binário carregado foi conferido no mapa de memória do processo nas três corridas de contexto cheio.

## Contador
- Funcional curto: nb3=12 nb4=632 nb5=0 nb6=84 nb7=0 (lançamentos do host, capturas de grafo e execuções diretas).
- 3 agentes: nb3=52 nb4=152 nb5=2 nb6=120 nb7=0.
- 4 agentes: nb3=24 nb4=262 nb5=2 nb6=44 nb7=0. Com 4 agentes o caminho novo também roda nas fases com 2 ou 3
  agentes gerando (rodada 1 escalonada e entrada escalonada da rodada 2), por isso o md5 de 4 agentes pode mudar
  sem que o caminho de 8 tokens mude. O critério de md5 igual ao z1prod não isola o caminho de 8 tokens.

## md5 (8 primeiros dígitos)
| corrida | r1 p0 | r1 p1 | r1 p2 | r1 p3 | r2 p0 | r2 p1 | r2 p2 | r2 p3 |
|---|---|---|---|---|---|---|---|---|
| i21base (3, m88) | aae9b139 | 0381067a | cfb91089 | | c9101e90 | 48c6ede0 | fc5b1661 | |
| i21cand (3, t92) | 94f12eaf | e95ffb3b | c8aeb78b | | a968c5e1 | c2f55bc2 | 3e8d9beb | |
| z1prod (4, m88) | 3a3a8d6d | a4436295 | 220df7e6 | 344499a4 | 39467f55 | ecc70883 | 66c98b6e | 1790fa46 |
| i21cand4 (4, t92) | 3a3a8d6d | 870af4ed | 7ce203c5 | 71126540 | 6f6e76a2 | 85a9d0ed | c833ae3b | e31a2781 |

- 3 agentes: os 6 md5 mudam (esperado, K em meia precisão como no caminho de 8 tokens).
- 4 agentes: só r1 p0 igual. O pedido r1 p3 terminou por fim de sequência com 4 tokens (5 caracteres) no lugar de
  600 tokens no z1prod. Não avaliei se é erro de qualidade ou resposta curta legítima.

## Números completos
| corrida | prefill r1 | GPUs prefill r1 | geração r2 | passo | aceitação | GPUs geração r2 |
|---|---|---|---|---|---|---|
| i21base n3 | 8637 tok/s | 94 % 331 W / 99 % 316 W | 448,4 tok/s | 12,46 ms | 0,835 | 80 % 203 W / 88 % 180 W |
| i21cand n3 | 8637 tok/s | 95 % 336 W / 98 % 317 W | 488,5 tok/s | 11,70 ms | 0,865 | 85 % 199 W / 83 % 175 W |
| z1prod n4 (referência, 18:41) | 8423 tok/s | | 635,8 tok/s | 11,95 ms | 0,826 | 94 % 221 W / 96 % 199 W |
| i21cand4 n4 | 8559 tok/s | 95 % 333 W / 98 % 313 W | 543,5 tok/s | 13,44 ms | 0,763 | 83 % 206 W / 88 % 182 W |

Leitura:
- O passo (`predicted_ms / draft_n`) acompanha o texto. Nas corridas de 4 agentes de contexto cheio desde 14:38, com
  configurações próximas do m88, o passo variou de 11,68 a 14,33 ms (h19q 639,7, p88qa 579,9, p88gen2 573,6 tok/s).
  Uma mudança que altera a saída não pode ser decidida em ~2 % com uma corrida de cada lado.
- A base de 3 agentes no script de produção (448,4 tok/s, 12,46 ms) ficou abaixo do `full_m88n3_n3` (492,8, 11,35 ms),
  que usou o script de teste com outra lista de chaves. Não apurei a causa.
- Prefill igual nas duas corridas de 3 agentes (8637 tok/s): a chave não age no prefill.

## Servidores iniciados (4 de 5)
| servidor | por quê | resultado |
|---|---|---|
| i21func2 (t92, chave ligada, 3 pedidos de ~30K tokens) | funcional curto | 3 de 3 ok, contador não nulo, nenhum erro no log, parado com SIGINT |
| i21base n3 (m88, cópia do script) | base de 3 agentes | ok, sem Xid, parado com SIGINT |
| i21cand n3 (t92, chave ligada) | candidata de 3 agentes | ok, sem Xid, parado com SIGINT |
| i21cand4 n4 (t92, chave ligada) | passo 4, 4 agentes | ok, sem Xid, parado com SIGINT, falhou nos critérios |

A tentativa i21func (antes do `chmod +x`) não chegou a subir servidor. Nenhum travamento visto (nenhuma placa a 100 %
com ~66 W e a outra a 0 %).

## Estado final
- Árvore revertida: fork em `7c6bb9d11`, `git status --short` vazio. Patch segue em `impl18/change_t89.patch`. Cópia do
  diff aplicado em `results/multislot/impl21/applied_t92.diff` (idêntica ao patch). `build/` ficou com os objetos do
  t92: o próximo `build_t.sh` recompila `lightning-indexer.cu`.
- Nenhum servidor rodando, memória das placas livre (1 MiB cada), nenhum Xid no log do kernel desde 18:44. Nenhum
  monitor meu. Os dois leitores de placa vivos (PIDs 2373073 e 2373074, filhos de `sampler.py`) são anteriores a este
  trabalho.
- Arquivos: `results/multislot/impl21/` (cópia do script, saídas do funcional, diff), `full_i21base_n3*`,
  `full_i21cand_n3*`, `full_i21cand4_n4*`, `full_server_i21*`, `server_i21func2.log`, `bench_i21func2.jsonl`.
