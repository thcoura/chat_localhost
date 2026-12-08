# Implementação 17: fusões do GDN do PR 33868 (2026-12-08)

Veredito: progresso sim. 4 agentes gerando com contexto cheio (~977K somados), rodada 2: 618,9 -> 634,5 tok/s (+2,5 %),
passo 12,07 -> 11,77 ms, GPU0 96,8 % 214,2 W -> 86,4 % 212,5 W, GPU1 97,0 % 194,2 W -> 89,4 % 193,9 W, pico de VRAM
15556 MiB nas duas (igual). Os 8 md5 iguais aos da base. Um pedido de 977K: prefill 9056,0 -> 9070,8 tok/s, geração
267,3 -> 274,4 tok/s (+2,7 %), md5 cc7e71c4.

O ganho de +2,5 % fica pouco acima da faixa de ~2 % entre duas corridas da base. Três medidas da mesma corrida concordam
(janela 618,9 -> 634,5, soma do servidor 607,5 -> 622,9, vão total 554,1 -> 568,3) e a geração de um pedido subiu
na mesma proporção. Os 0,30 ms por passo batem com a ordem de grandeza dos kernels retirados (cerca de 9 lançamentos a
menos por camada GDN e por placa, 30 camadas). O uso das placas caiu de ~97 para 86-89 %: o trabalho da GPU por passo
diminuiu e a parte do host não mudou, então a parte ociosa da placa cresce. Os watts ficaram iguais.

## Se as fusões podem disparar no fork (antes de escrever código)
- O PR aplica sem conflito no fork (`git apply --check`): `gated_delta_net.cu`, o replay, `ggml_cuda_try_gdn_cache_fusion`
  e os kernels SSM_CONV são os mesmos do upstream. A mensagem do upstream cita o qwen4exp.
- Conv: o alvo tem `rs_replay` (n_rs_seq 1 com MTP), então `build_conv_state_at` vai para `build_conv_state_replay`.
  `LLAMA_CONV_NO_CONT` fica desligado na configuração medida, então existe o CONT(TRANSPOSE) que a fusão espera. O estado
  vem do cache (`build_rs` com `from_cache`), então a janela lida e a gravação têm o mesmo endereço. A conv curta da PLE
  não usa SSM_CONV e não casa.
- Prólogo: q e k passam por `build_gdn_l2_norm` (RMS_NORM + SCALE), beta por SIGMOID, o gate por ADD, SOFTPLUS e MUL.
  `op_softplus`, `op_sigmoid` e o `rms_norm_f32` vetorial de 32 threads do fork têm a mesma aritmética que o kernel copia.
- Split por tensor: o backend meta repassa `graph_optimize` ao CUDA sobre o grafo inteiro e monta os grafos de cada placa
  na mesma ordem de nós (com os use_counts copiados). Dentro da camada GDN não há all-reduce (só depois de `ssm_out`).
- As fusões do próprio fork (SCALE+SILU, inkling2, SSM_CONV+SILU) são tentadas antes ou depois do ponto de entrada novo
  sem consumir os nós da cadeia. Confirmado pelos contadores: nenhuma recusa por ligação, tipo ou sobreposição.

## O que mudou no código (fork, dois commits, chaves desligadas por padrão)
- `f593be488` CUDA: GGML_CUDA_SSM_CONV_STATE (conv state + SSM_CONV + SILU num kernel, `ssm-conv.cu/.cuh`, `fusion.cu`).
- `7c6bb9d11` CUDA: GGML_CUDA_GDN_PROLOGUE (prólogo dentro do `gated_delta_net_cuda`, `gated_delta_net.cu/.cuh`, `fusion.cu`).
- Diferenças em relação ao upstream: cada fusão atrás da sua chave (sem a chave nem a junção no graph_optimize nem a
  busca no try_fuse rodam), contadores de disparo, recusa com motivo e junção (W nos 3 primeiros eventos, a cada 20000
  e na saída), exigência a mais de alinhamento de 16 bytes nas saídas do RMS_NORM. Os testes do test-backend-ops do PR
  não foram trazidos.
- Com as chaves desligadas o código executado é o de antes (as duas funções de junção e as buscas novas não rodam).
- O `build/` foi recompilado do HEAD: `libggml-cuda`, `libllama` e `libggml-cpu` iguais por cmp aos de `bin_wip_t88`.

## Contadores
| corrida | prólogo fundido | prólogo recusado | conv fundida | conv recusada | cadeias juntadas |
|---|---|---|---|---|---|
| funcional curta | 1102 | kernel_not_recurrent 240 | 1282 | shape 60 | 1350 + 1350, 0 não juntadas |
| decisão g17 | 22854 | kernel_not_recurrent 66432 | 23154 | shape 66132 | 49110 + 49110, 0 não juntadas |
| 977K um pedido | 240 | kernel_not_recurrent 22620 | 300 | shape 22560 | 12270 + 12270, 0 não juntadas |

As contagens são por captura de grafo CUDA (o try_fuse não roda na reexecução de um grafo capturado). As recusas são
todas dos ubatches de prompt: no prólogo o kernel em blocos roda ali (desenho do upstream), na conv o ubatch passa de
32 tokens por sequência.

## Corridas (4 servidores, limite 5)
| servidor | por quê | resultado |
|---|---|---|
| func_on (8081, ctx 64K, chaves ligadas) | funcional: sobe, gera, contadores | md5 3545bfd3 num pedido, 4 pedidos simultâneos ok, contadores acima, log sem erro |
| func_off (mesmo binário, chaves desligadas) | A/B curto do md5 antes de gastar a corrida cheia | md5 3545bfd3 igual. Os md5 dos 4 simultâneos diferem nas duas, mas ali a ordem de chegada não é fixa, então não decidem nada |
| full_g17_n4 | decisão, comando do pedido com as duas chaves | ver veredito, 8/8 md5, sem Xid, servidor parado |
| s977_l3_s1x_i3_g17 | pedido único de 977K, mesma fila da referência i14c (impl3_q977.sh, -t 1 -tb 1) | md5 cc7e71c4, prefill 9070,8, geração 274,4 |

Erro meu no primeiro funcional: o `wait` do script também esperava o servidor. Os pedidos já tinham terminado. Parei o
servidor (que eu tinha iniciado) com SIGINT e corrigi o script antes do segundo.

## Números por placa
- Decisão, rodada 2, geração: base GPU0 96,8 % 214,2 W, GPU1 97,0 % 194,2 W -> nova GPU0 86,4 % 212,5 W, GPU1 89,4 % 193,9 W.
- Decisão, rodada 1 (prefill dos 4): 6748,3 -> 6762,6 tok/s, uso 78/87 % -> 77/86 %, mesmos watts.
- 977K um pedido, prefill: 50-300K GPU0 98 % 349 W GPU1 100 % 332 W, 300-700K 98 % 352 W / 100 % 339 W, 700-977K 97 % 323 W / 99 % 305 W
  (i14c: 98 % 349 W / 100 % 330 W, 98 % 351 W / 100 % 338 W, 96 % 320 W / 97 % 302 W). Geração GPU0 ~94 % 209 W, GPU1
  ~95 % 185 W (i14c: 95 % 205 W, 93 % 180 W). Pico de VRAM 15544 MiB (igual).

## Estado final
- Fork em `7c6bb9d11`, árvore limpa, nada enviado. Binário a usar: `$MODELS_DIR/qwen4/bin_wip_t88_ur` com
  `GGML_CUDA_GDN_PROLOGUE=1 GGML_CUDA_SSM_CONV_STATE=1` somadas às chaves da base. Produção não tocada.
- Nenhum servidor rodando, memória das GPUs livre, nenhum Xid no `journalctl -k` desde 14:20.
- Arquivos: `results/multislot/impl17/` (patch do upstream, diff medido `t88_tree.diff`, cópias dos arquivos finais em
  `final/`, mensagens dos commits, scripts e logs do funcional, `cmp.py`, logs de build), `results/multislot/full_g17_n4.*`,
  `full_server_g17_n4.log`, linha `_i3_g17` em `results/pp977.txt` e `results/server_pp977_s977_l3_s1x_i3_g17.log`.
- Não medido: a parte de cada fusão sozinha (uma só corrida de decisão para as duas, como pedido).
