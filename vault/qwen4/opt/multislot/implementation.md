# Implementação: geração com vários slots (2026-12-07, 21:00-21:42)

**Veredito: progresso sim.** Binário final `bin_wip_t45_ur` (fork e41dda02c) com `LLAMA_MTP_MERGE_MAX_SEQS=1`, temperatura 0, `/completion`, 2000 tokens: N=1 283,4 -> 283,3 tok/s (igual), N=4 637,3 -> 661,5 tok/s (+3,8 %, repetido em 665,2). Com orçamento de raciocínio no chat e também `LLAMA_RBUDGET_CANDIDATES=1`: N=1 233,6 -> 256,2 tok/s (+9,7 %), N=4 425,7 -> 563,8 tok/s (passo 13,56 -> 11,10 ms). As duas opções ficam desligadas por padrão.

Base de todas as comparações: servidor recém-iniciado, `serve_qwen4_tensor.sh` com PORT=8081 UB=512 LANES=4, a mesma sequência do `ms_bench.py` (4 pedidos sozinhos no slot 0, N=1, N=4). Uma corrida de cada, salvo onde dito.

## Mudança 1: MTP com forma estável quando há mais de uma sequência

- O que mudou: `common/speculative.cpp`, `common_speculative_impl_draft_mtp::process()`. Nova variável `LLAMA_MTP_MERGE_MAX_SEQS=K`: com `LLAMA_MTP_MERGE=1` o catch-up só é adiado para o grafo do rascunho quando o lote do alvo tem no máximo K sequências. Com mais, o catch-up é decodificado na hora (os dois decodes de forma fixa do caminho sem merge). Pares deixados por um passo anterior com merge são decodificados antes por `flush_deferred`, como já acontecia com lote de mais de 8 tokens. Padrão 0 = sem limite (comportamento antigo). O ubatch único no MTP não foi feito: a escolha em tempo de execução reaproveita dois caminhos que já existiam e já davam md5 igual.
- Commit 9e588ecef. Binário `bin_wip_t44_ur`.
- A/B (t44_ur sem e com `LLAMA_MTP_MERGE_MAX_SEQS=1`):

| | N=1 tok/s | passo | GPU0 | GPU1 | N=4 tok/s | passo | GPU0 | GPU1 |
|---|---|---|---|---|---|---|---|---|
| base | 283,4 | 6,91 ms | 88 % / 167 W | 87 % / 158 W | 637,3 | 11,75 ms | 80 % / 182 W | 82 % / 173 W |
| opção | 283,3 | 6,91 ms | 80 % / 170 W | 90 % / 160 W | 661,5 | 11,30 ms | 80 % / 188 W | 83 % / 178 W |
| opção, repetida no t45 (base do item 4) | 283,3 | 6,91 ms | 87 % / 167 W | 92 % / 158 W | 665,2 | 11,25 ms | 83 % / 186 W | 86 % / 177 W |

  O ganho de N=4 (+3,8 % e +4,4 %) fica acima da faixa da base entre servidores novos (616,6 a 643,0) e repete o +3,1 % do merge desligado (662,7). N=1 sem mudança, como esperado (o caminho é o mesmo).
- md5: os 9 pedidos idênticos entre base e opção (sozinhos a90c7e81, d7aaf24d, 281ae631, 03692c79, N=4 9fc9a083, b3094ac1, 34a6874f, 44672185), e iguais aos das corridas da medição de hoje com o mesmo histórico.
- 977K com a opção (3000 tokens, temperatura 0): prefill 9058,7 tok/s, geração 262,0 tok/s, md5 cc7e71c4 (referência), 300-700K GPU0 98 % / 351 W, GPU1 100 % / 335 W, pico 15520 MiB. A primeira tentativa falhou com HTTP 500: o log mostra 3 tarefas de terceiros (slots 1, 2 e 3, 0:59 do servidor) com prompts grandes processados, que estouraram o contexto de 1M. Eram os POSTs enviados por engano pelo outro subagente. O aviso do coordenador dizia que todos tinham recebido 503, mas neste servidor três foram aceitos e processados. Repeti a medida, e o log da repetição tem 1 só tarefa.
- state_func (`FVAR=LLAMA_MTP_MERGE_MAX_SEQS FVALS="1 0"`, merge ligado, rascunho por rejeição): 14 respostas idênticas entre ligado e desligado, iguais às da corrida das 15:09. Os logs dos dois servidores têm 13 tarefas cada, nenhuma de terceiros. O teste regrava `prompts/slot_save/state_func_{1,0}.bin`, como sempre faz.
- Conferência de pedidos de terceiros (aviso do coordenador): `server_c1_base.log` e `server_c1_cand.log` têm 9 tarefas cada, exatamente as do `ms_bench`. As A/B não foram afetadas.

## Mudança 2: orçamento de raciocínio sem o vocabulário inteiro fora do FORCING

- O que mudou: `common/sampling.cpp`. Em `common_sampler_init`, `LLAMA_RBUDGET_CANDIDATES=1` faz `common_sampler_candidates_need` ignorar o amostrador do orçamento (a gramática, inclusive a preguiçosa, continua desligando os candidatos). Em `common_sampler::set_logits`, se o orçamento estiver no estado FORCING, usa o vocabulário inteiro (o mesmo caminho de antes, então os tokens forçados saem como antes). Nos estados IDLE, COUNTING, WAITING_UTF8 e DONE o amostrador do orçamento não mexe nos logits e os candidatos top-64 por placa valem. Padrão desligado.
- Rascunho por rejeição: no FORCING o alvo vê o vocabulário inteiro com tudo em -inf menos o token forçado, igual a antes. Fora dele a lista depois de `top_k` é a mesma do caminho sem orçamento que a produção já usa. Gramática preguiçosa: sem mudança (a gramática zera `cand_need`).
- Commit e41dda02c. Binário `bin_wip_t45_ur`.
- A/B (t45_ur com `LLAMA_MTP_MERGE_MAX_SEQS=1`, chat, `reasoning_budget_tokens` 28672, que não se esgota em 2000 tokens):

| | N=1 tok/s | passo | GPU0 | GPU1 | N=4 tok/s | passo | GPU0 | GPU1 |
|---|---|---|---|---|---|---|---|---|
| base | 233,6 | 7,73 ms | 79 % / 160 W | 86 % / 149 W | 425,7 | 13,56 ms | 72 % / 165 W | 75 % / 152 W |
| base, 2ª corrida | 234,4 | 7,71 ms | 77 % / 158 W | 77 % / 148 W | 431,7 | 13,37 ms | 74 % / 165 W | 78 % / 156 W |
| opção | 256,2 | 7,05 ms | 86 % / 170 W | 75 % / 157 W | 563,8 | 11,10 ms | 79 % / 188 W | 90 % / 178 W |
| chat sem orçamento (referência) | 256,3 | 7,05 ms | 88 % / 163 W | 89 % / 155 W | 562,3 | 11,13 ms | 78 % / 180 W | 78 % / 172 W |

- md5 e o que mudou na saída:
  - Pedido sozinho: idêntico com e sem a opção (4 sozinhos e N=1, mais o teste do orçamento de 300).
  - N=4: a base antiga (vocabulário inteiro) dá um texto repetível (2 corridas, md5 iguais, mesmo com outra ordem de chegada), e a opção dá outro. Os textos divergem cedo (caractere 9 a 229). O texto da opção é exatamente o dos mesmos pedidos sem orçamento (fcc93a15, 49d606b8, e6993b0c, 69685258). Ou seja: com a opção, um pedido com orçamento sai igual ao mesmo pedido sem orçamento até o FORCING. O caminho antigo com 4 slots é que diverge do caminho sem orçamento.
  - Um build de diagnóstico (`bin_wip_t46_ur`, não commitado, código removido) comparou em cada linha amostrada os top-20 dos candidatos com os top-20 do vocabulário inteiro (valores e ordem): 18500 linhas, 0 diferenças, 0 empates. Esse build, 4 vezes mais lento, repetiu exatamente os md5 da opção. A divergência de N=4 não vem da escolha do token nem do tempo. O mecanismo que faz o caminho antigo com 4 slots dar outro texto não foi identificado.
  - Por isso a opção fica desligada: com 4 slots ela muda a saída em relação ao comportamento antigo com orçamento, embora fique igual à saída sem orçamento.
  - O tok/s de N=4 compara textos diferentes. O passo (13,56 -> 11,10 ms) é a medida mais segura.
- Mensagem forçada (`budget_func.py`, orçamento 300, a mensagem pedida): nas três corridas (base, opção, diagnóstico) e na de referência, os 6 pedidos (1 sozinho, 4 simultâneos, 1 com temperatura 0,8 e semente 42) terminam o raciocínio exatamente com a mensagem e trazem resposta depois (2879 a 3131 caracteres). Base e opção diferem em 2 dos 6 (conteúdo do p1 dos 4 simultâneos e o de temperatura 0,8). Esses 2 coincidem com os da corrida de referência, que rodou o teste com o caminho antigo depois do N=4 sem orçamento. A diferença vem do histórico do servidor (células que o N=4 deixou no KV), não do amostrador.
- 977K com as duas opções: prefill 9102,5 tok/s, geração 261,5 tok/s, md5 cc7e71c4, 300-700K GPU0 98 % / 350 W, GPU1 100 % / 335 W, pico 15520 MiB.
- state_func (`FVAR=LLAMA_RBUDGET_CANDIDATES`): 14 respostas idênticas. O teste usa `/completion` sem orçamento, então não exercita a opção. Só confirma que nada mais muda.

## Item 3: trabalho de GPU que cresce de 2 para 8 tokens por passo

Rastreio por nó (`nsys --cuda-graph-trace=node`), janela de ~0,66 s, t45_ur com a mudança 1. Passos contados pelos kernels `top_k_sample_finish` (2 por passo, conferido com `flash_attn_ext`: 11 por passo com N=1 e 12 com N=4, um decode a mais do MTP). N=1: 95 passos. N=4: 51 passos. Serve só para a parte de cada kernel: o rastreio por nó infla os tempos. Soma de kernels por passo na GPU0: 6817 -> 10970 us (+4153). Na GPU1: 6667 -> 10523 us (+3856).

| kernel (GPU0) | N=1 us/passo | N=4 us/passo | delta |
|---|---|---|---|
| matmul densas Q8_0: `mul_mat_vec_q` Q8_0 (2 col.) -> `mul_mat_q_few` Q8_0 (291 por passo) + `mul_mat_vec_q` Q8_0 (8 col., 122 por passo) + `quantize_mmq_few_q8_1` | 1899 | 1652 + 727 + 543 = 2922 | +1023 |
| experts do MoE, `mul_mat_vec_q_moe` (Q4_K, IQ3_S, IQ4_XS, continuam no mmvq) | 803 | 2024 | +1221 |
| all-reduce, kernel `ggml_cuda_ar_kernel` (inclui a espera pela outra placa) | 580 (7,0 us cada) | 1355 (16,1 us cada) | +775 |
| roteador F32: `mul_mat_vec_f` -> `mul_mat_f` + dot/reduce/silu | 223 | 406 + ~110 | +290 |
| estados GDN, `gated_delta_net_cuda` | 128 | 299 | +171 |
| atenção, `flash_attn_ext_f16` + máscara KV max + top-k de linhas | 362 | 568 | +206 |
| indexer (`lightning_indexer_kernel_key` -> `_tile`) | 42 | 94 | +52 |
| cabeça de saída Q6_K (mmvq 2 col. -> mmq_few) | 431 | 436 | +5 |

O que isso implica:
- As três maiores parcelas são os experts do MoE (+1,2 ms, mais experts distintos lidos com 8 tokens, sem troca de kernel), as matmuls densas Q8_0 (+1,0 ms) e o all-reduce (+0,8 ms na GPU0, +0,5 ms na GPU1).
- As Q8_0 densas saem do mmvq a partir de 5 colunas: o limite `ggml_cuda_mmq_few_min_ncols` vale 5 para Q8_0, ajustado numa RTX 5090 (`mmq-few.cu`). Com 8 tokens, 291 delas vão para o `mul_mat_q_few` com a quantização à parte (1,74 us por chamada). As 122 que continuam no mmvq custam ~6,0 us cada. Pôr as Q8_0 no mmvq até 8 colunas pode valer ~0,3-0,5 ms por passo (inferência). Troca o kernel e a ordem da soma, então muda a numérica: só descrevo, não testei.
- A cabeça de saída não cresce. Os experts são leitura de memória inerente ao lote. O all-reduce é latência do caminho P2P com 8 linhas.
- Nenhuma alavanca barata com a mesma numérica apareceu. Nada foi testado no item 3.

## Item 4: captura imediata nos degraus de n_kv (só ambiente)

`LLAMA_GRAPH_CAPTURE_ON_CHANGE=4` no lugar de 64, com a mudança 1, t45_ur. O script de teste exporta o valor fixo, então usei uma cópia, `results/multislot/serve_tensor_capture.sh`, que só troca essa linha por `${CAPTURE_ON_CHANGE:-64}`. Base 64 contra 4: N=1 283,3 -> 283,6 tok/s (87 % / 167 W, 92 % / 158 W -> 88 % / 169 W, 87 % / 160 W). N=4 665,2 -> 657,4 tok/s (83 % / 186 W, 86 % / 177 W -> 89 % / 193 W, 91 % / 182 W). md5 idênticos. Sem ganho (-1,2 % em N=4, dentro do ruído). Descartado.

## Estado final

- Binários: `$MODELS_DIR/qwen4/bin_wip_t44{,_ur}` (mudança 1), `$MODELS_DIR/qwen4/bin_wip_t45{,_ur}` (mudanças 1 e 2, o final), `$MODELS_DIR/qwen4/bin_wip_t46{,_ur}` (diagnóstico, código não commitado, não usar).
- Fork `$MODELS_DIR/qwen4/llama-p2p`: HEAD e41dda02c (9e588ecef, e41dda02c sobre 01ab639d1), árvore limpa, nada enviado. A pasta `build/` está compilada com o diagnóstico do t46. O próximo build recompila `sampling.cpp`.
- Nenhum servidor meu rodando, nenhum nsys. nvidia-smi às 21:42: GPU0 1 MiB, 0 %, 58 W. GPU1 1 MiB, 0 %, 55 W. Nenhuma linha "NVRM: Xid" no log do kernel desde 21:00. Nenhuma queda nem travamento. `pin_server.sh` (PID 8376) intacto.
- Anomalia: os pedidos do outro subagente derrubaram a primeira medida de 977K da mudança 1 (HTTP 500 por contexto estourado, ver acima). Medida repetida.
- Sobrou `results/multislot/.nsys_tmp/` (temporários do nsys, não apagados).
- Scripts e dados em `$MODELS_DIR/qwen4/results/multislot/`: `impl_c1_ab.sh`, `impl_c1_reg.sh`, `impl_c1_reg2.sh`, `impl_c2_ab.sh`, `impl_c2_r2.sh`, `impl_c2_check.sh`, `impl_c2_nobud.sh`, `impl_c2_reg.sh`, `impl_c4_ab.sh`, `nsys_kern.sh`, `kern_share.py`, `kern_cmp.py`, `kern_share_n{1,4}.txt`, `kern_cmp_gpu{0,1}.txt`, `nsys_kern_n{1,4}.{nsys-rep,sqlite}`, `serve_tensor_capture.sh`, os `.out`, os `bench_c*.jsonl` e os `server_c*.log`. Teste do orçamento: `$MODELS_DIR/qwen4/opt/multislot/budget_func.py` (saídas `budget_func_c2_*.jsonl`). Linhas de 977K em `results/pp977.txt`. state_func em `results/state_func.txt`.
- Para usar: `LLAMA_MTP_MERGE_MAX_SEQS=1` (com `LLAMA_MTP_MERGE=1`), e com orçamento de raciocínio `LLAMA_RBUDGET_CANDIDATES=1`. A produção não foi tocada.
