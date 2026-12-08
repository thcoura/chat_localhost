# F0. Inventário: o que o fork já tem das correções do llama.cpp e de forks (2026-12-07)

Levantamento por subagente, só leitura, no estado commitado do fork (HEAD e41dda02c, base v1.1.1-83). Fatos da web
vêm de leitura por ferramenta que resume a página.

Veredito: dos itens do upstream só dois faltam e ainda podem ajudar: a forma na chave do cache de grafos CUDA
(PR 31004, para F2.4) e o kernel do indexer em blocos (PR 33993), este só se a geração cair em lotes de 3 a 7 tokens.
O ganho maior para F1 vem dos forks de servidor (orçamento de prompt por passo). Para F8 o fork já tem a opção.

| item | status no fork | evidência (HEAD) | recomendação | benefício pela fonte | risco para a saída |
|---|---|---|---|---|---|
| PR 32519, indexer só com os grupos das sequências do lote | presente | 6792507b7, `n_pool_ub` em src/llama-memory-hybrid-idx.cpp:480 | não portar, seguir com F2.3 | 4 x 32k: 14,42 -> 13,48 ms. Com os 4 slots no lote ainda pontua os grupos dos 4 | nenhum |
| PR 32520, slot ocioso atrasava o ativo | presente | 5b1ba66b5, ggml/src/ggml-cuda/fattn-vec.cuh:19 | não portar | 7,97 -> 3,02 ms | nenhum |
| PR 29510, `kv_rows` | presente | 1b6935b22, 74101b3cd | não portar | já na base | nenhum |
| PR 31391, pausa na troca de slot | presente | 740251a92 | não portar | 824 -> 85 ms. A pausa de F6 tem outra causa | nenhum |
| PR 33007, seleção por listas de linhas | equivalente próprio, com ordem determinística | 5ec59d253, 8d0e22453, a06f6b241 | não portar | já incorporado | nenhum |
| PR 33993, kernel do indexer em blocos | parcial | lightning-indexer.cu:350, 1358, 1375: até 2 tokens por chave, 8 tokens em bloco, 3 a 7 no vetorial | avaliar só se houver lotes de 3 a 7 tokens | 3,49x no kernel, em outra GPU, com K f32 | muda o md5 de vários agentes |
| PR 33873, pular o indexer com poucos grupos | ausente | qwen4exp.cpp:1209 | não portar | só age até ~2K tokens | não se aplica |
| PR 31004, cache de grafos CUDA por forma | equivalente próprio, sem a forma na chave | ggml-cuda.cu:3281-3288, 3926-3930, 3975-4005 | avaliar para F2.4 | +0,15 % na geração comum, +3,7 a +5,2 % em outro caso | nenhum na numérica, mais executáveis na VRAM |
| PR 31156, arenas de grafos | equivalente próprio | LLAMA_LANE_REUSE, GGML_META_SLOT_CACHE | não portar | não vale com `-sm tensor` | nenhum |
| PRs 32065 e 31533, matmul de poucas linhas | presente | 8777c0c83, 0fb8f1577. MoE no caminho rápido até 8 tokens. Densas: tabela ajustada numa RTX 5090 (Q8_0=5) em mmq-few.cu:1531-1541 | não portar. F4.2 é reajuste local | 1,07x com 8 tokens foi atribuído a ruído | F4.2 muda a numérica, exige a QA de 977K |
| PR 25919, amostragem com orçamento de raciocínio | equivalente próprio | e41dda02c | prioridade baixa | ~5 % | muda o texto com temperatura acima de 0 |
| Forks de escalonamento (Piggidragon 24 e 25, tultr 4, CambrianTech 69, wguerlich) | ausente | server-context.cpp:3856, 4001, 3426, 4465 | portar o orçamento de prompt por passo (F1.2) e a ordem com envelhecimento (F1.3) | Piggidragon 24: geração 1,7 -> 11,1 tok/s e prompt 841 -> 393 com limite 64 | muda as fronteiras dos lotes, md5 só com o mesmo histórico |
| Limite por slot no cache compartilhado | presente, desligado | 18443257a, common/arg.cpp:1641-1647, server-context.cpp:1487-1503 | `--kv-unified-per-slot` resolve o estouro, mas limita cada agente | 4 x 262144 = 1048576 | nenhum |

Notas:
- F1.3: a ordem "menos tokens restantes primeiro, com envelhecimento após 8 voltas" está no Piggidragon PR 25. O PR 69
  da CambrianTech só gira o ponteiro de percurso, com cache não unificado. O plano tinha atribuído ao PR 69.
- O PR 25 inteiro (segundo contexto para o prefill) exige cache não unificado e ~170 MiB por placa. Não cabe como está.
- O orçamento de prompt deve ser múltiplo de `-ub 512` para as lanes continuarem se sobrepondo.
- Com 4 agentes e MTP o lote de geração tem 8 tokens e já usa o bloco de 8 do indexer. Lotes de 3 a 7 só aparecem com
  2 ou 3 agentes, ou sem MTP. Por isso o PR 33993 fica como "avaliar".
- F2.4: incluir a forma (`nodes[0]->ne`, número de nós) na chave em ggml-cuda.cu:3281 e limitar o mapa. O ganho depende
  de quanto dos 55 % de passos remontados é troca de forma só no CUDA. Medir com GGML_CUDA_GRAPH_STATS antes.
- F8, o que acontece hoje no estouro (`-c 1048576 -np 4 --kv-unified`, sem limite por slot): a admissão não recusa
  nada (cada slot aceita até 1M). No estouro o servidor esvazia os slots ociosos, reduz o lote até 1 e então TODOS os
  slots em processamento recebem "Context size has been exceeded." (HTTP 500), o cache de todos os agentes é apagado e
  todos têm de refazer o prefill (server-context.cpp:4729-4760, 3671-3673).
- F6, hipótese sem medida: na troca de pedido o servidor salva de forma síncrona o estado inteiro do slot que sai
  (`update_prompt_cache`, server-context.cpp:1860-1866, `prompt_save` em 355-385).
- Não determinado: quantos tokens o indexer recebe por passo com 2 e 3 agentes, e se a amostragem no backend roda por
  padrão com split por tensor.
