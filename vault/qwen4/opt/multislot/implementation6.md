# Implementação, rodada 6 (etapa D): ordem entre lanes e vazamento em contexto cheio (2026-12-08 02:12 a 02:35)

Veredito: progresso não no desempenho. Cenário inalterado (base = novo, nenhum código mudou): agente gerando durante o prefill de outro 23,2 tok/s, prefill de quem chega 6258 tok/s, GPU0 91 % 288 W, GPU1 99 % 266 W. O item 1 está bloqueado por uma dependência real, não por artefato. O teste de vazamento em contexto cheio deu P0 idêntico bit a bit entre B1 e B2 nas três comparações (sequencial, concorrente, concorrente com temperatura 0,8).

Binário de todas as medidas: `bin_wip_t64_ur`, `serve_qwen4_tensor.sh` (PORT=8081 UB=512 LANES=4) com o conjunto recomendado.

## Item 1: ordem entre lanes pelo tensor de KV de cada camada

Resultado: a relaxação não se aplica. O ubatch de geração contém tokens da sequência que faz prefill, então a espera da geração pelo prompt da outra lane é dependência real de dados.

Leitura do código:
- `src/llama-batch.cpp:735-765`: `split_equal` junta no primeiro ubatch todos os conjuntos de sequências do lote, inclusive a que faz prefill. `:787-817`: avança um token por sequência por rodada até a menor acabar. As sequências gerando têm 2 tokens (amostrado e rascunho), logo o primeiro ubatch é 3 x 2 de geração mais 2 tokens do prompt de D. Chamado com KV unificado em `src/llama-memory-hybrid-idx.cpp:261`.
- `tools/server/server-context.cpp:4164-4185`: o teto `LLAMA_SERVER_GEN_PROMPT_UB` é `k*n_ubatch + n_gen_min` justamente porque "the split puts that many tokens of every sequence, prompts included, in the first ubatch". Evidência guardada: no rastreio `results/multislot/arrfixubt_ubt.txt` (k=3) os ubatches de prompt do lote misto têm 512 tokens e a iteração leva 1538 = 3 x 512 + 2, os 2 restantes estão no ubatch pequeno da lane 0.
- Cadeia por camada L, iteração i: prompt(i) de D na lane 1..3, depois geração(i+1) na lane 0 com os tokens p, p+1 de D (precisa do estado GDN de D e das linhas de KV, indexador e pools de D escritas por prompt(i) na camada L), depois prompt(i+1) de D (precisa do estado de D depois dos 2 tokens). Cada elo é mesma sequência. A ordem por tensor (`ggml/src/ggml-backend-meta.cpp:3126-3158` monta os toques por tensor raiz, `:3458-3484` espera o último toque de cada outra lane) coincide aqui com a dependência real camada a camada. Não há espera sobrando para tirar sem mudar valores.
- Por que só ~2 ubatches de prompt em voo: o host só monta geração(i+1) depois de amostrar geração(i), que termina logo depois de prompt(i-1) (vai atrás dele camada a camada). prompt(i+1) é lançado junto com geração(i+1). Cada ubatch de prompt fica em voo por cerca de 2 iterações, então há 2 ao mesmo tempo (inferência pela cadeia, coerente com 82 ms por iteração medidos na rodada 5).
- Conclusão: a premissa "geração de A, B, C não precisa esperar prompt de D" não vale com a composição atual dos lotes, porque o ubatch de geração é de A, B, C e D. Com composição idêntica (exigida para md5 idêntico), o DAG de dependências é o mesmo e a ordem atual já é a mínima.

O que teria de mudar para a sobreposição existir (nada disso foi feito):
1. Composição do lote: o ubatch de geração sem tokens de prompt. Por exemplo uma variante do `split_equal` que deixa fora do ubatch de várias sequências as que têm mais de n tokens restantes, ou geração e prompt em dois `llama_decode` (é o que o Piggidragon PR 25 faz com um segundo contexto). Efeito na saída: ubatch de geração de 6 tokens em vez de 8 (outro caminho de kernel nas Q8_0 densas e no MoE, limiares de 5 e 6 colunas) e pedaços de prompt de D deslocados em 2 tokens. Os md5 mudam por construção (classe i). Só se compara ligado contra ligado, o que não atende o aceite desta rodada.
2. Ordem por sequência no meta: `lane_last_touch` guarda um só subgrafo por tensor e por lane (`ggml-backend-meta.cpp:3480-3483`). Pular a espera do último toque de uma lane pula também os toques mais antigos dela, que podem ser da mesma sequência. Precisaria de último toque por (tensor, conjunto de sequências) e de uma máscara de sequências por grafo passada pelo `llama_context` (API nova em cabeçalho próprio).
3. Linhas compartilhadas que não pertencem a células de uma sequência:
   - Linhas de preenchimento da tabela compacta de pools: N_PAD = 8192 linhas depois das reais, comuns a todas as sequências (`src/llama-memory-hybrid-idx.h:86`, `:208`). `kpool_slot` numera essas linhas a partir de 0 em todo ubatch (`llama-memory-hybrid-idx.cpp:993-995`), e um pool novo sem vaga real é ESCRITO nelas (`pslot_diag_ubatch`, `:584-587`, contador `n_pad_write`). Duas lanes em paralelo escreveriam e leriam a mesma linha com chaves de sequências diferentes, o que muda pontuação (não é entrada mascarada). Um ubatch que usa linhas de preenchimento teria de contar como toque em todas as sequências.
   - Linha sentinela n_kv (`:1310-1311`, `:1513`): os pools de preenchimento leem a linha n_kv do armazenamento K. Essa célula pode ser escrita pelo ubatch da outra lane (alocado acima). É leitura de entrada mascarada, independente do valor se ele for finito.
   - `devtab_sync` (`:639-666`): `ggml_backend_tensor_set` síncrono do host nas linhas da sequência, fora da ordem por eventos das lanes. Linhas por sequência, então é questão da mesma sequência, não entre sequências.
   - `h_nextn_dev` (`src/llama-context.cpp:1785`): um tensor para todos os ubatches, indexado pela linha do lote. Não conferi se as faixas de linhas são sempre disjuntas entre ubatches de lanes diferentes.
4. Teto de prompt por iteração: com a geração independente o host faria iterações a cada ~12 ms e enfileiraria ubatches de prompt mais rápido do que eles terminam. O teto teria de virar limite de profundidade de fila por lane.

Chave, commit, números: nenhum. Código do fork não mudou. Corridas de GPU: 0.

## Item 2: teste de vazamento em contexto cheio (O7)

Sequência (scripts `results/multislot/leak_full.py` e `leak_full_run.sh`): um servidor novo por variante de B, a mesma sequência de pedidos nos dois, só o texto de B muda. Cada passo do servidor B1 é comparado com o mesmo passo do servidor B2, porque o histórico dos dois difere só no conteúdo de B.
- B1 e B2: 200000 ids cada, fatias distantes de `ctx1m/context.txt` (caracteres 1000000 e 2200000), 884 de 200000 posições com o mesmo id, slot 1, `ignore_eos`. P0: 200019 ids (fatia inicial do mesmo arquivo + pedido de resumo), slot 0, `cache_prompt` falso (prefill completo em todo passo), 64 tokens, `n_probs` 20.
- Passo seq: B novo, 64 tokens, terminado. Depois P0, temperatura 0.
- Passo conc: B de novo com `cache_prompt` (reprocessou 4 tokens), 1600 tokens. P0 sai quando B entregou 64 tokens. B gerou durante todo o P0 (B no token 864 e 913 quando P0 terminou).
- Passo conc8: igual ao conc com temperatura 0,8 nos dois, semente 1234 em P0 e 42 em B (B no token 840 e 879 no fim de P0, P0 enviado no token 64 e 65 de B).

| passo | P0 com B1 | P0 com B2 | texto e ids | 64 x 20 logprobs | B1 / B2 (devem diferir) |
|---|---|---|---|---|---|
| seq, temperatura 0 | 6d8d960e | 6d8d960e | idênticos | idênticos bit a bit, máx abs dif 0 | d371a1a8 / ea7a8cf1 |
| conc, temperatura 0 | baf6c470 | baf6c470 | idênticos | idênticos bit a bit, máx abs dif 0 | 2f4bc335 / 4219fb13 |
| conc8, temperatura 0,8 | 49e8d56a | 49e8d56a | idênticos | idênticos bit a bit, máx abs dif 0 | 1fbb81b3 / 0bc0aac4 |

Resultado: com 200K tokens de outra conversa no cache, terminada ou gerando durante o prefill e a geração de P0, e com temperatura 0,8, o conteúdo dela não chega a P0. Nenhuma diferença de tamanho algum. Os três P0 diferem entre si (posição e momento da outra conversa e a temperatura), como no teste curto: isso é geometria e composição de lote, não conteúdo.

O que ainda não cobre: dois prompts de slots diferentes no mesmo ubatch (aqui o prompt de P0 se misturou só com tokens de geração de B), mais de duas conversas, 1M somado (400K aqui), o chat com orçamento de raciocínio, um só par de textos B e um só P0, o caminho sem `n_probs` (com `n_probs` o amostrador pode usar outro caminho).

Medido de passagem (200K, 2 servidores): prefill sozinho com B residual 9309 e 9348 tok/s, GPU0 97 % 334-349 W, GPU1 100 % 325-331 W. Prefill com 1 agente gerando 6635 e 6681 tok/s, GPU0 88 % 265-275 W, GPU1 98 % 250-253 W, o agente gerando a ~26-28 tok/s (800 e 849 tokens durante os ~30,7 s de P0). Pico de VRAM 15552 MiB. Nenhum Xid.

Corridas de GPU: 2 (um servidor por B, ~2 min cada).

## Itens 3 e 4

- Item 3: nada (o item 1 não mudou código).
- Item 4: pulado pela regra do pedido. O binário base já está validado (rodada 5).

## O que ainda limita, em ordem

1. Cadeia real pelo token de prompt dentro do ubatch de geração mais a volta do host para amostrar: iteração de 82 ms, ~2 ubatches de prompt em voo. Medido: 6258 tok/s com 3 gerando (GPU0 91 % 288 W, GPU1 99 % 266 W) e 6635-6681 com 1 gerando (88 % 265-275 W, 98 % 250-253 W) contra 9075 sozinho a 977K (98 % 342-351 W, 100 % 326-335 W) e 9309-9348 a 200K. Sair disso exige mudar a composição do lote (item 1, lista acima), com md5 diferente da base.
2. GPU0 abaixo da GPU1 no prefill misto (91 contra 99 %, 88 contra 98 %). Causa não determinada.
3. Thread principal a 97-99 % de CPU em todos os modos (rodadas anteriores).
4. Geração com os 4 quentes: 591,9 tok/s, passo 12,6 ms, GPU 93 % 206 W / 93 % 189 W. Trabalho de GPU por passo (F4, kernels, fora desta rodada).

As GPUs ainda têm trabalho a dar no prefill misto: a GPU0 fica 7-10 pontos e 60-80 W abaixo do prefill sozinho, a GPU1 mantém o uso mas cai ~80 W. Na geração com todos quentes o uso já está em 93 % e os watts baixos são próprios da carga limitada por memória (inferência pelas fontes do plano). Sobra ali só o que kernels por passo derem.

## Corridas de GPU

- Item 1: 0. Item 2: 2. Item 3: 0. Item 4: 0. Total: 2.

## Estado final

- Binários: nenhum novo. Base validada `$MODELS_DIR/qwen4/bin_wip_t64_ur`.
- Fork `$MODELS_DIR/qwen4/llama-p2p`: HEAD 2e03d910c, árvore limpa, `build/` não tocado (nenhuma compilação nesta rodada), nada enviado.
- Nenhum `llama-server` rodando. nvidia-smi: GPU0 1 MiB, 0 %, 58 W. GPU1 1 MiB, 0 %, 54 W.
- Nenhuma linha "NVRM: Xid" desde 02:12. Swap 0. `pin_server.sh` (PID 8376) intacto. Produção, `bin_q4_t18`, `$LLAMA_UPSTREAM_DIR` e a porta 8080 não tocados.
- Anomalias: nenhuma.
- Arquivos novos: `results/multislot/leak_full.py`, `leak_full_run.sh`, `leakfull_b{1,2}.json`, `leakfull_b{1,2}.gpu.csv`, `leakfull_server_b{1,2}.log`, `leakfull_run.out`, este arquivo. `live_slot0.txt` e `live_slot1.txt` receberam os textos (acrescentados).
