# Interferência entre slots no KV unificado (leitura de código, 2026-12-07)

**Veredito:** pelo código, o conteúdo de outra sequência não entra no cálculo da sequência A. A diferença medida (a90c7e81 contra 82911e9f) é de arredondamento (classe i), causada pela geometria do cache: as células residuais do slot 1 aumentam n_kv, isso aumenta o n_pool preenchido, que aumenta o n_top_pool enquanto A tem menos de 2048 células, e isso muda o comprimento das listas de linhas da flash attention e a divisão do trabalho entre blocos. Confiança: alta, cerca de 85 %. Ela se apoia em quatro pontos do código: pools formados só com células da própria sequência, lista de pools só das sequências do ubatch, máscara por sequência aplicada antes do top-k, e o conjunto escolhido igual a top-min(nv, 512) dos pools de A seja qual for n_pool. Tudo aqui é inferência do código, nada foi medido. Não li por dentro os kernels CUDA do indexer, do top-k e do top_k_rows, nem o mecanismo de adoção de grafos CUDA. A seção 6 diz o que fica em aberto.

Base: fork $MODELS_DIR/qwen4/llama-p2p, HEAD 01ab639d1 (`git show HEAD:`). Modelo: kpool = 4 (compress_ratios 4 nas camadas 3, 7, ..., 39 e 40), indexer top_k = 2048, então n_top_pool = min(n_pool, 512), 4 cabeças de indexer (lidos do cabeçalho GGUF).

## 1. Cada caminho pelo qual A pode depender de B

### 1a. Chaves agrupadas do indexer (pools)

- **Um pool nunca mistura sequências.** O leiaute é montado por sequência a partir das células daquela sequência, em ordem:
  - `src/llama-memory-hybrid-idx.cpp:575-576`: `const auto & cells = mem_idx->get_cells(unified ? 0 : s)` e `const auto & sp = cells.seq_pos_get(s)`
  - `:615`: `sq.cells.assign(sp.begin(), sp.end())`
  - `:636-640` (modo por ordem, o do qwen4exp): `for (; j + kpool <= sq.cells.size(); j += kpool) push_pool(sq, (uint32_t) j)`
  - `:551-559`: o pool guarda `sq.cells[j + k]`, isto é, as kpool células seguintes da própria sequência. Com células intercaladas (slots gerando ao mesmo tempo), o pool fica não contíguo (`pool_nc`, `:554`), mas os membros continuam sendo só de A.
- **A chave agrupada é a média dos 4 membros do pool**, lidos pela lista `nidx` montada com `sq.cells[j + k]` (`hybrid-idx.cpp:1189-1191` no caminho rápido, `:1234-1236` no outro). A média: `src/models/qwen4exp.cpp:1169-1173` (soma das 4 fatias em ordem fixa, `ggml_scale` por 1/kpool), depois RMS norm e RoPE por linha (`:1174-1177`). Nenhuma chave de B entra num pool de A.
- **Só os pools das sequências do ubatch são pontuados.** `hybrid-idx.cpp:1077-1083` monta `seq_in_ub`, e `:1208-1209` (`if (!seq_in_ub[s] || sq.pools.empty()) continue`) e `:1250-1252` deixam fora da lista os pools de sequências ausentes. Com B só residual, a lista de pools de A contém apenas pools de A, começando no índice 0.
- **Máscara por sequência ANTES do top-k.** Cada token vê só a faixa dos pools da sua sequência que terminam até ele (`hybrid-idx.cpp:1315-1342`):
  - `const uint32_t p0 = seq_pool_start[s]` e `const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size()`
  - `nv = min(p1 - p0, (rank[i] + 1)/kpool)` no modo por ordem
  - faixa I32 `[p0, p0 + nv)` ou linha F16 com `-INFINITY` fora dela
  - Essa máscara entra no próprio cálculo da pontuação (`qwen4exp.cpp:1220-1221` define `mask_c`, `:1284` e `:1287` passam `mask_c` a `ggml_lightning_indexer_idx`). O top-k vem depois (`:1294`). Pela documentação do op (`ggml/include/ggml.h:2536`): "the range [lo, hi) of rows each token sees (0 inside, -inf outside)".
- **Um pool de B não pode deslocar pools de A do top-k:** ou ele não está na lista (B ausente do ubatch), ou está com pontuação -inf para os tokens de A (B no mesmo ubatch).
- **Atribuição de slots da tabela compacta (LLAMA_KPOOL_COMPACT=1).** O slot preferido é `rep / kpool` (`hybrid-idx.cpp:149`). Se outro pool vivo o ocupa, o pool vai para qualquer slot livre (`:160-170`). A leitura confere dono e estado: `return s >= 0 && ps.owner[s] == (int32_t) cell && !ps.dead[s] ? s : -1` (`:144`). O caminho afim (visão com passo fixo) só é usado se todos os pools vivos estão no slot preferido (`:868-870`). As entradas de preenchimento escrevem em slots próprios além dos reais (`pslot_pad`, `.h:85`) ou em células livres (`:1152-1163`, `:1274-1281`). Não achei caminho em que um pool de A leia o slot de um pool de B.
- **RESERVE_SEQS e NEW_CHUNK não mudam a semântica.** LLAMA_KPOOL_RESERVE_SEQS=1 só dimensiona o grafo de reserva (`hybrid-idx.cpp:687-701`). O comentário diz: "A larger real graph still works: ggml-alloc grows the buffer". LLAMA_KPOOL_NEW_CHUNK só divide o reagrupamento em pedaços, e cada pool é calculado linha a linha (`qwen4exp.cpp:1151-1184`).

### 1b. Orçamento do top-k

- `n_top_pool = min(n_pool, indexer_top_k / kpool)` (`qwen4exp.cpp:1209`), e `n_sel = kpool*min(n_pool, top_k/kpool) + kpool - 1` (`:1094`).
- `n_pool` é o número de pools das sequências do ubatch, preenchido por `kpool_pad`. Esse preenchimento segue o n_kv do cache (`hybrid-idx.cpp:509-511`): `if (geom > 0 && kpool > 0 && n_kv/kpool >= n_pool + 1) return std::max<uint32_t>(GGML_PAD(n_pool + 1, 64u), n_kv/kpool)`.
- n_kv sai de `used_max_p1` do cache inteiro, de todas as sequências (`src/llama-kv-cache.cpp:1336`, passos geométricos em `:1337-1346`). **Logo n_top_pool, n_sel e o comprimento das listas dependem das células de B**, residuais ou concorrentes.
- **O conjunto escolhido não depende disso.** n_pool >= nv + 1 sempre (a faixa visível cabe na lista). Se nv <= n_top_pool, todos os pools visíveis de A entram. Se nv > n_top_pool, então n_pool > n_top_pool e portanto n_top_pool = 512. Nos dois casos o conjunto é top-min(nv, 512) dos pools de A pela pontuação de A. Pools mascarados ou de preenchimento que o top-k usa para completar viram escolhas mortas (comentário em `qwen4exp.cpp:1270`, doc do op em `ggml.h:2619`: "entries of dead picks ... are -1"). Eles não tomam vaga de pool visível.
- Desempates: regra por índice, e os pools de A ficam na mesma ordem relativa em qualquer caso. Com o indexer dividido (`LLAMA_QSA_SPLIT_INDEXER=2`, só com n_pool >= 32768 e >= 16 tokens, `qwen4exp.cpp:921-932`) o comentário garante o mesmo conjunto (`:918-920`).
- O fatiamento LLAMA_QSA_SEL_CHUNK=128 depende só de n_tokens (`qwen4exp.cpp:1315-1327`), não de outras sequências. As linhas de cada token são independentes (`:1311-1314`).

### 1c. Atenção sobre as células escolhidas

- A atenção QSA lê só as linhas listadas (`qwen4exp.cpp:1504-1519`, `build_attn_mha(q, k, v, sel, sel_rows, ...)`). O comentário em `:1304` diz: "all retained cells are in the token's sequence, so the kq_mask is not needed".
- **Um token por lista** (`sel_group == 1`, decode e rascunhos: `n_tokens <= 8*n_seqs_unq && n_tokens <= 64`, `:993-998`): a lista de cada token contém só as células dos seus pools vivos e da sua cauda (`ggml.h:2617-2620`).
- **Grupos de 8 tokens** (prompts): a lista é a união dos pools vivos de qualquer linha do grupo, e cada linha recebe a própria máscara (`ggml.h:2622-2625`): "0 where the entry is a cell of a live pick of the row or one of its own extra cells, else -inf". Num ubatch misto, com o prompt de A e tokens de B no mesmo grupo de 8 (`split_equal` não sequencial no cache unificado, `hybrid-idx.cpp:211`), a lista de A contém células de B, todas com -inf. Elas contribuem com zero exato, mas mudam a posição das células de A na lista.
- **Cauda:** sai de `sq.cells` da própria sequência (`hybrid-idx.cpp:1361-1391`).
- **O que muda com n_kv e o número de sequências:** o comprimento da lista é `n_res = n_group*GGML_PAD(n_sel, 256)` (`qwen4exp.cpp:983-985`). A flash attention com listas usa esse comprimento como eixo KV: `ggml/src/ggml-cuda/fattn-common.cuh:1383`, `const int64_t n_kv_cols = kv_rows ? kv_rows->ne[0] : K->ne[1]`, e `:1616`, `const int ntiles_KV = (n_kv + nbatch_fa - 1) / nbatch_fa`. Disso saem `parallel_blocks` e a divisão stream-k (`:1613-1692`). Comprimento diferente leva a outra partição do eixo KV e a outra ordem de combinação das somas parciais. Muda bits, não muda o conjunto de células atendidas.
- **Outros caminhos que mudam com a geometria e não com o conteúdo:** affine contra rep contra tabela de membros (`qwen4exp.cpp:1343-1348`, escolha em `:968-978` e `hybrid-idx.cpp:858-877`). Máscara F16 de 3 a 15 tokens contra faixa I32 (`qwen4exp.cpp:816-829`). Indexer dividido ligado ou não conforme n_pool (`:921-932`).

### 1d. Estado recorrente do Gated DeltaNet

- Um estado por sequência, lido por `build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs)` (`qwen4exp.cpp:1687`), com as visões `[..., n_seq_tokens, n_seqs]` (`:1702-1708`) e a cópia de estados por sequência (`s_copy`, `:669`).
- Não achei caminho de mistura. O que pode variar é o kernel escolhido conforme n_seqs e o número de tokens. `GGML_CUDA_GDN_MMA_RELAX=1` está na produção e não li o que ele relaxa. Classe i no máximo.

### 1e. Contexto de rascunho do MTP

- O contexto do rascunho é um só, com cache próprio de 65536 células (LLAMA_MTP_N_CTX) compartilhado pelos slots. Ele usa a mesma memória hybrid_idx, com a mesma separação por sequência descrita em 1a a 1c, e as células residuais de B também aumentam o n_kv dele.
- **Com temperatura 0 um rascunho errado nunca é aceito.** A rejeição probabilística só vale com temperatura > 0: `tools/server/server-context.cpp:596-597`, `return task && task->params.sampling.temp > 0.0f`. Com temperatura 0 vale o sorteio com comparação (`common/sampling.cpp:763-793`): o token emitido é sempre o argmax do alvo, e o rascunho só passa se `draft[i] == id`.
- **Efeito indireto:** a taxa de aceitação decide em que linha do ubatch de 2 tokens cada posição do alvo é calculada (linha 0 como correção, linha 1 como rascunho aceito) e quando o estado do GDN é revertido. Isso pode mudar bits do alvo. Também é classe i.

### 1f. Blocos do q4_0 e outros armazenamentos em bloco

- O cache K/V tem uma linha por célula, e o bloco q4_0 tem 32 elementos ao longo da dimensão da cabeça. As linhas do indexer têm 128 elementos por célula (`hybrid-idx.cpp:60-61`), e a tabela compacta tem uma linha de `indexer_head_size` por slot (`:117`). Nenhum bloco quantizado atravessa células, portanto nenhum atravessa sequências.

## 2. Classificação

| mecanismo | classe | evidência |
|---|---|---|
| n_kv inclui células de B, e com ele mudam n_pool, n_top_pool (abaixo de 2048 células de A), n_sel, n_res e a partição da FA | i | conjunto fixo pela dedução de 1b, máscara antes do top-k, `fattn-common.cuh:1383,1616` |
| caminho afim, rep ou tabela de membros, slots não preferidos | i | mesmos membros e mesma pontuação por pool, só muda o endereçamento |
| lista de grupo com células de B mascaradas (prompt em ubatch misto) | i | máscara por linha, `ggml.h:2622-2625` |
| kernel por tamanho de lote (MoE mmvq/mmq, máscara F16, GDN) com slots concorrentes | i | mesma conta, outro kernel |
| aceitação do MTP muda a linha do ubatch | i | temperatura 0 só aceita o argmax, `sampling.cpp:763-793` |
| pool com chaves de B, ou pool de B escolhido para A | ii | **não encontrado**: membros por sequência (`hybrid-idx.cpp:575-640`) e lista por sequência do ubatch (`:1208`, `:1250`) |
| A atende a células de B | iii | **não encontrado**: listas e máscara por linha só com células da sequência do token |

## 3. O caso medido (B só residual)

Reconstrução da colocação das células a partir de `find_slot` (`llama-kv-cache.cpp:1038-1044`, recomeça do zero quando há espaço livre antes da cabeça) e de `seq_rm`, que volta a cabeça para a primeira célula liberada (`:461-462`, `:608-609`). Ordem no log `results/multislot/server_kvres.log`: aquecimento (tarefa 0, 1722 tokens no slot 0), A (tarefa 4), slot 1 (tarefa 1029, 3638 células), B (tarefa 2051), C (tarefa 3137).

- **A:** o `seq_rm` do slot 0 apaga o aquecimento. A ocupa as células 0..3720, sem outra sequência no cache.
  - ubatch 1 do prompt: n_kv 768, n_pool 192, n_top 192, n_sel 771
  - ubatch 2: n_kv 1280, n_pool 320, n_sel 1283
  - ubatches 3 e 4 e os primeiros ~70 tokens gerados: n_kv 1792, n_pool 448, n_sel 1795, lista de decode com 2048 linhas
  - n_top chega a 512 só quando o cache passa de ~1791 células
- **B:** o slot 1 ficou nas células 3721..7359. O `seq_rm` do slot 0 devolve a cabeça para 0, e A volta exatamente para as células 0..3720, com os mesmos pools e os mesmos slots preferidos. Mas n_kv = 7424 já no primeiro ubatch, então n_pool = 1856, n_top = 512, n_sel = 2051 e a lista de decode tem 2304 linhas.
- **C:** slot 2 a partir da célula ~7360 (múltiplo de 4), n_kv de 7936 a 11264, n_pool >= 1984, n_top = 512, n_sel = 2051.
- **Conclusão:** B e C têm células, n_kv e n_pool diferentes, mas o mesmo n_sel e o mesmo comprimento de lista desde o primeiro ubatch, e deram o mesmo md5. A difere deles justamente no comprimento das listas do prompt inteiro e dos primeiros ~70 tokens. A divergência no caractere 40 (~10 tokens) cai dentro dessa janela. Isso também explica por que 82911e9f é o md5 "sozinho" de qualquer servidor com histórico: basta haver mais de ~2048 células ocupadas antes do pedido.
- Os textos A e B, como saíram no .json, divergem em "adaptador de modelos LLaMA" contra "adaptador de LLaMA", que parece um quase-empate de redação. Os dois terminam em laço repetitivo, comum em greedy com 2000 tokens. Isso não prova nada sem os logprobs.

**Só com B residual podem agir:** n_kv, n_pool e n_top (1b), comprimento da lista e partição da FA (1c), caminho afim contra rep e slots (1a), n_kv do contexto MTP e o efeito disso na aceitação (1e).

**Só com A e B gerando juntos:**
- ubatch misto (máscara F16, kernels de MoE e GDN por tamanho de lote)
- pools de A não contíguos (tabela de membros)
- listas de grupo de prompt com células de B mascaradas
- índice inicial dos pools de A deslocado na lista, o que troca o lado do indexer dividido a partir de 32768 pools
- MTP com 2 ubatches

Nenhum desses deixa conteúdo de B entrar na conta de A, pelo código lido.

## 4. Plano de medição que decide

O servidor oferece `/completion` com `n_probs` (top-N logprobs de cada token gerado, aqui até 64 por causa de LLAMA_TNS_TOPK=64), `id_slot`, `cache_prompt` e `temperature: 0`. Os testes vão do mais decisivo ao mais fino.

1. **Teste de conteúdo (exato, sem limiar).** Servidor novo. Dois prompts B1 e B2 com o MESMO número de tokens (conferir em `/tokenize`) e conteúdos diferentes, `n_predict: 1`, `cache_prompt: false`, no slot 1. Sequência: B1 no slot 1, depois P0 no slot 0 (n_predict 64, n_probs 20). Reiniciar o servidor. B2 no slot 1, depois P0 no slot 0.
   - A geometria (contagem e posição das células de B) é a mesma nas duas corridas, só o conteúdo muda.
   - Classe i prevê saída e logprobs **idênticos bit a bit**.
   - Qualquer diferença prova dependência do conteúdo de B, classe ii ou iii.
2. **Confirmação do mecanismo.** Servidor novo com `LLAMA_KV_PAD=4096` (aceito em `llama-kv-cache.cpp:1323-1327`). Com isso n_kv >= 4096 e n_pool >= 1024 desde o primeiro ubatch. Rodar só P0 no slot 0.
   - Previsão: 82911e9f sem nenhum outro slot.
   - Se sair a90c7e81, a explicação da seção 3 está incompleta.
   - Controle extra para separar o histórico de grafos CUDA: o `kv_residual_test.py` com `GGML_CUDA_GRAPH_ADOPT_MS=0`. Se A != B continuar, a adoção de executáveis não é a causa.
3. **Tamanho da diferença.** P0 com `n_predict: 64` e `n_probs: 20`, com e sem células residuais, e com outro slot gerando ao mesmo tempo (disparar B logo antes de P0 com `n_predict` grande).
   - Nas posições antes da primeira divergência o prefixo é igual, então as distribuições são comparáveis.
   - Métricas: KLD truncada no top-20 da referência (massa ausente posta no menor logprob listado), média e máximo, e o máximo de |Δ logprob| do token escolhido.
   - Na posição da divergência: a margem logp(top1) - logp(top2) da referência.
   - Referências de ruído do próprio fork (`RESULTADOS_QWEN4.md:336-340`), KLD de vocabulário inteiro em 16 x 512 tokens de código contra o layer: layer refeito 0,0000, layer com -ub 128 0,0119, tensor com fio exato 0,0113. As mesmas condições repetidas em servidor novo dão md5 igual (measurements.md, seção 6), portanto ruído zero entre corridas iguais.
   - Classe i: KLD média na ordem de 0,01 ou menos, e divergência só em quase-empate (margem abaixo de ~0,1 nat).
   - Classe ii: KLD sistemática acima de ~0,03 (3x o piso), que cresce com o tamanho de B ou depende do texto de B, ou inversões de top-1 com margem grande (> 0,5 nat).
   - Classe iii: KLD grande e trechos ou tópicos de B aparecendo em A.
   - Opcional, fora do servidor: `llama-perplexity --kl-divergence` com `-b` = 4x`-c`, que roda 4 sequências no mesmo lote do cache unificado, contra `-b` = `-c`. Testa o prefill concorrente com KLD de vocabulário inteiro.
4. **Referência com isolamento total:** o mesmo script com `-np 1` (uma sequência só, mesma memória ou menos). Serve de base "A sozinho".
   - Sem `--kv-unified`, o contexto de 1M é dividido em 4 streams de 262144 células (o log mostra `n_ctx_slot = 1048576, kv_unified = 'true'` hoje). Isso não dá 1M por slot.
   - A tabela compacta exige o cache unificado (`hybrid-idx.cpp:58`, `llama_kpool_compact() && unified && ...`). Sem ela voltam ~544 MiB por placa (comentário do `serve_qwen4_exp.sh`). Com o pico atual de 15516 MiB isso fica por volta de 16060 MiB, no limite de 16 GB. Também se perdem os caminhos rápidos que exigem um stream só (`hybrid-idx.cpp:1150`, `:843`, `:859`).
   - 1M por slot sem cache unificado precisaria de 4x o KV e não cabe. Para decidir a questão, `-np 1` e o teste 1 bastam.

## 5. Se houver classe ii ou iii, e o que fazer mesmo sendo classe i

- Pelo código não há o que corrigir quanto à qualidade. Os pools já são por sequência e a máscara já vem antes da seleção.
- **Para o md5 não depender do histórico com um slot:** fixar n_top_pool em `indexer_top_k / kpool` (512) sempre, completando com escolhas mortas, em vez de `min(n_pool, 512)` (`qwen4exp.cpp:1094` e `:1209`). n_sel e n_res deixam de depender de n_kv. Custo: abaixo de 2048 tokens de contexto, listas de 2304 linhas em vez de 1024 a 2048, desprezível. Acima disso, nada muda. Exige md5 e QA 977K, porque muda a partição da FA em contexto curto.
- **Para o md5 não depender de slots concorrentes:** kernels invariantes ao lote. Partição da FA fixa e não função de `ntiles_dst`, mesmo kernel de MoE para 2 ou 8 tokens, GDN igual com 1 ou N sequências. O trabalho público sobre isso (He, 2025, "Defeating Nondeterminism in LLM Inference") relata perda de velocidade. Aqui o custo seria sobretudo stream-k e parallel_blocks na FA e o mmvq no MoE. Não estimei números.
- Se o teste 1 mostrar dependência do conteúdo, procurar primeiro: slot da tabela compacta lido por outro pool (`pslot_acquire` e `pslot_get`), pool_cells e dummy_cell nos pools preenchidos (`hybrid-idx.cpp:1305-1313`), e o kernel do indexer com máscara por faixa (se ele ignora a faixa em algum tamanho de lote, pools de B entrariam no top-k de A no ubatch misto).

## 6. O que não deu para determinar

- **Não li os kernels CUDA** de `ggml_lightning_indexer_idx` (se a faixa I32 e a máscara F16 são de fato aplicadas em todos os tamanhos), de `ggml_top_k` (ordem da saída) e de `ggml_top_k_rows*` (montagem da lista). Tomei como certa a documentação de `ggml.h`.
- **Não verifiquei que a pontuação por pool é idêntica** com n_pool diferente. A explicação da seção 3 não precisa disso, porque basta o comprimento da lista.
- **Adoção de executáveis CUDA** (`GGML_CUDA_GRAPH_ADOPT_MS=50`, "updates that had to instantiate again: 883" no log): é dependência de histórico sem relação com sequências. Um defeito ali também mudaria a saída depois de outros pedidos. O controle do teste 2 separa os dois.
- **O que `GGML_CUDA_GDN_MMA_RELAX=1` muda.**
- **A margem do quase-empate no caractere 40:** sem logprobs, não sei se é empate de fato.
