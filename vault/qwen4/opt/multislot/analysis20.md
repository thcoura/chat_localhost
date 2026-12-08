# Análise 20: custo das chaves da produção na geração e o travamento da rodada 1 (2026-12-08, só leitura)

Leitura do fork em 7c6bb9d11 (árvore limpa) e dos logs das corridas `full_g17_n4`, `full_p88gen2_n4`, `full_p88gen_n4` e `full_x1nopair_n4`. Nenhuma GPU, servidor, compilação ou edição. O processo travado não foi tocado. Caminhos de código relativos ao fork. Caminhos de dados relativos à pasta `qwen4`.

## Respostas

### Pergunta 1: qual chave custa a geração

Nenhuma chave explica os 1,42 ms com certeza pela leitura. Ordem dos candidatos:

1. `GGML_CUDA_AR_KERNEL_GPU_WAIT`. É a única chave da produção que muda o que o host faz em cada decode de geração pura. Ela tira a espera do host em cada all-reduce (`cudaEventSynchronize` da chamada de duas atrás) e deixa o host correr à frente das placas por um decode inteiro. Coincide com a maior diferença medida fora do tok/s: thread principal com 99,5 % de CPU na lista A contra 90,7 % na produção (processo 102,4 contra 93,1 %). A produção passa ~9 % do passo fora da CPU, ~1,2 ms de um passo de 13,19 ms, perto dos 1,42 ms. A chave só foi medida neutra na geração antes da preparação do decode (rodada 5, t64). O mecanismo do custo nas placas não está provado. Hipótese com fonte só de fórum em "O que fica desconhecido".
2. `LLAMA_LANE_MIXED` com `LLAMA_MIXED_ASYNC`. Na geração pura cada decode passa a ser tratado como lote misto (`mixed_batch` verdadeiro para o ubatch pequeno com saídas). A espera de saída fica só na lane 0 e o evento de h_nextn é gravado dentro do laço com `record_own`. Pela leitura o trabalho das placas é o mesmo. Efeito esperado pequeno, mas é um caminho que só a produção executa em todo passo.
3. `GGML_META_LANE_SEQ`. Na geração pura acrescenta escrituração no host por subgrafo: tabelas por tensor e por sequência, laços de 64 sequências e faixas de linhas de h_nextn. Só custa se o host estiver no caminho crítico, o que não deveria ocorrer com o host à frente (item 1).
4. Histórico da rodada 1 (`LLAMA_SERVER_PROMPT_ORDER`, `LLAMA_SERVER_GEN_PROMPT_UB`, `LLAMA_SPLIT_GEN_ALONE`, `LLAMA_MTP_PROMPT_TAIL_SEQ`). Nenhuma age no passo de geração pura, mas elas mudam a ordem dos slots (0, 3, 2, 1 contra 0, 1, 2, 3) e a intercalação das células no cache unificado. O trabalho do indexer e da atenção por passo pode depender disso. Não dá para decidir lendo.
5. Inertes no passo: `LLAMA_SERVER_CTX_GUARD` (só admissão e estouro) e `LLAMA_RBUDGET_CANDIDATES` (só com orçamento de raciocínio, que o medidor não usa). A falta de `LLAMA_KPOOL_SLOT_DIAG` na produção tira 287 us de host escondidos sob o rascunho e não tem como custar tempo.

Os dois indícios do pedido não apontam para o passo de geração:
- Fusões do GDN 5 vezes menos: os contadores contam capturas de grafo CUDA, não execuções. Quase tudo veio da rodada 1. O g17 já tinha 18510 às 2:22, com a rodada 1 ainda em curso, e a produção 3300 às 2:07. Na rodada 2 os grafos são reaproveitados igual nas duas: "graphs reused" sobe 841 (1004 -> 1845) no g17 e 830 (2203 -> 3033) na produção.
- Grafos adotados e reinstanciados: a adoção só ocorre quando um grafo é capturado sem executáveis (formas novas do prefill). Nenhuma das duas corridas imprimiu linha nova de adoção na rodada 2, ou seja, menos de 2000 adoções. A diferença de 51889 contra 2896 reinstanciações é da rodada 1: sem `LLAMA_SPLIT_GEN_ALONE` o ubatch de 8 leva 2 tokens do prompt e as formas mudam a cada lote misto.
- Indício que sobra e aponta para o caminho do host: as chamadas a `ggml_backend_synchronize` na rodada 2, pelo contador do `GGML_BACKEND_SYNC_SKIP_IDLE`. O g17 faz ~40200 puladas e ~1160 feitas por segundo (~473 e ~14 por passo). A produção faz ~15500 e ~470 por segundo (~204 e ~6 por passo). O host segue outro caminho de espera. A origem das ~270 chamadas a mais por passo no g17 não foi identificada.

### Pergunta 2: o travamento

Correção do enquadramento: nos dois incidentes de hoje nenhum agente gerava.
- Travamento (`full_x1nopair_n4`): os slots 0, 2 e 3 já tinham terminado. O slot 3 foi liberado às 1:39,27 e o slot 2 às 2:10,38. A última linha é das 2:18,35, com o slot 1 a 88 %. Os batimentos do medidor mostram r1.0, r1.2 e r1.3 em "done".
- Queda por acesso ilegal (`full_p88gen_n4`): os slots 0 e 3 tinham terminado, o slot 1 esperava a vez e o slot 2 fazia prefill sozinho a 82 %. O slot 3 foi liberado às 1:27,53 e o erro veio às 1:32,09, com 2048 tokens por lote e a taxa de prefill sozinho.

Os dois ocorreram no prefill de um agente tardio, sozinho, com o cache já cheio de outras conversas, e não na fase mista.

- Ciclo de esperas: não encontrei como formar. Toda espera de fluxo (eventos de lane do meta e esperas do `GGML_CUDA_AR_KERNEL_GPU_WAIT`) se liga a uma gravação já enfileirada pelo mesmo thread, e as duas metades de cada all-reduce são lançadas juntas. Então a operação bloqueada mais antiga sempre pode andar, e não há ciclo, com ou sem `GGML_META_LANE_SEQ`.
- Papel do `GGML_META_LANE_SEQ`: é de desempenho. Ele tira esperas (espera só os toques com sequência em comum) e não acrescenta ordem. Sem ele as esperas são um superconjunto das esperas com ele. No prefill de uma sequência sozinha a máscara é a mesma para os 4 ubatches, então a chave quase não muda as esperas nessa fase. Ela não explica nem evita o travamento. O travamento de 06/12 teve a mesma assinatura (GPU0 a 100 % com potência baixa, GPU1 ociosa) num pedido único, antes de existirem `GGML_CUDA_AR_KERNEL_GPU_WAIT` e `GGML_META_LANE_SEQ`.
- Com `GGML_META_LANE_SEQ=1` e na fase mista o mesmo argumento vale: nenhum ciclo pela leitura.
- Tempo de 2^28 consultas: cada volta é uma leitura volátil da própria VRAM (no modo P2P o sinal do par chega por escrita P2P) mais `__nanosleep(100)`. Pelo PTX o sono fica entre 0 e 2t, até ~0,2 us. Com ~0,1 a 0,5 us por volta o limite dispara entre ~27 s e ~2 min. Para não disparar em 36 min cada volta teria de durar 8 us ou mais. A leitura indica que a thread 0 não está girando no laço do contador. Ela estaria presa antes dele, nas gravações P2P da fase 1 ou no `__threadfence_system()` que espera essas gravações, ou então o kernel residente não é este. O comentário "27 s at least" do código supõe um sono mínimo de 100 ns, que o PTX não garante, mas esse erro faria o limite disparar mais cedo, não mais tarde.
- Acesso fora de faixa (Xid 13 "Out Of Range Address" num SM, GPC 4 TPC 0 SM 0, várias warps): o caminho misto não estava ativo, sem ubatch de decode na fila nos 4,5 s antes do erro. As fusões do GDN recusam ubatches de prompt, então não executaram nessa fase. Não é o limite de espera: o estouro forçado de 06/12 deu "MMU Fault" nos 8 blocos, e não fora de faixa num SM. Não achei no código um caminho que gere endereço fora de faixa dependente do tempo nessa fase. O que roda nela só com a lista da produção: as esperas entre placas do `GGML_CUDA_AR_KERNEL_GPU_WAIT` e a ordem por sequência do meta. No prefill as chamadas alternam o caminho start/finish e o do kernel, então essas esperas são enfileiradas com frequência.

### Pergunta 3: corridas

Plano em ordem. Cada corrida é o `ms_full_run.sh` de sempre, N=4, contexto cheio. A fase de prefill de um agente tardio sozinho (a dos dois incidentes) existe em qualquer corrida de contexto cheio. Nenhuma corrida abaixo desliga `GGML_META_LANE_SEQ` ou `LLAMA_SPLIT_GEN_ALONE` com as chaves de lote misto ligadas.

1. R1: produção como está, com a rodada 1 sem sobreposição: `SERVE=serve_qwen4_exp.sh` e `--stagger1 50` (o maior prefill tardio leva ~40 s com os 600 tokens). Passo de ~13,2 ms (~573 tok/s): o custo está no caminho do passo (candidatos 1 a 3). Passo de ~11,8 ms (~634 tok/s): o custo vem do histórico da rodada 1 (candidato 4).
2. R2, só se R1 der ~573: lista A com o mesmo `--stagger1 50`. ~634 confirma que o custo é do caminho e não do modo sequencial.
3. Ramo caminho, R3: produção sem `GGML_CUDA_AR_KERNEL_GPU_WAIT`, com stagger normal de 2. Se o passo voltar a ~11,8 ms e a CPU da thread principal a ~99 %, o candidato 1 se confirma. Se ficar em ~13,2 ms, fica refutado. Desligar esta chave leva o all-reduce ao comportamento da lista A, sem risco novo.
4. Ramo caminho, R4, se R3 refutar: produção sem `LLAMA_LANE_MIXED` e sem `LLAMA_MIXED_ASYNC`, com `GGML_META_LANE_SEQ` e `LLAMA_SPLIT_GEN_ALONE` ligadas. Volta a ~11,8 ms: candidato 2.
5. Ramo caminho, R5, se R3 e R4 refutarem: lista A mais as chaves inertes de servidor (`LLAMA_MTP_PROMPT_TAIL_SEQ`, `LLAMA_SERVER_PROMPT_ORDER`, `LLAMA_SERVER_CTX_GUARD`, `LLAMA_SERVER_GEN_PROMPT_UB=1`, `LLAMA_RBUDGET_CANDIDATES`), sem `LLAMA_KPOOL_SLOT_DIAG` e sem nenhuma chave de lote misto. ~11,8 ms isola o candidato 3 (`GGML_META_LANE_SEQ`) por exclusão. ~13,2 ms aponta para a falta do diagnóstico de slots ou para as chaves de servidor.
6. Ramo histórico, R3': produção com `GENPROMPTUB=0` e stagger de 2, com lotes mistos de 2048 como na lista A. ~634 aponta para a intercalação de 512 tokens da rodada 1. Se ficar em ~573, rodar R4': produção com `LLAMA_SERVER_PROMPT_ORDER=0`, que deixa a ordem das células como na lista A.

Em toda corrida anotar, além de tok/s, passo, uso e watts por placa:
- a CPU da thread principal na rodada 2
- a taxa do contador `GGML_BACKEND_SYNC_SKIP_IDLE` na rodada 2
- o aumento de "graphs reused" na rodada 2.

Mínimo de 2 corridas (R1 e R3', ou R1, R2 e R3). Máximo de 5.

## Evidência no código

### O que cada chave a mais faz num passo de geração pura (4 sequências, 2 tokens, nenhum prompt)

- `LLAMA_SPLIT_GEN_ALONE`, em `src/llama-batch.cpp:800-824`: só age se houver ao mesmo tempo conjuntos curtos e longos (`any_short && any_long`). Na geração pura todos têm 2 tokens, então é inerte. Vale também no contexto do MTP, porque a chave é estática e global e os lotes do rascunho e do catch-up também são curtos.
- `LLAMA_SERVER_GEN_PROMPT_UB`, em `tools/server/server-context.cpp:4235-4245`: o orçamento só limita prompts pendentes.
- `LLAMA_SERVER_PROMPT_ORDER`, em `tools/server/server-context.cpp:4865-4873` e no `prompt_order` em seguida: só ordena slots com prompt pendente (`prompt_pending`).
- `LLAMA_SERVER_CTX_GUARD`: admissão em `tools/server/server-context.cpp:1951-1961` e `:4364`, estouro em `:5135-5139`.
- `LLAMA_MTP_PROMPT_TAIL_SEQ`: o servidor passa o restante por slot, 0 para quem gera (`tools/server/server-context.cpp:5070-5083`). Em `common/speculative.cpp:2288-2305` nenhuma sequência que gera sai do catch-up. O `defer` do merge (`:2327`) não depende da chave.
- `LLAMA_MIXED_ASYNC`: com todos os slots gerando, `ok` fica verdadeiro e o servidor chama `llama_set_out_lane0(ctx, true)` antes de todo decode (`tools/server/server-context.cpp:5085-5107`).
- `LLAMA_LANE_MIXED`, em `src/llama-context.cpp:3077-3085`: o ubatch de 8 tokens com saídas é o primeiro e é pequeno, então `mixed_batch` fica verdadeiro também na geração pura. Com isso:
  - `src/llama-context.cpp:3330-3339`: o evento `ev_h_nextn_written` é gravado logo depois do ubatch, com `ggml_backend_meta_event_record_own` quando `GGML_META_LANE_SEQ` está ligado, e não é gravado de novo no fim (`:3350-3353`). O catch-up do MTP espera esse evento (`:2983-2986`). Num decode de um ubatch a posição no fluxo é a mesma.
  - `src/llama-context.cpp:3354` e `:1231-1239`: `llama_synchronize` espera só o sched da lane 0 e sai sem a contabilidade de `synchronize()` (`:1241-1273`). As lanes 1 a 3 estão ociosas. O trabalho de placa é igual.
  - `src/llama-context.cpp:3090-3092`: a busca dos logits preguiçosos fica igual, na lane 0 nos dois casos.
- `GGML_META_LANE_SEQ`:
  - A máscara por grafo é montada em `src/llama-context.cpp:2316-2350`, com `lane_seq_mask` em `:2174-2192`.
  - No meta, para cada subgrafo, cada outra lane e cada tensor tocado há buscas em `unordered_map` e laços de 64 sequências, mais a lista de faixas de linhas (`ggml/src/ggml-backend-meta.cpp:3627-3715`). É trabalho só de host.
  - A barreira total (`:3814-3849`) só ocorre num grafo de backend com grupo de lanes e sem máscara. Os grafos do MTP usam um backend meta próprio, fora do grupo (`src/llama-context.cpp:592-606` contra `:619-648`), então não viram barreira.
  - O gancho de edição (`src/llama-context.cpp:714-735`) só sincroniza lanes com a sequência em voo. Na geração pura o `seq_rm` do alvo vem depois da espera da lane 0, que zera `lane_inflight[0]` (`:1235`).
- `GGML_CUDA_AR_KERNEL_GPU_WAIT`, em `ggml/src/ggml-cuda/allreduce.cu:1788-1828`:
  - Sem a chave, cada chamada do caminho do kernel passa por `ggml_cuda_ar_acquire_slot` (`:647-660`), que espera no host as duas placas na chamada que usou a vaga por último. Com `pool_n = 2` (`:471-475`, `:553`) isso prende o host ~2 all-reduces atrás das placas. É a espera de 77 % da thread principal medida na rodada 19.
  - Com a chave, se a chamada anterior do mesmo pipeline também foi do caminho do kernel (`prev_kern`), nada é esperado nem enfileirado.
  - Na geração pura todas as reduções têm menos de 1 MB (8 x 2048 x 4 B). O host lança então o decode inteiro sem esperar e só espera em `llama_synchronize`.
- `LLAMA_RBUDGET_CANDIDATES`, em `common/sampling.cpp:516-519`: só age com orçamento de raciocínio. O medidor manda `/completion` sem orçamento (`opt/multislot/ms_full.py:171-179`).

### Interação com a preparação do decode, o merge do MTP e as fusões do GDN

- Preparação: nas duas corridas todas as preparações foram lançadas (1153 e 1160, 0 descartes). A preparação monta e sobe entradas sem lançar (`src/llama-context.cpp:3094-3131`). O lançamento passa por `process_ubatch_exec` (`:3035-3049`), que aplica a máscara de sequência. Nenhuma chave da produção impede a preparação na geração pura.
- Merge do MTP: `LLAMA_MTP_MERGE_MAX_SEQS=1` está nas duas listas. Com 4 sequências o `defer` é falso nas duas (`common/speculative.cpp:2327`).
- Fusões do GDN:
  - Contam captura, não execução (`opt/multislot/implementation17.md`, seção Contadores). A busca de fusão roda na captura, em `ggml/src/ggml-cuda/fusion.cu:2011-2021`.
  - A adoção de executáveis só ocorre numa captura sem executáveis (`ggml/src/ggml-cuda/ggml-cuda.cu:3983-4008`).
  - Contadores de fusão nos logs: g17 em `full_server_g17_n4.log:599-600` (18510 às 2:22) e `:767`, produção em `full_server_p88gen2_n4.log:1247-1248` (3300 às 2:07) e `:1330`.
  - "graphs reused": g17 em `:696` e `:758`, produção em `:1268` e `:1323`.
- Contador de sincronizações: `ggml/src/ggml-backend.cpp:874-901` conta só backends que não são meta, fora de escopos de submissão. As taxas vêm das linhas impressas de 100000 em 100000 dentro da rodada 2 (g17 `:711-725`, produção `:1283-1294`).

### Travamento e queda

- As esperas do all-reduce são enfileiradas antes de qualquer gravação da mesma chamada: comentário em `allreduce.cu:1794-1796`, esperas em `:1817-1825`, gravação em `:1890-1892`. As duas metades são lançadas juntas em `:1833-1893`.
- As esperas de lane se ligam a gravações de subgrafos já lançados: `ggml/src/ggml-backend-meta.cpp:3616-3619` e `:3641-3687`, gravação em `:3780-3788`.
- Um só thread lança trabalho de GPU: `tools/server/server-queue.cpp:240-243` ("run the work on the current thread").
- O único laço de espera em kernel no backend CUDA é `allreduce.cu:164-190`: a busca por `__nanosleep` só acha este arquivo. O limite está em `:1857-1873`. O sinal do par fica na própria VRAM no modo P2P (`:1849-1855`).
- As tabelas DEVTAB são copiadas fora da ordem das lanes: `src/llama-memory-hybrid-idx.cpp:715-747`, com `ggml_backend_tensor_set` em `cudaStreamPerThread` (`ggml/src/ggml-cuda/ggml-cuda.cu:1111-1179`). A cópia reescreve as linhas a partir do primeiro pool novo. Os valores são sempre válidos (índices antigos ou novos), por isso não a tenho como causa de endereço fora de faixa.
- Kernel log de hoje: um único evento às 17:21:03, Xid 13 "Graphics SM Warp Exception on (GPC 4, TPC 0, SM 0): Out Of Range Address" e Xid 43 na GPU0. No log do servidor o erro aparece em `ggml_backend_cuda_synchronize` com a placa 1 corrente. É o erro pegajoso do contexto e não indica a placa do kernel.

## O que fica desconhecido

- O mecanismo pelo qual o host à frente custaria tempo de placa. Hipótese sem prova:
  - Relatos de fórum dizem que, com ~1024 lançamentos pendentes num fluxo, o próximo lançamento bloqueia.
  - Bloqueado num lançamento para a placa 0 dentro do laço do meta, o host atrasaria a metade da placa 1. A GPU1 ficaria sem trabalho enquanto o kernel do all-reduce da GPU0 gira.
  - Bate com a GPU1 caindo de 89 para 84 % com a GPU0 igual e com o tempo fora da CPU, mas não foi verificado. Um rastreio leve (`GTRACE=graph`) da R3 contra a produção mostraria.
- A origem das ~270 chamadas a mais a `ggml_backend_synchronize` por passo no g17.
- Se a disposição das células deixada pela rodada 1 muda o trabalho por passo. A produção não tem `LLAMA_KPOOL_SLOT_DIAG`, então não há contagem de pools lidos para comparar.
- Por que o limite de espera não disparou. Não dá para saber sem olhar o processo. Há uma leitura passiva possível, sem sinal nem ptrace: `/proc/2138685/task/*/stat` e `wchan` (estado das threads). Não fiz.
- A causa do acesso fora de faixa. As quedas de 05-06/12 eram "MMU Fault" no `mul_mat_q` Q8_0, e esta é outra classe de exceção. Os offsets de clock do perfil pnow seguem sem teste.

Fontes externas:
- `__nanosleep`, intervalo [0, 2t] e máximo de ~1 ms: [Reliability of __nanosleep function](https://forums.developer.nvidia.com/t/reliability-of-nanosleep-function/235454), [__nanosleep not working as expected](https://forums.developer.nvidia.com/t/nanosleep-not-working-as-expected/211217).
- Lançamento que bloqueia com a fila cheia: [Kernel launches blocking when 1024 kernels in a queue](https://forums.developer.nvidia.com/t/kernel-launches-blocking-when-1024-kernels-in-a-queue/33866), [Cuda kernel blocking launch](https://forums.developer.nvidia.com/t/cuda-kernel-blocking-launch/246254).
- Acesso ilegal com P2P em placas GeForce no driver modificado de terceiros (não é o desta máquina, que usa o driver de fábrica com chaves de registro. Relato, sem causa): [tinygrad/open-gpu-kernel-modules issue 35](https://github.com/tinygrad/open-gpu-kernel-modules/issues/35).
