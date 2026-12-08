# Lacunas do decode da produção (layer, MTP n-max 1, amostragem no backend), 32K (2026-12-04)

Fonte (só leitura, nenhuma medição nova): `nsys/prod_gen_32k.sqlite`, servidor `bin_q4_v2`, Qwen4-35B-A3B em 2 GPUs, split por camadas (`-ts 54,46`, `-ub 256`), MTP com `--spec-draft-n-max 1`, `--backend-sampling`, contexto de 31.834 tokens, 256 tokens gerados a 207,8 tok/s (aceitação 126/128, log em `nsys/server_prod_gen.log`). Trace com `--trace=cuda,osrt --cuda-graph-trace=node --sample=cpu`.

Scripts em `opt/profile_work/prod_decode/` (rodar nesse diretório: `python3 ../load.py <sqlite> prod.npz`, depois `samp.py`, `steps.py`, `gaps.py`, `host.py`, `comp.py`, `s4.py`, `intra.py`, `api2.py`, e `seq.py <passo>` / `a3.py <passo>` para a linha do tempo de um passo).

Definições:
- Passo = do primeiro kernel do grafo 50 (primeiro grafo do alvo na GPU0) ao primeiro kernel do grafo 50 seguinte. 124 passos na janela de decode (13,422 a 14,672 s do trace, 1.249,6 ms). 122 passos regulares. Os 2 irregulares (passo 0 e passo 81) estão na seção 5.
- "Nenhuma GPU" = fora da união dos kernels das duas GPUs. Com as cópias contadas como ocupação, indicado à parte.
- Host = thread principal (única que chama a API CUDA). Estado do host = chamada CUDA de nível mais alto em curso. Fora de chamada = "CPU".
- Amostras de CPU: 1.391 na thread principal no decode, período médio 0,898 ms. A pilha é quebrada (binário sem frame pointer), então a atribuição é pela primeira função resolvida a partir da folha. Com 28 a 50 amostras por tipo de lacuna, os ms estimados por amostra têm erro de ±15 a 20 %.

Ressalvas: o CUPTI encarece cada chamada de API (cudaMemcpyAsync ~1,3 a 1,5 us, cudaGraphLaunch ~7 a 10 us aqui). O trace por nó de grafo infla as bolhas entre kernels dentro dos grafos. Os tempos de host e as bolhas internas são limite superior. Os tempos de kernel não mudam.

## 1. Resumo

Passo regular: 9,416 ms em média (mediana 9,316), 1,98 tokens por passo, 210 tok/s.

| Estado (média por passo regular) | ms | % do passo |
|---|---|---|
| só GPU0 (alvo, 1ª metade) | 3,527 | 37,5 |
| só GPU1 (alvo 2ª metade + MTP) | 3,924 | 41,7 |
| as duas | 0 | 0 |
| nenhuma GPU (só kernels) | 1,966 | 20,9 |
| nenhuma GPU, contando cópias como ocupação | 1,381 | 14,7 |

O tempo sem GPU se divide em duas partes:
- 1,051 ms (11,2 %) em quatro lacunas de host entre grafos, uma de cada tipo por passo: passagem GPU0→GPU1 0,161 ms, fim do alvo → MTP catch-up 0,394 ms, catch-up → draft 0,225 ms, draft → próximo passo 0,271 ms. Em todas o host sai de um `cudaStreamSynchronize` e a lacuna termina num `cudaGraphLaunch` (122 de 122 passos).
- 0,915 ms (9,7 %) dentro dos grafos, sem host envolvido: 0,454 ms são nós de cópia D2D dentro dos grafos (255 por passo), 0,097 ms são fronteiras entre os 8+6 pedaços de grafo do alvo e o resto são bolhas entre kernels (<2 us cada, infladas pelo trace por nó).

Mais 0,19 ms por passo, amortizado, de um passo inteiro sem grafo CUDA a cada 256 tokens (seção 5).

O host passa 8,120 ms por passo (86 %) bloqueado em `cudaStreamSynchronize` (57 chamadas por passo). O trabalho de CPU fora da API é 0,851 ms por passo, e 0,641 ms dele cai com as duas GPUs paradas. O host tem ~8 ms livres por passo, mas faz o preparo dos grafos depois do sync em vez de durante a execução da GPU.

## 2. Linha do tempo de um passo

Ordem no código (servidor `update_slots`): `llama_process(ctx_tgt)` do lote de verificação [token, draft] e `llama_synchronize(ctx_tgt)` (tools/server/server-context.cpp:4689-4692), `common_speculative_process` → `llama_process(ctx_dft)` catch-up do MTP com os 2 tokens (server-context.cpp:4754, common/speculative.cpp:2187), amostragem e aceitação (`post_decode`, server-context.cpp:4950-4996), `common_speculative_draft` → `llama_process(ctx_dft)` de 1 token com cabeça de saída (server-context.cpp:3931, speculative.cpp `draft()`), e o próximo lote do alvo.

| Segmento (ms por passo, 122 passos) | início médio | mediana | média | p10 | p90 | % do passo |
|---|---|---|---|---|---|---|
| alvo GPU0, grafos 50 a 71 (8 grafos) | 0 | 4,103 | 4,141 | 4,079 | 4,138 | 44,0 |
| dele, kernel ocupado | | 3,522 | 3,527 | 3,492 | 3,573 | 37,5 |
| passagem GPU0→GPU1 (lacuna B) | 4,141 | 0,144 | 0,161 | 0,135 | 0,159 | 1,7 |
| alvo GPU1, grafos 74 a 89 (6 grafos) | 4,302 | 3,410 | 3,435 | 3,368 | 3,442 | 36,5 |
| dele, kernel ocupado | | 3,155 | 3,151 | 3,112 | 3,183 | 33,5 |
| dele, cabeça de saída Q6_K (ncols 2) | | 0,430 | 0,430 | 0,429 | 0,430 | 4,6 |
| fim do alvo → catch-up do MTP (lacuna D) | 7,737 | 0,383 | 0,394 | 0,363 | 0,418 | 4,2 |
| catch-up MTP, grafo 92, GPU1, 2 tokens, 88 nós, sem cabeça | 8,131 | 0,200 | 0,200 | 0,196 | 0,205 | 2,1 |
| catch-up → draft (lacuna F) | 8,331 | 0,219 | 0,225 | 0,196 | 0,252 | 2,4 |
| draft MTP, grafo 47, GPU1, 1 token, 102 nós | 8,556 | 0,589 | 0,589 | 0,586 | 0,593 | 6,3 |
| dele, cabeça de saída Q6_K (ncols 1) | | 0,425 | 0,425 | 0,424 | 0,425 | 4,5 |
| draft → próximo passo na GPU0 (lacuna H) | 9,145 | 0,267 | 0,271 | 0,248 | 0,299 | 2,9 |
| passo | | 9,316 | 9,416 | 9,259 | 9,422 | 100 |

Divisão do tempo de GPU por passo: alvo GPU0 3,527 ms de kernel, alvo GPU1 3,151 ms (com a cabeça de 0,430), MTP 0,773 ms, todo na GPU1 (catch-up 0,192, draft 0,581 com a cabeça de 0,425). As duas cabeças de saída somam 0,855 ms (9,1 % do passo). A cabeça do draft é 73 % do grafo do draft. A passagem GPU0→GPU1 leva a ativação por `cudaMemcpyPeerAsync` de 2 × 64 KB, que o driver faz por staging no host (D2H na GPU0, H2D na GPU1) porque o P2P GPU0→GPU1 não funciona.

Contagens por passo regular: 16 `cudaGraphLaunch` (8 GPU0 + 6 GPU1 + catch-up + draft), 0 instanciação, 0 `cudaGraphExecUpdate`, 0 captura, 0 kernel fora de grafo. 57 `cudaStreamSynchronize`, 72 `cudaMemcpyAsync`, 2 `cudaMemcpyPeerAsync`, 3 `cudaEventSynchronize`. Cópias: 46 H2D pequenas para a GPU1 (514 KB, 0,100 ms), 17 P2P GPU1→GPU0 (entradas do alvo na GPU0, 226 KB), 10 D2H da GPU1 (66 KB, ids amostrados e linha h do MTP), 2 D2H da GPU0 (staging da ativação), 137 + 118 D2D dentro dos grafos (6,6 + 5,3 MB, 0,318 + 0,246 ms).

Sequência observada (passo 60, us a partir do início de cada lacuna):

Lacuna B (157 us): o `cudaStreamSynchronize` de 4,12 ms que cobre todo o alvo da GPU0 retorna só 104 us depois do fim da GPU0. Ele é o sync de `host_read_pending` da primeira divisão da GPU1 e espera as 11 cópias H2D paginadas das entradas da GPU1, que foram enfileiradas durante o alvo da GPU0 mas ficaram atrás do `cudaStreamWaitEvent` da GPU0 e só rodam depois dela (5,615 a 5,705 ms no trace do passo). Depois: segunda `cudaMemcpyPeerAsync` de 64 KB, sync de 18 us, 5 H2D pequenas, sync de 7 us, 6 `cudaGraphLaunch`.

Lacuna D (379 us): `cudaEventSynchronize`, H2D de 32 KB (`set_h_nextn_rows`, linha pendente do MTP) com sync de 15 us, CPU de 157 us (`llama_process(ctx_dft)`: lote, contexto de memória, estado do k-pool, reconstrução e alocação do grafo), CPU de 75 us (`set_inputs`, com `set_input_kpool`), 13 H2D pequenas, sync de 28 a 40 us esperando essas cópias, `cudaGraphLaunch` do grafo 92.

Lacuna F (183 us): CPU de 46 us e de 55 a 77 us (preparo do `llama_process` do draft, que começa durante o grafo 92: amostragem do alvo, aceitação, `common_speculative_draft`), 14 H2D pequenas, sync de 32 a 45 us, `cudaGraphLaunch` do grafo 47. Logo depois, D2H de 32 KB e 2 × 40 B e um sync de 600 us esperando o draft inteiro.

Lacuna H (265 us): 12 syncs vazios, CPU de 28 us, `cudaStreamWaitEvent`, CPU de 138 a 152 us (fim do draft, servidor monta o lote [token, draft], `llama_process(ctx_tgt)`: contexto de memória, estado do k-pool, `set_inputs`), 16 cópias P2P GPU1→GPU0 das entradas, sync de 18 us, 8 `cudaGraphLaunch` da GPU0.

## 3. Host nas lacunas

| Lacuna (ms por passo) | total | CPU fora da API | sync | memcpy (API) | graph launch (API) | outras API |
|---|---|---|---|---|---|---|
| B passagem GPU0→GPU1 | 0,161 | 0,007 | 0,116 (0,089 de cauda do sync do alvo, 0,027 em 4 syncs curtos) | 0,012 | 0,013 | 0,014 |
| D fim do alvo → catch-up | 0,394 | 0,284 | 0,064 (6 syncs) | 0,030 (14,6 chamadas) | 0,009 | 0,007 |
| F catch-up → draft | 0,225 | 0,147 | 0,043 (3,8 syncs) | 0,027 (16,6) | 0,008 | 0 |
| H draft → próximo passo | 0,271 | 0,190 | 0,037 (16 syncs) | 0,030 (17) | 0,013 | 0,001 |
| soma | 1,051 | 0,628 | 0,260 | 0,099 | 0,043 | 0,022 |

Amostras de CPU nas lacunas (ms por passo estimados por contagem × 0,898 ms / 122):

| Categoria | D | F | H | B | soma |
|---|---|---|---|---|---|
| `std::vector<uint32_t>::_M_fill_append` (k-pool `rep_gen.resize`, 4 MB) | 0,110 | 0 | 0,044 | 0 | 0,154 |
| montagem/divisão/alocação do grafo (`gallocr_reserve_n_impl`, `sched_split_graph`, `build_*`, `ggml_format_name`, `~llm_graph_result`) | 0,074 | 0,052 | 0,022 | 0 | 0,148 |
| `memset` (reset do grafo, `is_rep` do k-pool) | 0,022 | 0,044 | 0 | 0 | 0,066 |
| `set_input_kpool` / `kpool_layout_update` | 0,015 | 0,015 | 0,029 | 0 | 0,059 |
| servidor, common, sampler | 0,022 | 0 | 0,029 | 0 | 0,051 |
| `cudaStreamSynchronize` | 0,052 | 0,052 | 0,015 | 0,147 | 0,266 |
| `cudaMemcpyAsync`, launch, outra API | 0,044 | 0,036 | 0,066 | 0,074 | 0,220 |
| outro libllama/ggml, SO | 0,029 | 0,007 | 0,022 | 0 | 0,058 |
| amostras | 50 | 28 | 31 | 30 | 139 |

Na janela inteira, `_M_fill_append` tem 42 amostras (0,30 ms por passo de host). Metade cai nas lacunas e a outra metade enquanto o grafo 92 roda (preparo do draft sobreposto à GPU), então ela também alonga a lacuna F.

## 4. Tempo de host recuperável, em ordem

Percentuais sobre o passo de 9,416 ms. Os itens se sobrepõem em parte (os itens 2, 3 e 5 encolhem as mesmas lacunas que os itens 1 e 4 escondem). Teto do que é recuperável no host: as quatro lacunas (1,051 ms, 11,2 %) mais o passo sem grafo amortizado (0,19 ms, 2,0 %), ou seja, de 9,42 para ~8,2 ms por passo, ~+15 % em tok/s.

| # | Causa | ms/passo | % | Onde | Correção |
|---|---|---|---|---|---|
| 1 | Catch-up do MTP (grafo 92) só é preparado depois que o host sincroniza o alvo inteiro. Ele não depende da amostragem no host (usa os tokens do próprio lote e as linhas h do alvo, que ficam na GPU) | 0,36 (de 0,394) | 3,8 | tools/server/server-context.cpp:4689-4692 (`llama_synchronize` dentro do `yield_to_queue`) e 4754 (`common_speculative_process`); common/speculative.cpp `process()` | chamar `common_speculative_process` antes do `llama_synchronize(ctx_tgt)`, com a ordem entre contextos por evento (já existem `ev_h_nextn_written`/`ev_h_nextn_read` em src/llama-context.cpp `get_h_nextn_rows`/`set_h_nextn_rows`). O preparo de 0,28 ms roda durante os 3,4 ms do alvo na GPU1 e o grafo 92 entra na fila logo atrás dele |
| 2 | Estado do k-pool refeito em todo `llama_decode`/`llama_process` (3 por passo): `kpool_st` nasce vazio em cada contexto de memória e `rep_gen.resize(kv_size*n_stream, 0)` preenche 1M células × 4 B = 4 MB. O contador `generation`, feito para evitar esse preenchimento, nunca é aproveitado. Mais `std::vector<uint8_t> is_rep(n_cells)` de 1 MB em todo `set_input_kpool` com preenchimento (no decode sempre, `n_new_g > n_new`) | 0,20 no caminho crítico (0,30 de host) | 2,1 | src/llama-memory-hybrid-idx.cpp `apply()` (`kpool_st = std::make_unique<kpool_state>()`, linha 572), `kpool_build_state()` (linha 665), `set_input_kpool()` (`is_rep`, ~linha 872) | manter `kpool_state` em `llama_memory_hybrid_idx` (persistente entre contextos) para o `generation` funcionar como previsto. Trocar `is_rep` por um bitmap persistente ou escolher as células de preenchimento sem varrer o cache. Sem código: `LLAMA_MTP_N_CTX` pequeno (com `LLAMA_MTP_KV_WINDOW`) reduz o preenchimento do contexto do MTP, que também tem 1M células nesta configuração |
| 3 | Entradas do host por `cudaMemcpyAsync` de memória paginável, uma por tensor (46 H2D + 17 P2P por passo), e um `ggml_backend_synchronize` por divisão só para liberar o buffer do host (`host_read_pending`) | 0,25 (syncs 0,15 + API 0,10) | 2,6 | ggml/src/ggml-backend.cpp `ggml_backend_sched_compute_splits` (sync de `host_read_pending`, ~linha 2316) e `ggml_backend_sched_copy_input` (caminho `fast_async_host_input`); ggml/src/ggml-cuda/ggml-cuda.cu:3011 (`set_tensor_async`) | copiar as entradas de cada divisão para um buffer fixado (pinned) em anel de 2, um único H2D por divisão, e trocar o sync por um evento que o host só espera antes de reescrever o mesmo slot |
| 4 | Lote seguinte do alvo montado só depois do draft: posições, máscaras e índices do k-pool já são conhecidos quando a aceitação termina, só os 2 ids dependem do draft | 0,15 a 0,20 (de 0,271) | 1,6 a 2,1 | tools/server/server-context.cpp `update_slots` (~3880-3960 e 4689), common/speculative.cpp `draft()` | preparar o ubatch e as entradas do alvo durante os 0,59 ms do grafo 47 e, depois do sync, escrever só os 2 ids (8 B). Alternativa: ler o id amostrado no backend direto da GPU (get_rows do tensor amostrado) sem ida ao host |
| 5 | Contexto do MTP reconstrói e realoca os dois grafos a cada chamada: o catch-up (sem saída) e o draft (com saída) alternam, e o reuso exige `gf_res_prev_active == res`, que nunca vale na alternância. São `build_graph` + `ggml_backend_sched_alloc_graph` duas vezes por passo | ~0,15 | 1,6 | src/llama-context.cpp `process_ubatch` (linha 1909), `get_gf_res_prev` (linha 3056) | dar ao contexto do MTP duas lanes de scheduler (o mecanismo `lane_switch` em src/llama-context.cpp:811 já existe, hoje só para split tensorial), uma por grafo, sem o `gf_res_prev_active = nullptr` que é específico do backend meta |
| 6 | Passagem GPU0→GPU1 serializada: as entradas H2D da GPU1 ficam atrás do evento da GPU0, o host espera por elas antes de lançar a GPU1 e a segunda cópia de ativação tem sync próprio | 0,13 (de 0,161) | 1,4 | ggml/src/ggml-backend.cpp `ggml_backend_sched_compute_splits` (ordem cópia/evento/sync) | enfileirar as entradas da GPU1 antes do `cudaStreamWaitEvent` (ou em memória fixada, item 3) e lançar os grafos da GPU1 logo atrás do evento, sem sync do host. Sobra o tempo da cópia de 2 × 64 KB |
| 7 | A cada 256 tokens o `n_kv` cruza o múltiplo de 256, o grafo muda, o ggml-cuda reinicia o warmup e roda um passo inteiro sem grafo CUDA (5.724 kernels lançados um a um, 171 syncs, passo de 33,1 ms) e recaptura no seguinte (+0,6 ms) | 0,19 amortizado (24,2 ms por 256 tokens) | 2,0 | ggml/src/ggml-cuda/ggml-cuda.cu:3590-3596 (`warmup_complete = false` em mudança de propriedade), src/llama-kv-cache.cpp:1321 (`n_pad = 256`) | recapturar direto (`cudaGraphExecUpdate`) quando só as dimensões mudam num grafo já aquecido, ou padding maior do `n_kv` no decode (1024 a 2048, a confirmar o custo da atenção) |
| 8 | Linha h pendente do MTP faz ida e volta pelo host: `get_h_nextn_rows` (D2H 32 KB) e no passo seguinte `set_h_nextn_rows` (H2D síncrono, sync de 15 us) | 0,03 | 0,3 | src/llama-context.cpp:1707-1730, common/speculative.cpp `process()` | cópia D2D da linha na GPU |
| 9 | `slot.spec_prompt = slot.prompt.tokens.get_text_tokens()` copia o prompt inteiro a cada passo | 0,015 a 32K, cresce linear com o contexto (~4 MB por passo a 1M) | 0,2 | tools/server/server-context.cpp:3906 | passar referência ou só o sufixo novo |
| 10 | Primeiro passo do decode: 14 instanciações de grafo (7,8 ms) e 14 destruições (1,8 ms) na troca de ubatch 4 → 2 | 10,5 ms por requisição | 0,9 em 256 tokens | ggml/src/ggml-cuda/ggml-cuda.cu (captura por chave de grafo) | fixo por requisição, só pesa em respostas curtas |

Do lado da GPU (não é host, mas está no caminho crítico porque só uma GPU trabalha por vez):
- Nós de cópia D2D dentro dos grafos: 255 por passo, 0,565 ms, dos quais 85 cópias de 256 B custam ~0,2 ms (2,6 us cada, contra ~1 us de um kernel pequeno). Vêm de `ggml/src/ggml-cuda/cpy.cu:475` (cpy contíguo do mesmo tipo vira `cudaMemcpyAsync` D2D) e `ggml/src/ggml-cuda/concat.cu:251-252`. Trocar por kernel de cópia (ou fundir) recupera estimados 0,25 a 0,3 ms por passo.
- Cabeça de saída do draft: 0,425 ms por passo para 1 token sobre 248K de vocabulário. Na literatura, o draft usa vocabulário reduzido (EAGLE-3 com vocabulário de draft de 32K, FR-Spec com vocabulário ordenado por frequência). É ideia a testar, não foi medida aqui.

## 5. Passos irregulares

| Passo | ciclo ms | o que acontece |
|---|---|---|
| 0 | 19,87 | primeiro passo com ubatch de 2: 13 capturas, 14 `cudaGraphInstantiate` (7,77 ms), 14 `cudaGraphExecDestroy` (1,79 ms), 2.476 launches durante captura |
| 81 | 33,07 | posição ~32.000 = 125 × 256: `n_kv` passa de 32.000 para 32.256, grafo novo, warmup reiniciado, execução sem grafo CUDA (5.724 kernels, 5.316 `cudaLaunchKernelExC`, 171 syncs somando 12,2 ms) |
| 82 | 9,98 | recaptura com 12 capturas e 13 `cudaGraphExecUpdate` (sem instanciação nova) |
| 123 | 9,84 | último passo, 192 kernels fora de grafo (fim da geração) |

O log confirma o reuso de grafo do alvo (`graphs reused = 125`, `graph reallocs = 0`). Esse contador é só do contexto do alvo e não cobre o contexto do MTP (item 5).
