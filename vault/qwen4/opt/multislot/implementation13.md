# Implementação, rodada 13: pausas da geração com 4 agentes em contexto cheio (2026-12-08 08:05 a 09:10)

Veredito: nenhum ganho mantido. 4 agentes gerando com contexto cheio (~977K somados): base 605,8 tok/s (passo 12,33 ms, GPU0 88 % 204 W, GPU1 96 % 186 W) contra 610,8 tok/s (passo 12,21 ms, GPU0 94 % 212 W, GPU1 95 % 194 W) com o empacotamento das entradas (item 3), +0,83 %, abaixo do ~1 % distinguível com `--ids2` (duas bases diferiram 0,4 %). Revertido e registrado. Saída idêntica: os 8 md5 da corrida de decisão são os da base. Pico de VRAM 15556 MiB nas duas.

## Item 1: GPU1 esperando o lançamento do seu grafo

O que o rastreio mostra (`results/multislot/full_nsys_t75g_G.sqlite`, scripts `results/multislot/impl13/gl.py`, `gl2.py`, `gl3.py`, números em `impl13/notes_trace.md`):
- Todo início de decode (alvo, catch-up e rascunho, 3,1 por passo) é o mesmo padrão: `ggml_backend_meta_graph_compute_impl` (`ggml/src/ggml-backend-meta.cpp`, laço `for j` dos subgrafos) lança o subgrafo 0 na placa 0 e depois na placa 1, na mesma thread. Entre as duas chamadas há 5,4 us de host (média). Não há atualização de grafo, upload de entrada nem espera de stream entre elas.
- A chamada `cudaGraphLaunch` da placa 0 dura 14,2 us (mediana, alvo) a 27,2 us (rascunho). A GPU0 começa ~5 us depois do início da chamada, a GPU1 ~11,5 us depois do início da própria chamada. Defasagem do início dos grafos, GPU1 menos GPU0: mediana 26,7 us por início de decode.
- Os 0,16 ms por passo de `cudaGraphLaunch` dentro das pausas da GPU1 são o tempo de chamada que cai dentro da pausa dela, não o custo no caminho crítico. A GPU0 é a placa mais lenta (grafos 10,55 contra 10,44 ms por passo) e nos all-reduce a GPU1 espera a GPU0 119 us por passo, a GPU0 espera a GPU1 98 us. A parte da defasagem que atrasa o passo é a espera da GPU0 no primeiro all-reduce de cada decode: 47 us por passo (pausas acima de 200 us) a 74 us por passo (todos os inícios de decode), sob o rastreio, que infla as chamadas.
- O que muda e o que não muda: lançar a placa 1 primeiro ou alternar a ordem não reduz nada, porque o primeiro all-reduce espera a última placa a começar e o trabalho das duas é quase igual. Só lançar as duas ao mesmo tempo (segunda thread de lançamento) ou um grafo único por decode tira essa defasagem.
- Não implementado. Motivo: o teto medido é 0,4 a 0,6 % do passo sob rastreio (menos sem rastreio, inferência), abaixo do que uma corrida de decisão distingue. A segunda thread rodaria `ggml_backend_cuda_graph_compute` da placa 1 em paralelo, inclusive no caminho de captura e avaliação direta do grafo (cuBLAS por placa compartilhado, pools, contadores estáticos), e no host ela ficaria na CPU 15, irmã de hyperthread da thread principal na CPU 14 (`opt/pin_server.sh`), com espera por futex de alguns us ou giro que tira ciclos da principal. Segurança não provável nesta rodada para um ganho que a corrida não mostra.

## Item 2: preparar o decode do rascunho MTP durante o catch-up

Não feito. O que bloqueia, pelo código (`common/speculative.cpp`, `draft()` a partir da linha ~2504):
- O lote do rascunho é decidido pela aceitação do alvo: `dp.pos0`, `dp.id_last`, a linha de estado `draft_row[seq_id]` (linha de h_nextn do último token aceito) e, no modo mesclado, os pares de catch-up adiados (`add_deferred`) dependem de quantos tokens de cada slot foram aceitos. A aceitação sai da amostragem dos logits do alvo, que só começa quando o alvo termina. O catch-up é enfileirado antes dessa amostragem (`LLAMA_MTP_EARLY`) e acaba na GPU antes de a amostragem e o pós-processamento terminarem no host (pausa antes do rascunho no rastreio: 261 a 332 us na GPU0, com 228 a 254 us de host do último sync até o lançamento). Não existe janela de GPU ocupada depois de a forma do lote estar conhecida.
- `decode_prepare` recusa lotes com linhas de estado (`has_state_row`) e memória que não seja `llama_memory_hybrid_idx`. A memória do contexto MTP é um `llama_kv_cache`, que tem `prep_save/prep_restore` desde a rodada 12, mas a apara com nova tentativa (478d44122) chama `llama_memory_seq_rm` nessa memória (`speculative.cpp:2135`, `:2456`), sem desfazer.
- Caminhos possíveis, nenhum seguro nesta rodada: (a) reordenar o servidor para preparar o rascunho logo depois da amostragem e antes do trabalho de texto do pós-processamento. Teto medido na rodada 11: 0,08 ms (0,6 %). (b) Preparar especulando aceitação total dos 4 slots e descartar caso contrário. A aceitação por slot é 0,827, os quatro aceitos em ~47 % dos passos, ganho esperado ~0,07 ms por passo (inferência), e exige estender `decode_prepare` a linhas de estado e ao cache do MTP com desfazer da apara.

## Item 3: trabalho de host dentro das pausas que pode sair da frente do lançamento

O que o rastreio mostra (`impl13/gl4d.py`, `gl5.py`, `upl.py`):
- Pausas acima de 30 us por passo, GPU0 / GPU1, sob o rastreio: antes do alvo 451 / 523 us, antes do rascunho 261-332 / 297-379 us, antes do catch-up 64-66 / 98-105 us.
- Logo antes do lançamento do alvo e do rascunho há um bloco de 26 a 32 `cudaMemcpyAsync` H2D (16 entradas do grafo x 2 placas: 16, 16, 144, 65536, 64, 96, 96, 48, 128, 64, 64, 68, 64, 96, 32, 64 B no alvo), ~100 us por decode, inteiro dentro da pausa. São as entradas em memória de host da divisão meta, copiadas pelo agendador na hora do cálculo (`ggml_backend_sched_compute_splits`, caminho `fast_async` com `GGML_META_FAST_HOST_INPUT=1`). O t68 tinha o mesmo bloco: o `LLAMA_DECODE_PREP` só tirou da frente as tabelas de pools.
- O que mudou (chave `GGML_SCHED_INPUT_PACK=1`, padrão desligado):
  - `ggml/src/ggml-backend.cpp`: no caminho `fast_async`, entradas de até 4096 B de uma divisão em backend meta vão para o lote de entradas e são enviadas juntas no `flush` antes do cálculo da divisão (mesma ordem de stream). `flush` passa a devolver se ainda há leitura de host pendente.
  - `ggml/src/ggml-backend-meta.cpp`, `ggml_backend_meta_set_tensors_packed` (cabeçalho próprio `ggml/include/ggml-meta-input-pack.h`): as entradas espelhadas e contíguas vão num envio por placa, as outras pelo `ggml_backend_meta_set_tensor_async` de antes. Todas as placas aceitam o lote (verificação sem enfileirar) antes de qualquer envio.
  - `ggml/src/ggml-cuda/batch-copy.cu` e `ggml-cuda/input-pack.cuh` (proc address `ggml_backend_cuda_set_tensors_packed`, registrado em `ggml-cuda.cu`): as entradas são copiadas pela CPU para uma fatia de um anel de memória fixada e mapeada (8 fatias de 64 KiB por contexto CUDA), e um kernel no stream da placa escreve cada uma no seu endereço. A fatia só é reescrita depois do evento gravado atrás do kernel que a leu. Os bytes que chegam à placa e a ordem em relação ao grafo são os mesmos do envio por entrada.
  - Contagem no log a cada 5000 chamadas (`GGML_SCHED_INPUT_PACK calls`).
- Teste funcional em segundos (`prep_fallback_test.py`, contexto curto, chave ligada com `LLAMA_DECODE_PREP=1`): fases D e E com os md5 da t75 (d2922ff3, ec4d811a, bbc3e562, e2a54014, 33a0091a, d90cb8aa, ac7d4ccb, eae9210e). Log: "calls 2, inputs packed 25, not mirrored 0, refused 0", 295 preparações lançadas.
- Corrida de decisão `full_i13_n4` (`bin_wip_t77_ur`, ambiente e argumentos da `full_i12_n4` mais `GGML_SCHED_INPUT_PACK=1`):

| corrida | tok/s, 4 quentes | passo | GPU0 | GPU1 | VRAM | prefill rodada 1 | md5 |
|---|---|---|---|---|---|---|---|
| base guardada `full_i12_n4` (t75) | 605,8 | 12,33 ms | 88 % 204 W | 96 % 186 W | 15556 MiB | 6764 tok/s | d885f7f1 fb480d8e 3bcdfe47 45a50448 97302e02 acb7900a 8685b00d f1cdbf2d |
| `full_i13_n4` (t77, pacote) | 610,8 | 12,21 ms | 94 % 212 W | 95 % 194 W | 15556 MiB | 6757 tok/s | os mesmos 8 |

  1153 preparações, 1153 lançadas, aceitação 0,827 (igual), nenhuma recusa do pacote, nenhuma linha de erro no log.
- Decisão: +0,83 % em tok/s (passo -0,12 ms, -1,0 %) fica abaixo do ~1 % distinguível. Revertido. O passo caiu o que o rastreio previa para as chamadas tiradas (~0,1 ms), então o ganho é provavelmente real (inferência), mas a corrida não o separa do ruído. Mantê-lo pediria a validação inteira (8 servidores) por 0,8 %. Aqui a regra do custo das corridas e o "não pare" do objetivo apontam para lados opostos: a decisão de gastar a validação é do usuário. O patch está em `results/multislot/impl13/input_pack.patch` (aplica limpo sobre 1aee4af60, `git apply`).

## Validação

Nada mantido, nada validado (977K, state_func_set, mtp_room_test, prep_fallback_test completo, ms_qa, vazamento e chegada não rodados).

## Pausa que sobra por passo na geração com 4 agentes quentes

Medido sob o rastreio do t75 (passo 12,92 ms, sem rastreio 12,33 ms, inflação 0,59 ms). Sem rastreio novo nesta rodada.

| por passo, sob o rastreio | GPU0 | GPU1 | causa | removível? |
|---|---|---|---|---|
| pausa antes do alvo (fim do rascunho até o alvo) | 465 us | 539 us | amostragem do rascunho dos 4 slots (D2H, sincronizações, CPU), lote do alvo, upload de 16 entradas (~100 us), lançamento | só o upload: medido -0,12 ms de passo com o pacote (sem rastreio, alvo e rascunho somados), abaixo do limiar de decisão. A amostragem depende do token |
| pausa antes do rascunho (fim do catch-up até o rascunho) | 303 us | 347 us | amostragem e aceitação do alvo, pós-processamento, preparação do rascunho, upload de ~15 entradas | upload: incluído acima. Preparação do rascunho: bloqueada (item 2), até ~0,07-0,08 ms (inferência) |
| pausa antes do catch-up | 66 us | 103 us | lançamento do catch-up depois de esperar o alvo | não identificada parte móvel |
| transições grafo e kernel do all-reduce (< 5 us cada, ~178 por passo) | 331 us | 325 us | um grafo CUDA por subgrafo e o all-reduce fora do grafo | só com o all-reduce dentro de um grafo por decode (fichas de chegada na placa em vez do contador do host). Ideia própria, a pesquisar antes de qualquer GPU. Valor desconhecido: parte disso é inflação do rastreio |
| defasagem do lançamento (espera da GPU0 no 1º all-reduce, dentro do ocupado) | 47-74 us | 0 | item 1 | só com lançamento paralelo ou grafo único, 0,4-0,6 % no teto |
| espera pela outra placa nos all-reduce (dentro do ocupado) | 98 us | 119 us | desequilíbrio de trabalho entre as placas | não por host |
| resto | ~25 us | ~80 us | | |
| total parado | 1,19 ms (90,8 % ocupada) | 1,39 ms (89,2 %) | | |

Sem rastreio, descontando os 0,59 ms de inflação como se caíssem todos na pausa (inferência): ~0,60 ms parada na GPU0 e ~0,80 ms na GPU1 por passo de 12,33 ms. Disso, a parte com causa conhecida e mecanismo pronto é o upload das entradas, 0,12 ms medido (o pacote, revertido por estar abaixo do limiar). A defasagem de lançamento e a preparação do rascunho somam no teto ~0,12-0,15 ms sob rastreio, cada uma abaixo do limiar e sem implementação segura nesta rodada. O resto é amostragem dependente do token e as transições entre grafos, cuja parte real sem rastreio não está medida. Ainda há trabalho a tirar das GPUs nesse regime, em pedaços de 0,5 a 1 % cada, e o maior sem medida própria são as transições grafo e all-reduce.

## Corridas de GPU

3 servidores: 2 do teste funcional curto (o primeiro desperdiçado por erro meu: o contador do pacote estava em nível INFO, que o servidor não mostra, então a corrida não provou que o caminho era usado. Recompilei com WARN e repeti) e 1 corrida de decisão. Compilações: t76, t77 e a recompilação de `build/` a partir do HEAD. Nenhum rastreio novo.

## Estado final

- Binário a usar: `$MODELS_DIR/qwen4/bin_wip_t75_ur` com `LLAMA_DECODE_PREP=1 LLAMA_KPOOL_DEVTAB_BATCH=1` (sem mudança). `bin_wip_t76{,_ur}` e `bin_wip_t77{,_ur}` contêm o pacote revertido: não usar.
- Fork: HEAD 1aee4af60, árvore limpa, nada commitado nem enviado. `build/` recompilado do HEAD: `libllama` e `libggml-cuda` iguais por cmp aos de `bin_wip_t75`, `libggml-base` difere (hash de commit embutido, como na rodada 12).
- Nenhum `llama-server` rodando. nvidia-smi às 09:09: GPU0 1 MiB, 0 %, 59,2 W. GPU1 1 MiB, 0 %, 54,9 W.
- Nenhuma linha "NVRM: Xid" desde 08:20. Swap 0. `pin_server.sh` (PID 8376) intacto. Fila de qualidade r5 terminou sozinha (r5.done 09:02) antes de qualquer compilação.
- Logs dos servidores: `full_server_i13fbon_n4.log`, `full_server_i13fbon2_n4.log`, `full_server_i13_n4.log`, todos terminam em "cleaning up before exit..." seguido de `decode_prep: prepared N launched N dropped (... 0 ...)`. Nenhuma linha de erro, abort ou assert (a única ocorrência de "abort" é o aviso padrão "failed to fit params ... SPLIT_MODE_TENSOR, abort", presente também na base).
- Arquivos novos fora do fork: este arquivo, `results/multislot/impl13/` (scripts de análise, `notes_trace.md`, `input_pack.patch`, saídas de compilação), `results/multislot/full_i13*`, `full_server_i13*`, `results/build_t76.log`, `results/build_t77.log`. `live_slot0..3.txt` receberam os textos (acrescentados).
