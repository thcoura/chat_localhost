# PLE n-gram fora do caminho crítico (qwen4exp, llama-p2p p2p-v14, 2026-12-04)

Base: llama-p2p HEAD 5f7e5fdcc. Modelo Qwen4-35B-A3B UD-Q3_K_XL. Nada foi compilado nem executado na GPU.
Patch: `ple_option_A.diff` (não aplicado, `git apply --check` limpo sobre o HEAD).

## Veredito

A busca PLE na CPU custa cerca de 2 % do prefill e quase nada na geração (nsys de 121K abaixo). Ela não explica a
subutilização das GPUs. O `-ot per_layer_token_embd=CPU` não muda nada no posicionamento da tabela, só desliga o pipeline
paralelo e as lanes por causa da checagem genérica `has_tensor_overrides()`. Recomendado: opção A (gather no host para um
tensor de entrada, desquantização na GPU) com a checagem de overrides restrita aos overrides que de fato movem tensores.
Ganho esperado: prefill +1,5 a 2,5 %, geração sem mudança, saída bit a bit idêntica.

## 1. Onde a busca entra no grafo

| Item | Valor (GGUF e código) |
|---|---|
| Tabela | `per_layer_token_embd.weight` IQ4_NL [128, 160.003.584], 11.520.258.048 B, 72 B por linha |
| Cabeças | `ple.ngram_size`=3, `heads_per_ngram`=8, 16 cabeças (8 de bigrama, 8 de trigrama), `head_dim`=128 |
| Camada | `ple.layers`=[1], só a camada 1 (`hparams.is_ple`). O grafo MTP (`graph_mtp`) não usa PLE |
| Entrada | `llm_graph_input_qwen4exp_ple::rows` I32 [16 x n_tokens] (qwen4exp.cpp:1311) |
| Hash | no host em `set_input`: token atual + 2 anteriores, multiplicadores int64 e xor, `% vocab[h] + offset[h]`, EOS corta a janela |
| Gather | `ggml_get_rows(per_layer_tok_embd, rows)` + reshape para F32 [2048, n_tokens] (`build_inp_ple`) |
| Consumo | `build_ple` na camada 1: `ple_key`/`ple_value` (mul_mat), normas por stream hc, gate, conv causal dilatada |
| Por token | 16 linhas = 1152 B brutos (IQ4_NL), 8192 B em F32 depois do gather |
| Dependência da GPU | nenhuma. Índices dependem só dos ids de token e do histórico de tokens no host |

Histórico n-gram por sequência: fica nas células do KV de atenção, campo `ext.tok`, gravado em `apply_ubatch`
(llama-kv-cache.cpp:1189-1207) antes do `set_input`, lido por `get_prev_tokens` via `seq_pos_tok_le`
(llama-kv-cells.h:395). Serialização: `state_read` repõe `ubatch.token[i] = ext.tok` e chama `apply_ubatch`
(llama-kv-cache.cpp:2818-2869). Embd multimodal usa `ple_image_token_id`. Tokens com mais de uma sequência são recusados
(assert `n_seq_id == 1`). O histórico da conv da PLE (kernel 4, dilatação 3, 9 posições x hc_dim) fica no estado recorrente
`get_p_l(il)` na GPU e é serializado com o estado recorrente. Nenhum dos dois depende de onde o gather roda.

Fatos de carregamento que mudam a análise:
- `--lazy-mode` padrão `auto`: tensores marcados acima de 4 GiB são lidos sob demanda. A tabela vai para o buffer
  CPU lazy, mmap com `POSIX_MADV_RANDOM` (llama-mmap.cpp:745), e cada ubatch chama `llama_prefetch_rows`
  (madvise WILLNEED por faixa de página).
- O ramo lazy retorna o buffer CPU antes de os overrides serem avaliados (llama-model-loader.cpp:1362 contra 1389).
  Sem lazy, a tabela é `LLM_TENSOR_LAYER_INPUT` e cai em `dev_input`, que é sempre a CPU (llama-model.cpp:1943).
  Logo `-ot per_layer_token_embd=CPU` é inócuo para a tabela. O único efeito é `has_tensor_overrides() == true`.
- `token_embd` (IQ4_NL, 286 MB) também fica na CPU (camada de entrada). O grafo sempre começa com um split de CPU
  (`get_rows` do token_embd). A PLE foi colocada de propósito no mesmo split (qwen4exp.cpp:481). Estruturalmente a PLE
  na CPU é igual ao token_embd na CPU, que o upstream tolera com pipeline paralelo.

## 2. Quanto custa hoje (nsys `fork_gen_121k`, layer, ub 256, -ts 57,43, prefill de 121K)

- Janela de prefill de 24 s: GPU0 ocupada 68,4 %, GPU1 39,8 %. GPU0 tem 428 buracos acima de 200 us, mediana 14,2 ms,
  soma 7,1 s (um por ubatch).
- Thread principal durante os buracos da GPU0 (7819 amostras, cerca de 1 kHz): esperas em cuStreamSynchronize,
  cuEventSynchronize e sched_yield 47 %, lançamento de kernels 15 %, madvise do prefetch PLE 4,6 % (317 + ordenação 45),
  set_input_kpool 3,2 %, atualização de CUDA graph 2,7 %, dequantize_row_iq4_nl 1,4 % (parte da thread principal no
  split de CPU, os 7 workers fazem o resto em paralelo).
- Atribuível à PLE: 0,4 a 0,5 s dos 7,1 s de ociosidade da GPU0, cerca de 2 % do tempo de prefill. O madvise sozinho
  custa 0,7 a 0,9 ms por ubatch de 256 com page cache quente.
- Geração (janela final): 22 amostras de dequant e 8 de madvise. Desprezível.
- O grosso da ociosidade da GPU0 é o host esperando a GPU1 (bolha do split por camadas e leituras por ubatch) e o custo
  de lançamento. Isso é inferência a partir das amostras, as pilhas acima de libcuda estão quebradas. Nenhuma opção
  de PLE mexe nisso.
- Pipeline paralelo já medido com LLAMA_PP_ALLOW_OVERRIDES=1: prefill +1,7 % (121K) e +4,6 % (300K), geração -2,6 %
  e -1,4 %, +0,5 GB de VRAM (RESULTADOS_QWEN4.md:76).

Risco não medido: page cache frio. Com a tabela lazy, cada linha nova é uma falta de página de 4 KiB no NVMe. Um prompt
longo inédito toca quase a tabela inteira (2,8 M páginas). O nsys acima parece quente (madvise barato, sem pilhas de falta
de página dentro do dequant).

## 3. Opções

Bytes por token pelo PCIe só da PLE. O token_embd soma mais 8192 B/token em todas.

| | Hoje | A: gather no host, desquant na GPU | A-f32: gather e desquant no host | B: zero-copy UVA | C: prefetch do próximo ubatch |
|---|---|---|---|---|---|
| Bytes/token | 8192 (F32, cópia síncrona) | 1152 + 4 (ids) | 8192 | cerca de 2048 lidos pela GPU (16 x 128 B, latência) | igual a A ou hoje |
| Trabalho no host | hash, madvise, split CPU (8 threads, despacho do threadpool) | hash, memcpy de 72 B por linha com prefetch de software | hash, desquant 2048 valores/token numa thread | hash | igual, mas numa thread auxiliar |
| Split CPU da PLE | sim | não | não | não | não |
| Upload | cópia não-INPUT: sincroniza a GPU0 e copia bloqueando | entrada do host comum (assíncrona sem PP) | idem | nenhum | idem A |
| Split por camadas | ok | ok, GET_ROWS fixado em `dev_layer(1)` | ok | precisa de buffer host mapeado aceito pelo backend CUDA | ok |
| Pipeline paralelo | ok (gate) | ok, caminho FLAG_INPUT com evento por cópia, igual aos tokens | ok | ok, mas o kernel espera o PCIe dentro do stream | precisa de anel de staging com pelo menos n_copies |
| Lanes (-sm tensor) | ok (gate). Lê só pesos e entradas da lane | ok via GGML_META_FAST_HOST_INPUT. Verificar GET_ROWS de entrada no meta | ok | cada GPU lê o host (2x PCIe) | complicado |
| Contexto MTP | não usa PLE | não afeta | não afeta | não afeta | não afeta |
| Reuso de grafo e CUDA graphs | ok | ok, endereços estáveis, cópia antes do launch | ok | ok | staging rotativo quebra o reuso ou exige cópia extra |
| Exatidão | referência | idêntica (d x kvalue exato em F32 nos dois lados) | idêntica | idêntica | idêntica |
| Tamanho da mudança | | pequeno (1 arquivo + callback) | pequeno | grande (buffer type novo, registro de 11,5 GB, perde o lazy) | médio a grande |
| Ganho estimado no prefill | | +1,5 a 2,5 % (com PREFETCH_ONCE) | cerca de +1 % (desquant serial come parte) | parecido com A, mais risco | +0,3 % além de A |

Por que não B: exige `cudaHostRegister` do mmap de 11,5 GB (fixa toda a tabela em RAM, acaba com o lazy) ou cópia para
memória pinned, mais um buffer type que o scheduler aceite como acessível pela GPU. O ganho sobre A é só tirar o memcpy de
0,1 a 0,3 ms do host, trocado por um kernel preso à latência do PCIe no stream da GPU0.

Por que não C agora: os índices do ubatch k+1 dependem do `ext.tok` aplicado e o grafo é reutilizado com o mesmo tensor de
entrada. Fazer o gather do k+1 durante o k precisa de um anel de buffers e de uma cópia extra ou de entradas rotativas.
Sobram 0,1 a 0,3 ms por ubatch para esconder depois de A. Na geração não há o que antecipar (o próximo token sai da
amostragem).

## 4. Opção A: mudanças mínimas (ple_option_A.diff)

`src/models/qwen4exp.cpp`
- `LLAMA_PLE_HOST_GATHER=1` liga o caminho. `qwen4exp_ple_host_gather()` exige tabela em buffer host, contígua e com 16
  linhas concatenáveis numa linha do mesmo tipo (blocos IQ4_NL de 32 independentes). Fora disso cai no caminho antigo.
- `build_inp_ple`: cria `raw` (tipo da tabela, [2048, n_tokens]) e `rows` I32 [n_tokens] identidade, ambos entrada.
  `ggml_get_rows(raw, rows)` desquantiza na GPU. A linha de 2048 cumpre `ne[0] % QK_K == 0` exigido pelo GET_ROWS
  IQ4_NL do CUDA (ggml-cuda.cu:4356-4360), a de 128 não cumpriria. Nome `ple_embd_dev` com `il` da camada PLE.
- `set_input`: depois do hash, prefetch de software das linhas e `memcpy` de 72 B por linha direto em `raw->data`
  (buffer host) ou num staging. `can_reuse` checa `raw->ne[1]`.
- Sem `ggml_build_forward_expand` antecipado no caminho novo: o GET_ROWS fica entre os nós da camada 1.
- `LLAMA_PLE_PREFETCH_ONCE=1`: bitmap de páginas (352 KB) e madvise só de páginas nunca avisadas. Vale também no caminho
  antigo. Página despejada depois volta por falta síncrona, como sem prefetch.

`src/llama-context.cpp`
- `graph_get_cb`: `ple_embd_dev` vai para o backend de `model.dev_layer(il)` se ele suportar a op.
- Pipeline paralelo: `LLAMA_PP=0` força desligado, `LLAMA_PP=1` (ou `LLAMA_PP_ALLOW_OVERRIDES=1`) permite com overrides,
  sem variável fica automático.

`src/llama-model-loader.{h,cpp}`, `src/llama-model.cpp`
- `n_overrides_applied` conta só overrides que casaram fora da camada de entrada e fora do ramo lazy. Depois de
  `done_getting_tensors`, se nenhum override moveu tensor, `has_tensor_overrides()` passa a `false`. Isso solta o gate de
  PP e de lanes para `-ot per_layer_token_embd=CPU`.

Mudança de comportamento: com o patch o PP liga sozinho no split por camadas mesmo com o `-ot`. Para manter a config atual
(PP medido com geração -2,6 % e +0,5 GB, apertado a 1M) o serve_qwen4_exp.sh precisa de `LLAMA_PP=0`.

## 5. Condições para religar PP e lanes com segurança

1. Todo nó de CPU no grafo lê só pesos e tensores FLAG_INPUT, nunca estado de memória nem saída de GPU. Verificar com
   `GGML_SCHED_DEBUG=2`: só o split 0 na CPU com o GET_ROWS do token_embd (mais o da PLE sem a opção A).
2. Entradas da PLE vêm só de estado do host (ids e `ext.tok`). Já é verdade. Com PP o `set_input` do ubatch k+1 roda com a
   GPU no k, sem dependência GPU para host.
3. PP: medir VRAM a 1M (14,8/15,8 GB hoje). Manter `LLAMA_PP=0` no perfil de 1M se não couber.
4. Lanes: exige -sm tensor, offload total, `n_ubatch >= LLAMA_SPLIT_OVERLAP_MIN_TOKENS`, sem MoE cache. Os estados
   recorrentes, incluindo `p_l` da conv da PLE, precisam estar no `lane_touch` do meta. Validar md5 com e sem lanes.
5. Opção A: md5 idêntico a temp 0 em 121K e 300K contra o binário atual, KLD 0. Conferir no log de debug do scheduler
   que `ple_embd_dev-1` roda no CUDA0 e que não há split de CPU extra.

## 6. Plano de medição (quando as GPUs liberarem)

Uma rodada candidata contra base, 121K e 300K, layer, mesma config do q4 v2:
- base: binário atual.
- candidata: patch, `LLAMA_PLE_HOST_GATHER=1 LLAMA_PLE_PREFETCH_ONCE=1 LLAMA_PP=0`.
Opcional depois: candidata com `LLAMA_PP=1` para ver se A muda o saldo do PP. Alternativa sem código para o madvise:
`--lazy-mode off --no-host` (tabela residente, sem prefetch). Conferir no log o tipo de buffer da tabela, porque sem
`--no-host` ela pode ir para 11,5 GB de memória pinned.

## Riscos

- Ganho pequeno (cerca de 2 %), pode ficar dentro do ruído da medição.
- O memcpy da opção A roda numa thread só. Com cache frio ele pode ficar mais lento que o split de CPU com 8 threads.
- Lanes com GET_ROWS de entrada no backend meta não foi verificado no código do meta.
- O patch não foi compilado. Revisar antes de aplicar.
