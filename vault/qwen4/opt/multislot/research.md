# Pesquisa: vazão com 2 a 4 requisições simultâneas (Qwen4-35B-A3B, -sm tensor, MTP, -np 4)

Data: 2026-12-07. Somente leitura web. As citações vieram de páginas lidas por uma ferramenta de busca que resume o conteúdo. O texto entre aspas é o que ela devolveu como literal. Conferir na página antes de citar em outro lugar.

## 1. Speculative decoding com vários slots (upstream)

- PR #22673 (MTP, merge 2026-05-16): "Parallel decoding with MTP is supported, but not fully optimized yet." TODO pós-merge: "Improve multi-seq performance of the recurrent memory for `n_rs_seq > 0`", porque os estados recorrentes multi-sequência "are not contiguous in memory so cannot be batched together". [quoted] https://github.com/ggml-org/llama.cpp/pull/22673
- PR #22838 (merge 2026-05-11): "Extract the drafting logic from `server_slot::update_batch()` and parallelize it across the active slots." Também desliga o ajuste de `n_min`/`n_max`/`p_min` pela API HTTP. [quoted] https://github.com/ggml-org/llama.cpp/pull/22838
- `common/speculative.cpp` atual: o rascunho MTP põe todas as sequências num só batch e faz uma chamada por passo (`for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id)`, `batch.add(...)`, depois `while (n_drafting > 0) { ... llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get())`). [quoted, arquivo lido só até 100 K caracteres] https://raw.githubusercontent.com/ggml-org/llama.cpp/master/common/speculative.cpp
- PR #23269 (MTP clean-up, maio 2026): "The parallel decoding with MTP enabled still remains highly suboptimal." "With the current approach, we cannot utilize the split_equal() logic when splitting the batches into ubatches. A bigger refactoring is necessary to improve the performance for parallel processing of recurrent/hybrid models using MTP." O PR desliga o split igual para memória recorrente com rollback parcial. [quoted] https://github.com/ggml-org/llama.cpp/pull/23269
- Não achei PR upstream que tenha feito essa refatoração depois de maio. [not found]
- Forks que medem o efeito:
  - PrismML #208 (aberto): "With several slots the per-slot token counts (1 + draft) differ", "`split_equal(sequential, n_rs_seq+1)` fragments the ubatches", "the server degrades to ~one sequence per forward". 6 requisições: 6,3 para 9,4 a 10,3 tok/s. [quoted] https://github.com/PrismML-Eng/llama.cpp/pull/208
  - torad-labs #128 (merge 2026-11-09): "One slot whose draft is shorter than the others' splits a multi-slot verification step into a pass per slot." Correção: o servidor "pads every generating slot's draft to the step's longest", "A pad is verified like a draft and kept only where the target samples it". 23 slots em CPU: decodes partidos 177/402 para 1/402, respostas "identical 23/23". Vazão em GPU não medida. [quoted] https://github.com/torad-labs/llama.cpp/pull/128
  - stew675 #234 (fechado 2026-10-27): "the mechanism is exactly `split_equal()` stopping at the shortest sequence set". Padding dentro do `split_equal` foi rejeitado: "A padded row advances the recurrent state in `mem_recr->prepare()`, so it corrupts the sequence it was meant to help." Adotado alinhamento das profundidades de rascunho (`LLAMA_SPEC_ALIGN`). Ganho do mantenedor: 2 GPUs 106,2 para 137,9 t/s. [quoted] https://github.com/stew675/llama-cpp-rdna-boosts/issues/234
  - dashline #4: `split_equal` exigia "batch.seq_id[i][0] == last_seq_id + 1". Cita modelos híbridos "where kv_unified is forced off". Slots {0, 2}: "86.5 -> 152.9 tok/s (+76.7%)". [quoted] https://github.com/dashline/llama.cpp/pull/4
- Opções `--spec-*` (docs/speculative.md e README do servidor): `--spec-draft-n-max` (padrão 3), `--spec-draft-n-min` (padrão 0), `--spec-draft-p-min` (padrão 0,00), `--spec-draft-backend-sampling` "offload draft sampling to the backend (default: enabled)", `--spec-draft-sampling` "greedy takes its argmax, probabilistic samples it and has the target verify by rejection sampling (default: greedy)". [quoted] https://raw.githubusercontent.com/ggml-org/llama.cpp/master/docs/speculative.md
- PR #33626 ("model: qwen4", merge 2026-12-03) não fala de MTP nem de slots. PR #33778 (merge 2026-12-05) muda a norma `nextn.hnorm`. "Target output is unchanged." Profundidade 1 sem mudança. [paraphrase] https://github.com/ggml-org/llama.cpp/pull/33626 https://github.com/ggml-org/llama.cpp/pull/33778

## 2. Backend sampling

- PR #25532 (merge 2026-08-10): uma linha de grafo de amostragem por saída, parâmetro `n_sampling_outputs_per_seq_max`, "enabling backend sampling during speculative decoding". Com split tensor o servidor registra "backend sampling not supported with SPLIT_MODE_TENSOR; using CPU". [quoted] https://github.com/ggml-org/llama.cpp/pull/25532
- A trava fica em `src/llama-context.cpp` (`model.split_mode() == LLAMA_SPLIT_MODE_TENSOR`). Issue #27467 fechada pelo bot sem correção. Discussão #24048 sem resposta de mantenedor. [quoted] https://github.com/ggml-org/llama.cpp/issues/27467 https://github.com/ggml-org/llama.cpp/discussions/24048
- PR #19378 (tensor parallel, merge 2026-04-09) lista backend sampling como não suportado. [paraphrase] https://github.com/ggml-org/llama.cpp/pull/19378
- PR #23287 (rascunho MTP no backend, merge 2026-05-20): "draft sampling can dominate the draft execution time". Faz top-k(10) no backend. Com tensor parallel cai para CPU. Em CUDA, 200000×16 f32: argmax ~26 µs, TOP_K ~504 µs, ARGSORT ~905 µs. [quoted] https://github.com/ggml-org/llama.cpp/pull/23287
- PR #30223 (merge 2026-10-09): "n_outputs_max_per_seq is 1 by default and in the server without speculative decoding, so the usual graph is unchanged." [quoted] https://github.com/ggml-org/llama.cpp/pull/30223
- Custo do amostrador na CPU com vários slots, issue #27050 (vocabulário 152K, 32 slots): sem `-bs` 705,9 tok/s, com `-bs` 1045,8 tok/s. Nos vãos de GPU, `common_sampler_sample()` era 45,2 % das amostras e o partial sort 12,7 %. Ocupação da GPU caiu de 88,5 % (1 slot) para 41,2 % (32 slots). Sem resposta de mantenedor. [quoted/paraphrase] https://github.com/ggml-org/llama.cpp/issues/27050
- Fork PrismML #389 (vocabulário 248K, `-np 1`): amostrador CPU 165 para 51 µs por token, `ignore_eos` 400 para 105 µs, `n_probs=5` 1450 para 200 µs. "Server responses (tokens, content, probs, logprobs) are byte-identical to before." [quoted] https://github.com/PrismML-Eng/llama.cpp/pull/389
- Fork torad-labs #38: top-k direto dos logits quando nenhum amostrador anterior está ativo, em vez de montar candidatos para 248.320 tokens e fazer partial sort por posição verificada. [paraphrase] https://github.com/torad-labs/llama.cpp/pull/38
- Fork Piggidragon #42 (`-sm tensor`, 248K): logits divididos por linhas de vocabulário, "the backend sampler chain needs them whole". Proposta: top-k distribuído por GPU e junção de k×n_dev candidatos. Medido ~0,26 ms de amostragem CPU por verificação. Top-k no dispositivo não foi implementado. [quoted] https://github.com/Piggidragon/llama.cpp/issues/42

## 3. Laço principal do servidor

- Issue #27050 aponta também `pthread_mutex_lock` em ~307 % do tempo de vão com 32 slots e prefill sem chunk bloqueando a decodificação. [paraphrase] https://github.com/ggml-org/llama.cpp/issues/27050
- Issue #31711: am17an, "Yes this is a known-issue, but we have improved quite a bit the unified kv-cache performance" (PR #29510) e "llama.cpp mostly optimizes upto 8 parallel sequences at the moment". [quoted] https://github.com/ggml-org/llama.cpp/issues/31711
- PR #29510 (merge 2026-11-02): "unified kv-cache pays a big penalty due to having to filter out other sequence tokens from the mask", corrigido com `flash_attn_ext_rows`/`kv_rows`. Qwen3.8-27B, `-npl 4`: geração 90,3 para 102,1 t/s. [quoted] https://github.com/ggml-org/llama.cpp/pull/29510
- `--cache-idle-slots`: "save idle slots to the prompt cache on new task, and clear them when using unified KV (default: enabled, requires cache-ram)". [quoted] https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md
- Medição do custo por slot de tokenização para peça, JSON de streaming, timings ou seleção por LCP: [not found].
- CPU a 100 % com GPU abaixo do máximo: issue #22097 sem causa identificada. Um usuário sugere `--poll 0 -t 1 -tb 1 --load-mode none -bs`. [paraphrase] https://github.com/ggml-org/llama.cpp/issues/22097

## 4. CUDA graphs

- `ggml-cuda.cu` atual: "Warmup: need at least 2 calls with no property change on the 2nd call", "Properties changed - reset warmup, execute directly until stable again". `cudaErrorGraphExecUpdateFailure` leva a "clear error and re-instantiate". Grafos indexados pelo ponteiro do primeiro nó, com descarte após 10 s sem uso. A troca de propriedades compara `ne`, `nb` e ponteiros de dados de cada nó. [quoted] https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-cuda/ggml-cuda.cu
- Issue #27009: am17an sobre grafos restritos a batch 1, "No, they are not." uzi101: "I also couldn't get graphs to actually turn off at -np ≥ 2 on master." O autor descreve "with 2 active slots every step is build+alloc+launch". Fechada como not planned. [quoted] https://github.com/ggml-org/llama.cpp/issues/27009
- PR #26802 (merge 2026-08-11): grafos só desligados quando `mul_mat_id` precisa de sincronização. Qwen3-30B-A3B Q4_K_M, 4 sequências: 807,49 para 813,72 t/s (já tinha grafos). [quoted] https://github.com/ggml-org/llama.cpp/pull/26802
- PR #21611 (merge 2026-04-17): "The TP implementation breaks each decoder layer into 2-sub graphs." [quoted] https://github.com/ggml-org/llama.cpp/pull/21611 Fork unsloth #253: com split tensor "about `2 * n_layers + 1` graphs per device for one shape", e "an alternating speculative verify batch keeps one graph per shape". [quoted] https://github.com/unslothai/llama.cpp/pull/253
- PR #24549 (aberto): desliga reuso de grafo quando contextos rascunho e alvo compartilham memória sob SPLIT_MODE_TENSOR. Relato de 90 para 70 tok/s com o remendo. [paraphrase] https://github.com/ggml-org/llama.cpp/pull/24549

## 5. MoE com batch pequeno

- Modelo de roteamento uniforme: especialistas distintos esperados N(1-(1-k/N)^B). [quoted] https://arxiv.org/pdf/2511.02237 Abstract: "MoE latency is governed by the number of activated experts." O método reduz latência mas não promete saída idêntica. [quoted] https://arxiv.org/abs/2511.02237
- Thor, Qwen3 30B-A3B Q8_0, `llama-batched-bench`: S_TG 40,54 / 49,18 / 76,98 / 111,86 t/s para 1/2/4/8 sequências. [quoted] https://github.com/ggml-org/llama.cpp/discussions/16578
- PR #32065 (merge 2026-11-17): "Few-row starts after the MMVQ batch limit (9 tokens on Ada and Blackwell)". Revisor: em 4 e 8 tokens "MMVQ still handles those sizes", diferenças eram ruído. [quoted] https://github.com/ggml-org/llama.cpp/pull/32065
- vLLM ordena tokens por especialista (`moe_align_block_size`, `sorted_token_ids`). [paraphrase] https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/fused_moe/moe_align_block_size/
- Se o MMVQ relê o peso do especialista para cada token que o usa: [not found].

## 6. Qwen4-35B-A3B com concorrência

- GB10, llama.cpp Q8_0, vazão agregada por fluxos: MTP 1 rascunho 58,1 / 79,0 / 98,7 para 1/2/4. MTP desligado 49,2 / 66,7 / 91,8. "aggregate tops out near 200 tok/s". [quoted] https://github.com/tsarihan/qwen4-35b-a3b-fp8-official-engines-dgx-spark-playbook
- 2× RTX 4090, vLLM TP2: 4 fluxos 255 tok/s com MTP contra 393 sem. Recomenda rodar sem MTP com mais de um usuário. llama.cpp 1 rascunho: aceitação 0,77. [quoted] https://computingforgeeks.com/run-qwen4-35b-a3b-locally/
- HF Qwen/Qwen4-35B-A3B #68 (outro motor): aceitação MTP 76,2 % com 2 sessões, 66,5 % com 4, janelas diferentes. [quoted] https://huggingface.co/Qwen/Qwen4-35B-A3B/discussions/68
- unsloth #38 (2× RTX 5080, split tensor): 153 tok/s, sem teste concorrente. [paraphrase] https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/discussions/38
- Issue no ggml-org ou QwenLM/Qwen4 sobre Qwen4 com concorrência: [not found].

## 7. Tensor parallel com batch pequeno

- PR #19378: "the amount of data that needs to be transferred between GPUs is proportional to batch size". "The key factor is how long the base runtime is vs. the synchronization overhead." No merge, qwen35moe 35B.A3B Q4_0 gerava 0,69x de `-sm layer`. "For good performance, make sure that NCCL is installed." Tabelas sem geração com várias sequências. [quoted] https://github.com/ggml-org/llama.cpp/pull/19378
- Fork Piggidragon #17: "Every layer under `-sm tensor` ends with an AllReduce, and the GPUs wait for it." A sobreposição só vale para ubatch de 64 tokens ou mais. Decodificação sem mudança. [quoted] https://github.com/Piggidragon/llama.cpp/pull/17

## Não lido ou incompleto

Páginas lidas até 100 K caracteres: PR #22838, PR #23269, PR #19378, `common/speculative.cpp`, `ggml-cuda.cu` (até 200 K). Nenhum issue do repositório QwenLM/Qwen4 apareceu nas buscas. Os PRs de fork não foram conferidos contra o upstream.

## Pistas mais prováveis para este setup

1. Fragmentação do `split_equal` com memória recorrente e MTP: o passo pode virar uma passada por slot. Conferir quantos ubatches cada passo gera com 4 slots. PR #23269, PrismML #208, torad-labs #128, stew675 #234.
2. Amostragem na CPU com 248K de vocabulário: o upstream cai para CPU com `-sm tensor` mesmo com `--backend-sampling`. Custo medido: #27050 (+48 % com `-bs` em 32 slots), PrismML #389 (top-k rápido, saída byte a byte idêntica), Piggidragon #42 (top-k distribuído).
3. Reuso de grafo e aquecimento de CUDA graphs quando o formato do batch muda: ggml-cuda.cu (aquecimento de 2 chamadas, troca de propriedades zera), unsloth #253 (um conjunto de 2n+1 grafos por formato no split tensor), #24549 (reuso desligado entre rascunho e alvo sob split tensor).
4. Máscara de KV unificado com várias sequências: PR #29510 (`kv_rows`), verificar se o build tem esse PR.
5. MoE e MMVQ até 8 tokens em Blackwell: PR #32065 e a curva 1 para 2 sequências da discussão #16578 (+21 %).
