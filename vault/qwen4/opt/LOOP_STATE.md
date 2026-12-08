# Estado do loop de otimização Qwen4 (iniciado 2026-12-04 23:45)

Ordem do usuário: fazer os DOIS projetos sem parar. Produção atual: bin_q4_v3 (220,4 tok/s @32K tg_ab, 158 @300K).

## Projeto 2: geração (kernels, launches, syncs)
Perfil prod_gen_32k (q4_v2): ~3000 kernels/passo; Q8_0 mmvq n=2 = 2,74 ms/passo (maior item).
- hc_*_up (8192x256) 89/passo 6,5 us e hc_*_down_inject (260x8192) 78/passo 6,6 us: ~340 GB/s (ideal ~2,5 us).
- shexp gate/up (512x2048) 96/passo 2,4 us. quantize_q8_1 504/passo 0,57 ms.
Passo 2a (em curso): mmvq ncols=2 small_k + bloco largo (GGML_CUDA_MMVQ_N2, GGML_CUDA_MMVQ_WIDE_BLOCKS).
  microbench base (opt/mmvq_base.txt): 8192x256 n2 4,38 us; 260x8192 n2 4,73 us.
Fila depois: GGML_CUDA_GRAPH_OPT=1 (#16991/#28198) A/B; PR #21897 (streams GDN); #22587 (GDN row-per-warp);
  #30196 (1 sync amostragem MTP); fundir quantize_q8_1 compartilhado entre matvec com mesma entrada.
Pesquisa: tasks agente fusão (resumo no transcript), diffs em opt/upstream_prs/.

## Projeto 1: atenção esparsa por índices
Fork já tem FA esparsa por índices (flash_attn_mask_to_sparse_indices + MMA gather). Falta tirar a máscara densa.
Plano: portar PR #33007 (GGML_OP_TOP_K_ROWS + ggml_flash_attn_ext_rows, kv_rows #29510) em opt/upstream_prs/pr33007.diff.
Objetivo: compute buffer sem máscara [n_kv x ub] (512 MiB) e re-pool, liberar ub 512 / PP / lanes a 1M.

## Medição
tg_ab.sh (32K, 5x256, mediana, md5), pp_ab.sh. Ruído ±0,4 %.

## Progresso (2026-12-05 00:20)
- q4 v4 PROMOVIDO (mmvq n=2): 221,3 -> 226,7 tok/s @32K, md5 igual. Repo 97c00cc.
- Port #33007 (branch qsa-rows no fork): 32K tg 226,4 -> 229,4, pp32K 4782 -> 4862; 300K tg 158,9 -> 170,1 MAS
  não determinístico (5 md5 em 5 pedidos). Causa provável: lista na ordem do top_k (cub, não ordenada) e FA soma
  na ordem da lista. Correção: top_k_rows_sorted_kernel (bitonic, picks em ordem crescente, layout do agrupado),
  CPU usa o agrupado também para n_group=1. Env GGML_CUDA_TOP_K_ROWS_UNSORTED=1 volta ao antigo.
- Próximo: testar determinismo 300K; perf_1m com PBIN=bin_wip_rows (base, noot, noot_ub512) para prefill a 1M;
  QA 977K antes de promover rows (mudança numérica na atenção).

## Progresso (2026-12-05 01:05)
- v5 PROMOVIDO (rows ordenado + sem -ot), QA 977K 25/0/0. v6 (fusão GLU 2 colunas, +0,9 %). v7 (fusão sigmoid/scale
  no hc_post, +1,2 %). Produção: bin_q4_v7, 32K ~230,8 tok/s mesmo-binário.
- Descartados: GRAPH_OPT=1, radix sort (empate), ub512 a 1M (tg -6..8 %), PP a 1M (não cabe), MTP_N_CTX (aceitação).
- Em curso: concat flat para poucas linhas (concat_non_cont 5,3 us x 30 camadas GDN por GPU).
- Fila: silu+scale do lo (HC) antes do matvec up; rms_norm*w+silu(z)*mul da saída GDN (3 kernels); router mmvf F32
  (585 GB/s); quantize compartilhado (ideia própria sem fonte: perguntar ao usuário); cabeça draft 32K na GPU1 a 1M.

## Progresso (2026-12-05 01:56)
- v9 PROMOVIDO: indexer lê chaves agrupadas direto do cache (ggml_lightning_indexer_idx): 300K +10,9 %, 32K +1,7 %, md5 igual.
  Produção v9: 32K ~238 tok/s, 300K ~198 tok/s (1M perf: 121K 219,7 / 300K 197,2).
- Candidato: kernel do indexer por chave (thread por chave): 300K 197,0 -> 202,4 (+2,7 %), md5 muda (ordem da soma) ->
  QA 977K em curso antes de promover.
- Neutros/opcionais: prompt direto, laço de lote no vec, sigmoid*mul broadcast, radix.
- Fila: DeviceTopK (cub) 0,16 ms a 300K; top_k_rows 0,14; FA 0,21; HC matvecs ~600 GB/s.

## Progresso (2026-12-05 04:20) — produção q4 v15
- 32K ~239 tok/s; 300K ~214 tok/s; 977K geração 203,6 tok/s (v3 96,9), prefill 977K 3253 tok/s (v3 2554).
- v11 rep (sem pool_idxs), v12 top-k determinístico (cub DeviceTopK não determinístico em empates!) + host rápido,
  v13 máscara por intervalo, v14 carga vetorizada no kernel por chave, v15 tile2 do indexer no prefill.
- QA 977K v12: 25/0/0. md5 de referência: 32K eaba47c4, 300K 625fc6ec, 977K 04d9c514 (iguais de v12 a v15).
- Fila: prefill top-k radix (~10 % no fim de 1M), top_k_rows agrupado (rows+mask em 2 chamadas, 4,5 %), tile2 LDS.64,
  pool_cells ainda enviado (1 MB/grafo a 1M), HC matvecs ~600 GB/s.

## Progresso (2026-12-05 04:45) — produção q4 v17
- v16 TOP_K_ROWS agrupado por ordenação (prefill 977K 3331), v17 seleção paralela no radix (32K 243,1; 300K 217,4).
- Descartados: radix 11 bits (pior), sigmoid*mul bcast (neutro), radix sort nas listas (neutro).
- Medido: alocação do grafo do MTP 3,3 ms por troca = espera de GPU (build_graph 30 us); custo real ~150 us/troca.
- Fila: reuso dos dois grafos do MTP (lanes), pool_cells afim (sem upload a 1M), HC matvecs, tile2 LDS.64.
- PP a 1M: cabe só com chunk, que custa 22 % de prefill -> descartado (05:07).
- Tensor a 1M v19: lanes ub256 OOM; sem lanes pior que layer (pp -20 %, tg -32 %) (05:26).

## Progresso (2026-12-05 06:25) — produção q4 v21 (06:50: v22 spec_prompt pulado, 977K 227,9)
- v20 pool afim (977K 218,4), v21 cópia de entradas em lote (+0,2 %). Prefixo de vocabulário no rascunho MTP: opcional
  (PT neutro). Ociosidade 32K sem PDL 1,43 ms/passo (1 ms micro-buracos de lançamento).
- Fila: matvec Q8_0 grid 6144 (29 us, 30/passo), troca GPU0->GPU1 via host (50 us/passo), HC matvecs.

## Progresso (2026-12-05 07:55) — produção q4 v23
- v22 servidor não recopia histórico por rascunho (977K tg 218,7 -> 227,9). v23 indexer int8 com tensor cores no prompt
  (+ leitura direta do cache): prefill 977K 3357 -> 3925 tok/s; QA 977K 25/0/0; md5 novos 300K abccdb7c, 977K 2099f4e7.
- Prefill a ~870K (antes da v23): mul_mat_q 21/13 %, indexer 17/17 %, top-k radix histogram 5 %, FA 3,5 %.
- Fila: novo perfil do prefill a ~870K com v23; top-k radix no prefill; mmq MoE.

## TENSOR (desde 2026-12-05 08:15, ordem do usuário: só -sm tensor) — fork c5c831417
- Tensor: 121K pp 4030 / tg 189, 300K pp 3919 / tg 184 (início: 3837/150, 3515/133). Layer: 4985/220, 4862/216.
- Feito: slots de views no meta + lanes do MTP no tensor; leitura direta do indexer + máscara por intervalo no tensor;
  reserva de pior caso do prompt após decode. Pendente: QA 977K do tensor (md5 mudou a 300K).
- Fila: amostragem no backend no tensor (logits divididos por vocabulário; CPU ~0,7 ms/passo), uploads de entrada
  síncronos via meta, lanes do contexto principal a 1M (OOM), perfil 300K.

## TENSOR (2026-12-05 11:25) — fork 3845884d5, binário de trabalho bin_wip_tns7 (não promovido; produção segue layer v23)
- Tensor: 32K tg 245,9; 300K pp 4439 / tg 212,3; 977K pp 3957 / tg 201,1. QA 977K 25 corretas (KLD = piso de ruído).
- Config tensor: NOOT=1 SM=tensor LLAMA_MTP_N_CTX=131072 LLAMA_MTP_KV_WINDOW=32768 GGML_CUDA_ALLREDUCE=internal
  GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32
  GGML_CUDA_AR_Q8_OUTLIERS=1 LLAMA_SPLIT_OVERLAP=0 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1
  LLAMA_KV_PAD_GEOM=16 GGML_CUDA_TOP_K_COMPACT=1, -ub 256 --backend-sampling (sem -ts). (NO_WAIT tirado: suspeita de corrida rara.)
- Descartados: amostragem na GPU via cabeça em K (troca de 2 MB custa mais), lanes do contexto principal a 1M (OOM,
  15,8 GB/GPU com ub 256 ou 128).
- Próximo grande: compactar o cache do indexer (linha = chave por token + chave agrupada, 1,44 GB/GPU espelhado; só a
  parte agrupada das células rep é lida depois) -> ~1 GB/GPU livre -> lanes a 1M (overlap do AR no prefill).
- Outros: fusão de kernels pequenos (~1300/passo/GPU), top-k distribuído para amostragem, latência do AR.

## TENSOR (2026-12-05 18:25) — fork 30f70c375, bin_wip_lanereuse, serve_qwen4_tensor.sh t4 (produção segue layer v23)
- CPU livre, md5 iguais: 32K 267; 121K tg 245 / pp 3855; 300K tg 231 / pp 3970 (layer v23: 228 / 4705). QA 977K
  passou na t2 (25/25, 10/10); t3/t4 só mudam caminho de host e fusões bit a bit (md5 iguais).
- Config: ... LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1
  GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1 (fio exato GGML_CUDA_AR_Q8_BLOCK=0).
- Geração: gargalo = fronteiras de grafo (host 180-400 us por grafo, 3 grafos/passo). Kernels pequenos não rendem mais.
- Prefill: gargalo = transferência do all-reduce BF16 pelo PCIe 4.0 x4 da GPU1 (~270 us/AR, 28 %); sobreposição neutra.
- Pendente de aprovação do usuário (ideias próprias): (1) juntar catch-up e rascunho do MTP num grafo (~+4 % geração);
  (2) fio misto (Q8 só nos all-reduces do MoE, BF16 no resto) para o prefill, exige QA 977K.

## Referência: bugs da arquitetura (2026-12-05)
Antes de depurar kernel CUDA novo: ler BLACKWELL_BUGS_APLICAVEIS.md (recorte do catálogo B1-B94 de sm_120). Primeiro teste em resultado errado: -Xptxas -O1/-O0 (B22/B88).
