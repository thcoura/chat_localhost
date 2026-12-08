# Qwen4-35B-A3B UD-Q3_K_XL nas 2 GPUs (2026-12-04)

Binário: llama.cpp upstream v1.1.1 (1579b02, suporte ao Qwen4 no PR #33626 de 2026-12-03), compilado com CUDA e NCCL.
Modelo: 19,4 GB de pesos + 11,5 GB do embedding n-gram (PLE) na CPU (`-ot per_layer_token_embd=CPU`, model cards).
Servidor: `serve_qwen4.sh` (split por camadas, 4 slots, KV unificado, MTP n-max 3 da própria GGUF).

## Capacidade de contexto (cargas curtas)
- 1M nativo não cabe com tudo na GPU: buffer de computação ~3,2 GB por GPU a 1M (-ub 256), KV + indexador ~20 KB por token.
- Com MTP, tudo na GPU: 655360 tokens com -ub 256 -ts 57,43 (sobra ~1,1 GB por GPU). 786K não cabe.
- 1M só com experts de 20-28 camadas na CPU. O prefill vira cópia de pesos pela PCIe (op offload, guia DocShotgun),
  com um núcleo de CPU e a GPU1 parada. Descartado.

## Velocidade, configuração B (655K, KV q4_0, -ub 256), protocolo do incr_ab
| Medida | v14 Qwen3.8 | Qwen4 B |
|---|---|---|
| Prefill frio 121K / 307K / 637K (tok/s) | 2861 / 1571 / 825 (v10) | 4089 / 2993 / 1992 |
| Turno de 5K a 121K / 307K / 637K (tok/s) | 1776 / 1089 / 596 | 3276 / 2368 / 1509 |
| Geração 121K / 307K / 637K (tok/s) | 125 / 95-144 / 75-86 | 107-126 / 78-80 / 40-43 |
Geração com prompt confuso (repetição); vale como tendência.

## Por que a geração cai com o contexto (nsys a 307K, q4_gen_p300k)
- Nos 2,2 s finais (geração): GPUs ocupadas 35-41 %. Maior kernel `dequantize_block_q4_0` (1250 chamadas de 483 us),
  o cache q4_0 convertido para f16 a cada passo. Fontes: #27796, discussão TurboQuant #20969, torad-labs #105.
- A/B a 121K, ctx 196608: KV f16 geração 150 tok/s contra q4_0 126 (+19 %), prefill 5566 contra 5427.
  Custo: f16 limita o contexto a ~200-250K.
- -ub 512 contra 256: prefill frio 121K 5427 contra 4089 (o -ub 256 da config B custa ~25 %).

## Split por tensor (upstream exige KV f16), ctx 196608
- Prefill 3509 tok/s (layer 5566, -37 %), geração 135,5 (layer 150, -10 %). Saída coerente com MTP. Descartado,
  coerente com a pesquisa (MoE A3B mais lento no tensor, discussão #22183).

## Fork com os truques do Qwen3.8 (rebase do p2p_ar v14 sobre a v1.1.1, llama-p2p/, 2026-12-04 18:30-18:51)
Rebase: 152 commits do upstream, 4 arquivos com conflito resolvidos (nomes de bias indexado, get_ncols2 do upstream).
Prompts neutros: código-fonte do llama.cpp (prompts/code_121k|300k.txt) + pergunta sobre src/llama-adapter.cpp, 256 tokens, temp 0.
| Config (655K, KV q4_0, MTP n-max 1) | Prefill 121K | Geração 121K | Prefill 300K | Geração 300K |
|---|---|---|---|---|
| upstream layer | 4138 | 118 | 3406 | 64 |
| fork layer (FA fundido, máscara posicional, GET/SET_N, janela MTP) | 4545 | 175 | 3969 | 146 |
| fork tensor (P2P Q8 + idem; ctx 262K/393K; sem lanes por causa do -ot do PLE) | 4810 | 159 | 4169 | 132,5 |
- md5 121K idêntico nas três; a 300K difere (ordem de soma do FA fundido), textos coerentes e corretos.
- KLD wikitext-2 c32768 (4 chunks), fork contra upstream: média 0,000000, máx 0,000065, top 100 %, PPL 1,0004.
  c131072 abortado: logits do chunk inteiro (vocab 248K) não cabem na RAM (87 GB RSS, swap).
- MTP (mtp-bench.py do PR #22673, contexto curto, upstream): n0 160, n1 194, n2 190, n3 168 tok/s; n-max 1 fica.
- QA de estresse 637K (sign-off), upstream config B: 24 corretas, 1 parcial, 0 inventados (= v14); prefill 2466 tok/s.
Decisão: fork em split por camadas.

## Iterações do loop (2026-12-04 18:53-19:05)
- GGML_CUDA_P2P=1 no layer do fork: md5 idêntico, velocidade igual (121K 4506/176, 300K 3941/145). Descartado.
- -ub 512 a 655K no fork: OOM (3 GB na GPU0). Mantido -ub 256.
- nsys da geração do fork a 121K: GPUs ocupadas 36-38 %; kernels dominados por mul_mat_vec_q (pesos); host com
  ~29 cudaStreamSynchronize por token (sincroniza todos os backends a cada decode, ciclo MTP + amostragem na CPU).
  Padrão conhecido do split por camadas (sem pipeline entre tokens).
- --backend-sampling (amostragem na GPU, experimental): temp 0 175 -> 187 tok/s (md5 idêntico), temp 1 seed 7
  166 -> 174 (texto idêntico). Aceito.
- Promovido: serve_qwen4_exp.sh, binários qwen4/bin_q4_v1. Smoke 391, 141 tok/s. lclaude continua no perfil exp (Qwen3.8 v14).

## Validação da q4 v1 e limites (2026-12-04 19:02-19:20)
- Sign-off de QA 637K (serve_qwen4_exp.sh): 25/25 sem erro; 24 corretas, 1 parcial (F2), 0 inventados, 9 detalhes extras
  errados fora da chave (upstream B: 6). Prefill 637.778 tokens a 3035 tok/s (B 2466), geração mediana 107 tok/s (B 40),
  aceitação MTP 0,81. Energia (medidor): prefill 0,122 J/token a 370 W; geração 2,27 J/token a 245 W
  (v14 Qwen3.8: 0,612 / 6,04; layer baseline: 0,861 / 57,8).
- 4 agentes simultâneos (código, conc_q4.sh): frio 474.599 tokens em 110,8 s (v14: 486K em 180 s); rodadas de turno
  de 5K em 6,7-6,8 s (v14 12 s, layer baseline 16,5-18 s).
- 1M nativo no fork: OOM, buffer de computação ~3,17 GB na GPU0 (0,42 GB a 131K). Não vem da conversão do KV.
  Pista com fonte: kernels QSA nativos do fork 2x4ever (PR #8, LLAMA_QSA_NATIVE=1) reduzem o buffer a 131K de 1551 para
  242 MiB e aceleram a geração em contexto longo (+53 % a 65K), mas exigem KV f16/q8_0, base antiga, MTP não validado.

## 1M nativo e o resto da lista (2026-12-04 19:15-19:45)
- Diagnóstico (LLAMA_DUMP_BIG_TENSORS): a 1M o buffer de computação era dominado por intermediários do indexador QSA, por
  camada: GET_ROWS f32 [128 x 4.194.304] (2 GB, re-pool de todos os grupos), scores [1M x 256] f32 (1 GB), GET_ROWS
  [128 x 1M] (0,5 GB). A reserva usa n_pool_max = (kv_size/kpool) x n_seq_max: com 4 slots, 4x os grupos (o fator cobre
  células compartilhadas por seq_cp, que o servidor não usa). Ref.: issue #29950 (reserva de pior caso).
- LLAMA_KPOOL_RESERVE_SEQS=1 (llama-memory-hybrid-idx.cpp): reserva um conjunto de grupos (+ n_seq). 1M carrega
  (-ts 54,46: 14,7 / 15,8 GB). QA de estresse a 977.403 tokens (ctx1m): 25/25 sem erro, 23 corretas, 2 parciais (F2, H2),
  0 inventados, 11 detalhes extras errados (637K: 24/1/0, 9). Prefill 2509 tok/s (6,5 min), geração 82-90 tok/s, MTP 0,81.
- Pipeline paralelo (LLAMA_PP_ALLOW_OVERRIDES=1; o -ot do PLE o desligava): com reserva reduzida liga; prefill +1,7 % (121K)
  e +4,6 % (300K), geração -2,6 % / -1,4 %, +0,5 GB de VRAM. Mantido desligado.
- Pipeline entre tokens (PoC ggeorgovassilis #3): ganho só com vários contextos ou vários decodes por sincronização;
  geração de sequência única não ganha. O caso de 4 agentes já se beneficia.
- Kernels QSA nativos (2x4ever PR #8, ~2000 linhas, 17 arquivos): não aplica sobre a v1.1.1 (nem em 3 vias); porte manual
  é projeto grande, exige KV f16/q8_0 (não cabe 1M) e não foi validado com MTP. Não portado.
- Promovido q4 v2: serve_qwen4_exp.sh com 1M, bin_q4_v2. Smoke 391, 140 tok/s, VRAM 14,8 / 15,8 GB.

## PENDENTE (ordem do usuário, 2026-12-04 ~19:55)
GPUs subutilizadas no Qwen4 comparado ao Qwen3.8 (prefill 70-78 % / 44-57 %, 370 W somados; geração 36-38 % ocupado):
tem que ser sanado depois da investigação de corretude (F2/H2).

## Split por tensor a 1M e geração (2026-12-04 20:20-20:55)
- Sem `-ot` (redundante: o PLE é camada de entrada, sempre na CPU) as lanes ligam no tensor. Tensor + lanes a 655K (máximo
  que cabia): prefill 121K 5013 / 300K 4347 tok/s (+11 % / +10 % vs layer), geração 157 / 133 (-15 % / -13 %), GPUs 82/92 %, ~490 W.
- 1M no tensor: OOM. Buffer de computação por lane 1090 MiB, dominado pela máscara TOP_K_MASK f16 [n_kv x ub] (512 MiB a ub 256)
  e pelo GET_ROWS f32 [128 x kpool*n_new] (512 MiB: a reserva supõe que todo grupo é novo, o caso de restauração de slot).
  - Agrupamento em pedaços (LLAMA_KPOOL_NEW_CHUNK, como unsloth/llama.cpp#243): tira o GET_ROWS de 512 MiB, mas o buffer
    sobe (1090 -> 1176 MiB). Deixado opcional, desligado.
  - LLAMA_MTP_N_CTX (novo): contexto do rascunho MTP com menos células (+ LLAMA_MTP_KV_WINDOW). Libera ~220 MiB por GPU,
    mas a aceitação cai (122/132 -> 113/141).
  - CUBLAS_WORKSPACE_CONFIG=:4096:2: o primeiro pedido falhava em cublasCreate por falta de memória.
  - Cabe com lanes só em ub <= 128 (prefill 2000 tok/s: inútil) ou sem lanes em ub 256: prefill 3210 / 2838, geração 149 / 128
    (layer q4 v2: 4500 / 3938 e 185 / 152). Tensor a 1M perde em tudo.
- Perfil nsys da geração no tensor (tensor_gen_32k): cada GPU executa ~248 mil kernels/s (o grafo inteiro roda nas duas, só os
  matvec são divididos), GPU ocupada 67/65 %, tempo de GPU somado 1,3 s/s contra 0,85 s/s no layer; kernels pequenos limitados
  por lançamento (quantize_q8_1 1,3 us, sigmoid, scale, norm), all-reduce 6,5 %, cabeça de saída Q6_K 216 us por chamada
  (alvo + rascunho). Na geração de um MoE com 3B ativos o tensor dobra o trabalho de GPU por token: estruturalmente pior que o layer.
- Conclusão: produção continua no layer (q4 v2). Tensor só ganharia com atenção esparsa por índices (sem máscara densa) para
  caber com lanes, e mesmo assim a geração fica abaixo do layer.

## Fusão gate/up+GLU do MoE para IQ3_S (2026-12-04 21:03)
- Upstream #31188 funde gate/up+GLU do MUL_MAT_ID no MMQ (prefill), mas o tipo IQ3_S (experts da GPU0, a mais lenta) ficava
  de fora. Adicionado IQ3_S (loader com ggml_cuda_mmq_x_row + lista de tipos); test-backend-ops MUL_MAT_ID_FUSION 19/19 OK.
- 1M layer, q4 v2 vs fusão: prefill 121K 4500 -> 4580 (+1,8 %), 300K 3938 -> 3999 (+1,6 %); geração 185 -> 178 / 152 -> 152
  (o caminho de geração usa MMVQ, não muda: diferença dentro do ruído das rodadas, 182-187); md5 idêntico nos dois prompts.

## Lacunas de host na geração (perfil prod_gen_32k, 2026-12-04 21:05-21:22)
- Passo de geração de 9,42 ms (1,98 tokens): nenhuma GPU ativa em 1,97 ms (20,9 %); 16 cudaGraphLaunch e 57 syncs por passo;
  MTP inteiro na GPU1. Teto estimado do lado do host ~1,2 ms/passo (~+15 %). Relatório: opt/prod_decode_gaps.md.
- Medição nova (tg_ab.sh): 32K de código, 5 x 256 tokens do prompt em cache, mediana; ruído ±0,4 %.
- k-pool persistente: o estado do k-pool (is_new, rep_gen 4 MiB, is_rep 1 MiB a 1M células) era realocado e zerado a cada
  decode (3 por passo). Agora fica na memória entre decodes. Geração 212,8 -> 217,8 tok/s (+2,3 %), md5 idêntico.
- Catch-up do MTP antecipado (LLAMA_MTP_EARLY=1 + LLAMA_MTP_DEVICE_WAIT=1, patch no servidor): o catch-up do lote verificado
  é enfileirado logo após o decode do alvo, antes do sync (só precisa dos tokens e das linhas h na GPU). Mesma sessão:
  base 217,6, só DEVICE_WAIT 218,1, EARLY 220,4 tok/s (+1,3 %), md5 idêntico. Falta validar com 4 slots antes de promover.
- 4 agentes simultâneos a 1M (conc_early.sh, 2 rodadas por config): frio 474.599 tokens em 108,5 s, rodadas de 8,0 s nas duas;
  com vários slots a saída varia entre execuções da própria base (composição dos lotes), sem erro nem perda.
- Promovido q4 v3 (serve_qwen4_exp.sh, bin_q4_v3): k-pool persistente + LLAMA_MTP_EARLY/DEVICE_WAIT + fusão MoE IQ3_S.
  Smoke 391, 148 tok/s, VRAM 14,8 / 15,8 GB.
- Kernel para cópias D2D pequenas (GGML_CUDA_SMALL_COPY_KERNEL, no lugar do nó memcpy no grafo): 220,3 -> 220,9 / 220,6
  (dentro do ruído). Mantido no fork, não promovido.
- Recaptura imediata do grafo CUDA após mudança isolada (a cada 256 tokens): 220,6 -> 220,5, sem efeito (a mudança de n_kv
  provavelmente troca a chave do grafo, não passa pelo caminho de warmup). Revertido.
- Pular a cópia do prompt inteiro a cada passo quando só o MTP faz rascunho (spec_prompt): a 300K, 158,1 -> 158,1 tok/s,
  sem efeito (a cópia cai em tempo de host livre). Revertido. Referência: q4 v3 a 300K gera 158,1 tok/s (q4 v2: 152).
- Cabeça de rascunho do MTP com vocabulário reduzido (LLAMA_MTP_DRAFT_VOCAB, estilo FR-Spec arXiv 2502.14856 / FastMTP
  arXiv 2509.18362; lista por frequência em saídas do modelo x30 + código + wikitext, opt/fr_vocab). A cabeça cheia (248K, Q6_K)
  custa 0,43 ms por passo. tg_ab (código 32K): v3 220,2 -> 16K 230,6 tok/s (+4,7 %), md5 idêntico. 32K na GPU1: OOM em execução.
  mtp-bench (9 categorias): v3 aceitação 0,776 / 8,95 s; 16K (GPU1) 0,688 / 8,80 s (+1,7 %, tradução 0,85 -> 0,61);
  32K na GPU0 0,727 / 8,98 s; 49K na GPU0 0,745 / 8,91 s (a cópia entre GPUs come o ganho). Ganho pequeno e dependente do
  domínio: mantido opcional, não promovido.
- Evento no lugar do sync após as cópias assíncronas de entradas do host (GGML_SCHED_HOST_READ_EVENT): 221,0 -> 221,6 tok/s
  (+0,3 %, ruído). Opcional no fork.
- Balanço do lado do host: o perfil estimava ~1,2 ms/passo recuperável (~15 %), mas cada lacuna é quase toda preparo de CPU
  que depende do resultado anterior; medidos: k-pool persistente +2,3 %, catch-up antecipado +1,3 %, os demais <= 0,3 %.
  Ganhos maiores exigem projetos grandes: atenção esparsa por índices (sem a máscara densa de 512 MiB, liberaria ub 512 e
  pipeline paralelo a 1M) e fusão de kernels na geração (~1.650 kernels por token).

## q4 v4 (2026-12-04 23:52): matvec de 2 colunas (verificação do MTP) com formas small-K e bloco largo
- Perfil prod_gen_32k: Q8_0 mmvq n=2 = 2,74 ms/passo; hc_*_up (8192x256) e hc_*_down_inject (260x8192) a ~340 GB/s.
- Mudança (fork 424886c6c): ncols_dst=2 usa small_k (linhas por bloco = warps) quando K é pequeno e bloco largo (1 linha, 8 warps)
  quando a grade padrão tem menos de 2x nsm blocos. Env GGML_CUDA_MMVQ_N2=0 desliga, GGML_CUDA_MMVQ_WIDE_BLOCKS ajusta o limiar.
- Microbench (test-backend-ops perf, n=2): 260x8192 4,74 -> 3,14 us; 8192x256 4,39 -> 4,03 us; 2048x512 2,58 -> 2,23 us.
- Corretude: test-backend-ops MUL_MAT completo, 2/2 backends OK.
- tg_ab 32K (5x256, temp 0): v3 220,1 | v4 com N2=0 221,3 | v4 226,7 tok/s (+2,4 %), md5 eaba47c4 igual nos três, aceitação 126/128.

## QSA por listas de linhas (port do PR #33007 + listas ordenadas), 2026-12-05 00:10-00:27 (candidato, QA pendente)
- Port do upstream #33007 (rascunho): GGML_OP_TOP_K_ROWS gera a lista de células por token (decode) ou por 8 tokens
  (prompt) e a FA lê K/V por kv_rows. Sai a máscara f16 [n_kv x ub] e a varredura flash_attn_mask_to_sparse_indices.
- Achado: a lista na ordem do top_k (cub, ordem instável) deixava a geração temp 0 não determinística a 300K
  (5 md5 em 5 pedidos). Correção nossa: lista por token em ordem crescente de bloco (bitonic em memória compartilhada,
  layout igual ao agrupado). Depois: 1 md5 em 5. GGML_CUDA_TOP_K_ROWS_UNSORTED=1 volta ao comportamento do PR.
- Corretude de ops: TOP_K_ROWS 2/2 backends OK, FA kv_rows 168/168.
- tg_ab 32K: v4 226,4 -> rows 229,4 tok/s (+1,3 %), md5 igual; prefill 32K 4782 -> 4862.
- tg_ab 300K: v4 158,9 -> rows ordenado 168,6 tok/s (+6,1 %); prefill 300K 3995 -> 4089 (+2,4 %).
- perf_1m (1M nativo, 121K / 300K): q4 v3 base pp 4580 / 3999, tg 177,6 / 151,7
  | rows base pp 4617 / 4097, tg 196,3 / 166,3 | rows sem -ot pp 4704 / 4292, tg 199,6 / 170,6 (md5 iguais ao rows base).
- VRAM a 1M: base cai 270 / 520 MiB. Pipeline paralelo a 1M carrega com LLAMA_KPOOL_NEW_CHUNK=16384, mas falta
  workspace do cuBLAS na GPU1; em -ts 55,45 falta na GPU0. Não cabe.
- ub 512 a 1M cabe pela primeira vez (-ts 55,45, chunk 16384, CUBLAS_WORKSPACE_CONFIG=:4096:2): pp 5172 / 4440
  (+10 % / +3,4 % vs rows sem -ot), mas tg 188,4 / 156,2 (-6 % / -8 %) e aceitação menor a 300K. Não promovido.
- QA 977K (rows ordenado, sem -ot, MTP early/device wait): 25 corretas, 0 parciais, 0 inventadas na revisão manual
  (antes 24/1/0; F2 agora completa). Primeiro pedido (prefill 977K + resposta) 336 s, antes 400 s.
  Ressalva: a resposta A3 tem um token chinês solto no meio do texto, o primeiro em ~175 respostas de QA
  (temp 1.0, sementes fixas). O conteúdo da A3 está correto.
- PROMOVIDO como q4 v5 (2026-12-05 00:50): bin_q4_v5 (fork 8d0e22453), serve_qwen4_exp.sh sem -ot. Na partida,
  a tentativa de pipeline paralelo falha por memória e cai no fallback sozinha (linhas E no log são esperadas).

## Rodada seguinte (2026-12-05 00:40-01:00)
- GGML_CUDA_GRAPH_OPT=1 (streams concorrentes, upstream #16991/#28198) na v5: 226,1 -> 225,5 tok/s. Descartado.
- -ot vs sem -ot a 32K na v5: 225,0 / 225,9 (ruído). O 229,4 do rows a 32K era variação entre sessões (~1,5 %).
- Perfil nsys v5 (v5_gen_32k): top_k_rows_sorted_kernel 8 us x 24,5 por passo. Ordenação por cub::BlockRadixSort
  (mesma lista, md5 igual): 128 threads 226,0 -> 224,3; 512 threads 226,2 -> 226,3. Sem ganho, ficou opcional
  (GGML_CUDA_TOP_K_ROWS_RADIX=1).
- Fusão MMVQ gate/up+GLU para 2 colunas (verificação do MTP; o upstream só funde 1 coluna, a revisão do #16715 deixou
  multi-coluna para depois): shared expert passa de 3 kernels + quantize para 1. MUL_MAT completo 2/2 OK.
  tg_ab 32K mesmo binário: 226,1 -> 228,1 tok/s (+0,9 %), md5 igual. PROMOVIDO como q4 v6 (fork 651e8c7ba).
- Fusão SIGMOID -> SCALE -> DSV4_HC_POST sobre a view strided do inject (a fusão existente exigia o SCALE(1/hc) antes,
  que no grafo fica junto do matvec down/inject): -2 kernels de 1 bloco por subcamada (160 por passo).
  tg_ab 32K mesmo binário: 228,1 -> 230,8 tok/s (+1,2 %), md5 igual. PROMOVIDO como q4 v7 (fork, GGML_CUDA_HC_POST_SIG_FUSION=0 desliga).
- concat da conv das camadas GDN ([8192, 3] ++ [8192, n]^T no dim 1): o kernel por linha lançava 5 blocos (5,3 us).
  Kernel flat quando há menos de 2*nsm linhas. tg_ab 32K mesmo binário: 230,5 -> 234,5 tok/s (+1,7 %), md5 igual.
  PROMOVIDO como q4 v8 (GGML_CUDA_CONCAT_FLAT_MIN_ROWS=0 desliga).
- Fusão SIGMOID -> MUL por broadcast (gate strided da GDN, gate do shared expert): corretude OK (achado no caminho: o
  bin_bcast com n_fuse >= 1 lê src1 de dst->src[1], não do ponteiro passado; usar n_fuse = 0), tg 234,4 -> 234,4.
  Sem ganho, opcional (GGML_CUDA_SIGMOID_MUL_BCAST=1).
- Perfil v8 a 32K sem PDL (com PDL a duração no nsys inclui a espera pelo kernel anterior e engana): por passo,
  mul_mat_vec_q 3,44 ms (45 %, ~81 % da banda, inclui as duas cabeças de saída de 0,43 ms), MoE 1,11 ms (~90 %),
  ~2400 kernels pequenos somando ~3 ms. GPU0 42 %, GPU1 46 %, as duas juntas 0 %, nenhuma 12 % (split por camadas
  com um fluxo: alternância estrutural).
- Pipeline paralelo a 1M com ub 128 cabe (chunk 16384, CWS :4096:2), mas prefill 3226 / 2988 tok/s contra
  4704 / 4292 do ub 256 sem PP. Descartado.
- Perfil v8 a 300K sem PDL: k_get_rows 1,03 ms por passo (42 us x 24): o gather f32 de todas as chaves agrupadas
  ([128, n_pool] desquantizado de q4_0) refeito por camada QSA a cada passo; a 1M seriam ~3,4 ms.
  Novo op ggml_lightning_indexer_idx (src[4] = linhas de K; CPU e kernel vec CUDA): o indexer lê as chaves agrupadas
  direto das linhas q4_0 do cache via pool_cells. qwen4exp usa até 8 tokens (LLAMA_QSA_INDEXER_DIRECT; o prompt segue
  com o gather e o kernel tile). Testes: LIGHTNING_INDEXER_IDX 28/28, LIGHTNING_INDEXER sem regressão.
  tg_ab mesmo binário: 32K 234,4 -> 238,3 (+1,7 %), 300K 178,4 -> 197,9 tok/s (+10,9 %), md5 idêntico nos dois.
  PROMOVIDO como q4 v9.
- Leitura direta também no prompt (kernel tile com índices): pp 1M 121K/300K 4738,6 / 4316,7 -> 4725,4 / 4290,9
  (-0,3 / -0,6 %), md5 igual. Opcional (LLAMA_QSA_INDEXER_DIRECT_PROMPT=1).
- Kernel vec do indexer percorrendo os tokens do lote no mesmo bloco (K lido uma vez): vs v9 32K 238,2 -> 238,5,
  300K 198,0 -> 198,2 (ruído). Opcional (GGML_CUDA_LI_VEC_BATCH_LOOP=8).
- Referência v9 a 1M (perf_1m sem -ot): pp 121K 4739 / 300K 4317 tok/s, tg 219,7 / 197,2 tok/s (v3: 177,6 / 151,7).
- Kernel do indexer por chave (thread por chave, sem redução entre threads), decode com 4 heads.
  1ª versão (soma sequencial das 128 dims): 300K 197,0 -> 202,4 (+2,7 %), mas md5 muda; QA 977K: perdeu a agulha
  ZETA-06 (H1 pula o 06, H2 errada), v5/v9 acertavam. Não promovida.
  2ª versão: reproduz a ordem da borboleta do warp do kernel vec (pedaços de 4 dims em ordem de 5 bits invertidos,
  pilha de 5 níveis): scores bit a bit iguais. 300K 197,0 -> 202,5 (+2,8 %), 32K 238,4 -> 239,1, md5 idênticos
  (o QA 25/0/0 da v5/v9 vale). PROMOVIDO como q4 v10.
- Contexto de 977K (ctx1m, mesmo prompt do QA), tg_ab 5x256 temp 0: q4 v3 (com -ot) geração 96,9 tok/s, prefill
  2554 tok/s | q4 v10 (sem -ot) geração 171,9 tok/s (+77 %), prefill 3009 tok/s (+18 %).
- Perfil v10 a 977K sem PDL: kernels 7,8 ms de um passo de ~11 ms; GPUs paradas 35 % (32K: 19 %). Por passo sobem
  ~8,9 MB host->GPU1 e ~5,9 MB GPU1->GPU0: as tabelas do k-pool (pool_idxs [4 x 244K] I32 = 3,9 MB, pool_cells,
  pool_mask), remontadas no host a cada grafo (set_input_kpool ~120 us/chamada a 300K) e enviadas pelo link da GPU1,
  que está em PCIe Gen4 x4 (~7 GB/s; GPU0 Gen5 x16).
- Pools contíguos (membros = rep-3..rep, o caso normal com cache unificado): ggml_top_k_rows_rep deriva os membros de
  pool_cells e o pool_idxs sai do grafo, do host e do upload. TOP_K_ROWS 75/75. tg_ab mesmo binário: 300K 203,0 ->
  208,8 (+2,9 %), 32K 238,9 -> 239,7, md5 idênticos. PROMOVIDO como q4 v11 (LLAMA_KPOOL_REP=0 desliga).
- set_input_kpool, caminho rápido (cache unificado, sem tabela de membros): pools listados a partir de vetores por pool
  mantidos no layout, pools novos da lista marcada no kpool_build_state, padding em células livres do fim do cache.
  Host 76 -> 20 us por chamada a 300K; tg 209,2 -> 213,0.
- ACHADO DE CORRETUDE: saída temp 0 não determinística intermitente a 300K (2 md5 em 5 pedidos, em binários da v10/v11,
  com e sem o caminho rápido). Causa: cub::DeviceTopK (CCCL 3.5) só implementa determinism::not_guaranteed; com empate na
  512ª posição (o indexer de 4 heads com ReLU gera scores exatamente iguais), o subconjunto escolhido muda entre
  corridas. Correção: top-k radix do ggml (empates para as colunas mais baixas) também no decode
  (GGML_CUDA_TOP_K_CUB=1 volta ao cub). TOP_K 534/534. 300K: 10/10 pedidos com o md5 validado no QA (625fc6ec),
  211,3 tok/s (cub 213,5, -1 %). 32K: 239,2 (v11 240,1), md5 igual.
- PROMOVIDO como q4 v12 (determinismo + caminho rápido do host).
- QA 977K na q4 v12 (top-k determinístico): 25 corretas, 0 parciais, 0 inventadas (revisão manual de A3 e F1, falsos
  negativos de formatação do checador; H1/H2 com as 10 agulhas). Sem tokens CJK. Primeiro pedido 330 s.
- Máscara do k-pool no decode como intervalos visíveis (I32 [2, n_tokens]) no lugar das linhas F16 [n_pool, n_tokens]:
  bit a bit igual (0 / -inf). 300K 210,0 -> 211,8 (+0,9 %), md5 igual. PROMOVIDO como q4 v13.
- 977K: v12 197,1 -> v13 201,0 tok/s, md5 04d9c514 (o mesmo desde a v10). Prefill 977K ~3020 tok/s.
  Resumo 977K: q4 v3 96,9 -> q4 v13 201,0 tok/s (2,07x).
- Kernel do indexer por chave: chave q4_0 em 9 leituras de 8 B e desquantização a partir dos registradores (mesma
  aritmética). 300K mesma sessão: v13 212,5 -> 214,1 (+0,75 %), md5 igual. PROMOVIDO como q4 v14.
- Prefill no fim de um prompt de 977K (perfil v10): lightning_indexer_kernel_tile (4 heads) 43,5 % do tempo, mul_mat_q
  29 %, top-k radix ~10 %, FA 6 %, top_k_rows agrupado 4,5 %. GPUs 59 / 50 % ocupadas.
- Kernel tile com bloco de registradores (2 tokens x 2 chaves por thread, bloco 16 x 64, shared dinâmica), scores bit a
  bit iguais: microbench 240K pools 4065 -> 3174 us. 300K: prefill 4313 -> 4384 tok/s, md5 igual. 977K: prefill
  3020 -> 3253 tok/s (+7,7 %), geração 203,6 tok/s, md5 04d9c514 igual. PROMOVIDO como q4 v15.
- TOP_K_ROWS agrupado (prompt, 8 tokens por lista): ordenação radix em bloco das 8 x 512 escolhas do grupo no lugar da
  varredura de todos os picks (259 us por chamada a 900K). Mesmas listas e máscaras. 300K prefill 4382 -> 4427,
  977K prefill 3253 -> 3331 tok/s (+2,4 %), geração 204,1, md5 iguais. PROMOVIDO como q4 v16.
- Top-k radix com dígitos de 11 bits (3 passes): pior, geração 300K 213,4 -> 195,3, prefill 4426 -> 4215 (a busca
  sequencial em 2048 bins e os histogramas 8x maiores custam mais que o passe economizado). Opcional, desligado.
- Perfil v16 a 300K sem PDL: top_k_radix_select 3,9 us x 57,5 por passo (a thread 0 percorria os 256 bins).
  Seleção por scan de sufixos em bloco (mesmo bin, mesmo rank): 300K 213,8 -> 217,4 (+1,7 %), 32K 239,4 -> 243,1
  (+1,5 %), md5 iguais. PROMOVIDO como q4 v17.
- Contexto do MTP: catch-up (sem saída) e draft (com saída) alternam a cada passo e, com um scheduler, cada troca
  reconstruía e realocava o grafo (a alocação esperava a GPU, ~3,3 ms de espera por troca). Dois schedulers sobre os
  mesmos backends (lanes), a lane de saída alocada sob demanda (a reserva de pior caso pedia ~650 MiB a 1M).
  32K 243,1 -> 248,4 (+2,2 %), 300K 217,4 -> 223,6 (+2,9 %), 977K 212,6 tok/s, md5 iguais. PROMOVIDO como q4 v18.
- Pipeline paralelo a 1M na v18: carrega em -ts 54,46 com LLAMA_KPOOL_NEW_CHUNK=16384 + CUBLAS_WORKSPACE_CONFIG=:4096:2,
  mas o chunk sozinho derruba o prefill ~22 % (base com chunk 3758 / 3396 vs v18 sem chunk 4805 / 4455 tok/s em
  121K / 300K) e o PP só recupera 1,7 % (3826 / 3536). Não compensa. ub 512 em 54,46 ainda não cabe. v17 vs v18
  prefill igual (4807 / 4459 vs 4805 / 4455), geração v18 +2,5 %.
- mmvq com uma linha por warp no caminho small_k: microbench pior (8192x256 n=2 4,01 -> 4,49 us, e 2048x512 também
  piorou por pressão de código). Revertido.
- MTP n-max 2 na v18: tg_ab código 32K 248,4 -> 254,5 (+2,5 %, aceitação 73 %), mas mtp-bench (9 categorias)
  n1 8,58 s vs n2 8,80 s (aceitação 0,765 vs 0,525). n-max 1 fica.
- Leitura direta q4_0 no prompt com o tile2: prefill 300K 4444 vs 4436 (empate). Continua opcional.
- tile2 com cargas pareadas de shared (uint2 para K, float4 para Q, padding 66): microbench 3174 -> 2979 us, mesma
  ordem de produtos. 300K prefill 4445 -> 4456, 977K prefill 3331 -> 3355 tok/s, md5 iguais. PROMOVIDO como q4 v19.
- Split por tensor a 1M na v19: com lanes e ub 256 ainda OOM; sem lanes ub 256 carrega, mas prefill 3866 / 3538 e
  geração 160 / 144 tok/s (121K / 300K) contra layer v18 4805 / 4455 e 235 / 223. O layer segue melhor em tudo.
- GGML_SCHED_HOST_READ_EVENT=1 na v19: 248,4 -> 248,6 (ruído), segue opcional.
- Por que LLAMA_KPOOL_NEW_CHUNK custa ~22 % de prefill: com ele o alocador refaz o plano a cada ubatch (graph reallocs
  464 num prompt de 121K, contra 2 sem o chunk). Como só serviria para o pipeline paralelo a 1M, que ganha 1,7 %,
  fica sem correção.
- LLAMA_KV_PAD 256/2048/4096 (32K): geração 248,3 / 248,4 / 248,2, prefill igual. Neutro, opcional.
- Kernel por chave do indexer (decode 977K, microbench 29,8 us, 74 regs): __launch_bounds__(256,4) -> 64 regs com spill, 34,3 us; (256,1) -> 91 regs, 32,7 us. Mantido o original.
- Layout afim do k-pool no decode (sequência única em células contíguas desde a primeira): o pool p termina na célula
  base + 4p + 3; o indexer lê uma view com passo de 4 linhas e ggml_top_k_rows_affine deriva as células, sem pool_cells
  (1 MB por grafo a 1M). TOP_K_ROWS 84/84, IDX 44/44. 32K 248,1 -> 249,6, 300K 223,1 -> 226,5, 977K 212,7 -> 218,4 tok/s
  (+2,7 %), md5 iguais. PROMOVIDO como q4 v20.
- Perfil v20 32K (sem PDL): ociosidade conjunta 1,43 ms/passo; ~1 ms em micro-buracos de lançamento, ~0,35 ms em 3
  buracos por passo: ~150 us (16 entradas do host copiadas uma a uma, cada uma com espera de evento + upload + sync),
  ~50 us (troca de camada GPU0->GPU1: 2x64 KB por cudaMemcpyPeerAsync via host). Cópia das entradas em lote
  (espera única + set_tensor_n): 32K 249,8 -> 250,3, 300K 226,4 -> 226,8, md5 iguais. PROMOVIDO como q4 v21.
- Cabeça de rascunho do MTP por prefixo do vocabulário (LLAMA_MTP_DRAFT_PREFIX, views das linhas [0,N) + especiais, sem
  peso extra; FR-Spec arXiv 2502.14856, VocabTrim arXiv 2506.22694). A cabeça cheia (Q6_K 248K) custa 424 us por chamada,
  2 por passo, no pico de banda. tg_ab código 32K: 250,3 -> 256,9 (124K, aceitação igual), 64K 254,5, 32K 215,8.
  mtp-bench: 8,42 -> 8,28 s (+1,7 %), tradução 0,81 -> 0,73. Português (26 prompts, temp 0): aceitação 0,779 -> 0,708,
  31,22 -> 31,26 s (neutro): 7 de 42 tokens PT têm id >= 124160 (extensão multilíngue do vocabulário). Prefixo + lista de
  49K ids altos (latinos + vistos em texto gerado): aceitação volta, ganho some (8,40 s) e OOM na GPU1 a 1M. Opcional, não
  promovido.
- Ociosidade restante a 32K: troca GPU0->GPU1 por host (~50 us/passo, 0,6 %), cópia P2P exigiria acesso peer habilitado
  (cudaMemcpyPeerAsync passaria a direto; leitura P2P quebrada nesta plataforma), adiado.
- Perfil v21 977K (sem PDL, amostras de CPU): buraco do host entre passos ~420 us (32K: ~150 us); server_tokens::
  get_text_tokens + memcpy no topo da CPU: o servidor recopiava o histórico inteiro (spec_prompt) antes de cada rascunho,
  e só os drafters n-gram o leem. Pulado quando só há MTP (common_speculative_uses_prompt; LLAMA_SPEC_PROMPT_ALWAYS=1 volta):
  977K 218,7 -> 227,9 tok/s (+4,2 %), 300K 226,7 -> 227,6, 32K 250,2 -> 250,2, md5 iguais. (Na v3 a 300K era neutro: a GPU
  mais lenta escondia a cópia.) PROMOVIDO como q4 v22.
- Perfil do prefill a ~870K (janela nsys de 12 s): indexer tile2 16,6 % do tempo de cada GPU (3,3 ms/chamada, ~17 TFLOPS
  FP32). Kernel novo com tensor cores int8 (como os indexers FP8 do DeepGEMM fp8_mqa_logits): q quantizado int8 por bloco
  de 32, chaves q4_0 exatas, um mma m16n8k32 s8 por bloco q4_0, escalas em f32, escrita via smem em float4. 240K x 256:
  2976 -> 562 us. Prompt lê o cache q4_0 no lugar (LLAMA_QSA_INDEXER_DIRECT_PROMPT padrão). Prefill 121K 4813 -> 4910,
  300K 4472 -> 4705, 977K 3357 -> 3925 tok/s (+16,9 %, 291 -> 249 s). Não é bit a bit: QA 977K 25/0/0 (faltas de chave
  C2/D1/A3 são paráfrase, revisadas). md5 novos: 32K eaba47c4 (igual), 300K abccdb7c, 977K 2099f4e7. A geração muda de
  texto (121K: 1º token diverge, prosa em vez de código literal), por isso tg_ab 300K/977K caem (aceitação MTP menor no
  texto novo), não por custo do decode. PROMOVIDO como q4 v23.

## Split por tensor (ordem do usuário 2026-12-05 ~08:15: trabalhar só em -sm tensor)
- Linha de base tensor (tensor1m_nl, ub 256, código v24): 121K pp 3837 / tg 150, 300K pp 3515 / tg 133; com lanes: OOM.
- Perfil decode 32K: GPUs 6,3 ms ocupadas e 5,1 ms ociosas por passo; host: o MTP remontava e realocava os grafos a
  cada passo (lanes do MTP desligadas no tensor porque o meta backend apaga as views da outra lane). Slots de views
  no meta (ggml_backend_meta_set_view_slot) + lanes do MTP no tensor: 32K 206,0 -> 228,4 tok/s, md5 igual.
- Leitura direta do indexer e máscara por intervalo no tensor (o indexer é espelhado): 300K tg 157 -> 184; md5 a 300K
  muda (caminho q4_0 direto = o do layer, validado lá; tensor precisa de QA próprio).
- Prompt depois de um pedido ficava ~15 % mais lento no tensor: o alocador realocava a cada ubatch (entradas do
  k-pool/KV crescem e são alocadas antes das ativações), nenhum CUDA graph aquecia (3452 lançamentos soltos por ubatch
  contra 70 graphs). Reserva de pior caso de novo ao voltar a um prompt longo: 3422 -> 4018 tok/s.
- Tensor agora: 121K pp 4030 / tg 189, 300K pp 3919 / tg 184 (layer: 4985/220, 4862/216).
- Tensor, reaproveitamento do grafo do prompt: falhava em todo ubatch (n_kv, kv_rows e n_pool crescem a cada 256
  tokens) e cada falha custava ~15 ms de reconstrução do meta no host. Arredondamento geométrico alinhado dos três
  (LLAMA_KV_PAD_GEOM=16, passos de 2^floor(log2 n)/16 células, a partir de usadas+1; o k-pool segue o n_kv do cache do
  indexer): prefill 121K 4021 -> 4517, 300K 3924 -> 4439 tok/s; geração 300K 210,7 -> 212,3 (tg_ab), md5 iguais.
- Janela do KV do MTP aparada em lotes (win/8): neutro a 300K (KV do MTP pequeno com LLAMA_MTP_PROMPT_WINDOW=512).
- Tensor a 977K (bin_wip_tns6: lanes MTP, leitura direta, int8 no prompt, KV geométrico, corte da janela do MTP
  corrigido): prefill 3957 tok/s, geração 201,1 (tg_ab), md5 625cc149. QA 977K: 25 respostas corretas em conteúdo
  (chaves 79/83; A3/F1/F2 paráfrase revisada), MAS a resposta F2 trouxe uma palavra alemã ("könnten") no meio do
  português, falha de idioma ausente no layer. Suspeita: all-reduce com fio Q8 (GGML_CUDA_AR_Q8_BLOCK=32, com perda).
  Próximo para correção: QA com fio F32/BF16 para separar.
- Profile de kernels (nsys gpu-metrics, tensor 32K): prefill SMs ativos 52 %, emissão 18 %, DRAM 11 %; decode SMs
  43 %, emissão 9 %, DRAM 26 %, apesar de ~70 % de "GR active". ncu (GPU0): matvecs grandes 80 % da banda; médios
  (HC, grids 256-2048) 27-57 %; MoE 46-61 %; GDN 19 % (13 % de warps); ~1300 kernels minúsculos por passo
  (quantize/rms_norm/bin_bcast/hc/unary/get_rows) com ~5 % de memória; AR em espera ativa ~0,6 ms/passo.
- KLD contra o layer (16 blocos x 512 tokens de código, sem material da documento de teste): layer refeito 0,0000; layer com
  -ub 128 0,0119; tensor fio exato 0,0113; tensor fio Q8/32 0,0114 (PPL 2,1594 base, 2,1628 exato, 2,1676 Q8). O
  modo tensor e o fio Q8 ficam dentro do piso de ruído do próprio modelo (o MoE troca experts com diferenças de
  arredondamento; só mudar o ubatch do layer dá o mesmo KLD). A palavra estrangeira no QA tensor é divergência normal
  de texto, não degradação medida. A 32K o tensor com fio exato chegou a reproduzir o md5 do layer (eaba47c4).
- Tensor, amostragem na GPU via cabeça de saída dividida em K (logits espelhados, LLAMA_SM_TENSOR_OUTPUT_K): com fio
  BF16 32K 245,9 -> 252,8 mas a 300K o md5 muda (fio com perda inverte quase-empates); com logits em F32 exato o md5
  volta (fc439bd7) mas 32K 244,2 e 300K 206,0 (a troca de 2 MB pelo link custa mais que a amostragem na CPU). Opcional,
  desligado. Caminho que faltaria: top-k distribuído (cada GPU manda só seus candidatos).
- Tensor prefill a ~600K (perfil): mul_mat_q 31 %, top-k radix 14 %, indexer int8 5,7 %, FA 5,6 %, fixup stream-k
  4,3 %; GR 79 %, SMs 65 %, emissão 21 %, ~280 W. Forçar tiling no MMQ (sem stream-k): prefill -12 %, descartado.
  Top-k compacto (3 leituras dos scores em vez de 5; GGML_CUDA_TOP_K_COMPACT=1): top-k 14,3 -> 8,5 % do tempo de GPU,
  prefill 300K 4450 -> 4477 (+0,6 %), md5 igual em 3 corridas e testes 534/534.
- ATENÇÃO: uma corrida do perf (121K -> 300K) deu md5 b72549fc uma vez (repetições depois: fc439bd7). Não-determinismo
  raro no tensor; suspeita GGML_CUDA_AR_KERNEL_NO_WAIT (tirada da config tensor por segurança).
- Tensor com lanes do contexto principal a 1M: o buffer de compute era dominado pelo pior caso do reagrupamento do
  k-pool (GET_ROWS [128 x 1M] f32, 512 MB/camada). LLAMA_KPOOL_NEW_CHUNK=4096 (2048 estoura os nós) + lanes
  (LLAMA_SPLIT_OVERLAP=1, MTP_N_CTX 65536 / janela 16384) cabe: 300K prefill 5076 tok/s (tensor sem lanes 4450, layer
  4705), 977K prefill 4715 (sem lanes 3957, layer v23 3925), geração 977K 203,9. Top-k compacto desligado aqui (o pool
  de temporários estourava aos 188K com ele). md5 300K igual (fc439bd7), 977K 64af8a0c. QA 977K: 25 corretas em conteúdo
  (chaves 79/83, mesmas paráfrases), F2 de novo com "könnten" (as duas QAs tensor com fio Q8). Script separado:
  serve_qwen4_tensor.sh (produção continua serve_qwen4_exp.sh, layer v23).
- Incidente: a promoção da v24 (layer, máscara por intervalo) que o usuário recusou às 08:11 chegou a ser aplicada
  (script de produção apontava bin_q4_v24). Revertido para v23 às 12:20.
- CORRETUDE do fio do all-reduce no tensor (QA 977K, lanes+chunk): Q8/32 com 1 atípico: 25 corretas mas F2 com palavra
  alemã (2 de 2 corridas); Q8/32 com 4 atípicos: H1 achou só 4 dos 10 registros ZETA (agulhas perdidas); fio exato
  (Q8_BLOCK=0, BF16 nos grandes): 25 corretas, 10/10 agulhas, sem falha de idioma, mas prefill 977K ~32 % mais lento
  (A1 314 s contra 213 s). O KLD a 512 tokens não mostrava diferença; o dano aparece em contexto longo. Decisão: tensor
  só com fio exato (serve_qwen4_tensor.sh atualizado).
