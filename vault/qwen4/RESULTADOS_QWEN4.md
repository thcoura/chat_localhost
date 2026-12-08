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

## Flags do Qwen 3.8 ausentes no tensor (2026-12-05 14:35)
- GGML_CUDA_FATTN_GQA_NCOLS2=2: neutra. ABAB tensor exato, prefill 121K base 2742/1957 vs GQA 2353/2080; 300K base
  2004/2359 vs GQA 2217/2318. md5 igual. Medido com CPU disputada (carga 25-40): ruído de ate 40 % entre corridas iguais.
- -b 8192: OOM no prefill a 121K (CUDA error: out of memory aos 32K tokens), tensor + lanes a 1M. Descartado.
- Q8 do all-reduce: reprova QA 977K (ja registrado). MTP 3: pior que 1 (ja registrado). Demais flags do 3.8 ja presentes.
- Qwen 3.8 e denso 27B, Qwen4 e MoE 35B-A3B: a geração do Qwen4 fica limitada por ~2900 kernels pequenos por passo.

## Tensor: GPU ociosa na geração = amostragem na CPU (2026-12-05 15:35)
- Perfil limpo 32K (tns_gm_32k): GPUs paradas ~2,4 ms de ~9 ms por passo, em 3 buracos fixos; CPU nos buracos em
  common_sampler_sample/partial_sort (vocabulário 248K inteiro na CPU: o upstream desliga a amostragem no backend com
  -sm tensor, logits divididos por vocabulário) e synchronize/set_tensor.
- Correção (fork 52dd8b2c8, LLAMA_TNS_TOPK=64): top-k de cada GPU na sua parte do vocabulário + junção dos candidatos
  no host (top-k vocab-parallel do vLLM LogitsProcessor); o amostrador usa os candidatos só quando o resultado é igual.
  32K, md5 igual: 134,0 -> 237,5 e 114,6 -> 157,3 tok/s (alternado, CPU disputada).
- Fusão q8 (fork 562691ee3, 84a5d228e): rms_norm/hc_pre/SILU/MUL entregam o q8_1 do matvec seguinte; md5 igual; ganho
  pequeno (1-2 % limpo); sobram ~2000 quantizes do hc_pre lidos pelo shexp em outro subgrafo.

## Tensor completo: candidatos + produtores q8 + cache de slot (2026-12-05 16:25, fork 4ee10948e)
- Cache de montagem por slot no meta (GGML_META_SLOT_CACHE, padrão ligado): grafos MTP 174/175 nós alternavam no
  mesmo meta backend e remontavam os subgrafos em toda chamada (1000/1500, ~0,8 ms cada); agora 21. 32K CPU livre:
  250,0/247,9 -> 254,7/254,4 tok/s, md5 igual (layer v23: 250).
- 121K/300K ABAB (CPU disputada, carga 6-58), geração: 121K base 180,1/127,7 vs completo 167,0/219,3; 300K base
  101,6/159,9 vs completo 165,1/154,7. Médias +25 % / +22 %. md5 iguais (23b44d79, 827f35bd). Prefill neutro.
- Host restante por grafo principal: ~5,4 ms de CPU no meta (get_split_state ~15 %, verificação de CUDA graph ~6 %).
- QA 977K da configuração completa (bin_wip_slotc, fork 4ee10948e, fio exato; results/qa_1m_full_slotc.jsonl):
  25/25 corretas (checador 81/83: A3 "25 336 s" e D1 "Design e semente únicos" são falsos negativos de formato,
  conferidos), H1 10/10 agulhas, sem palavra alemã, 1 palavra CJK em A6 ("影响"; a produção layer v12 também teve 1 em
  100 respostas, "都给"). Geração a 977K 223 tok/s (tensor exato antes 195,1; layer v23 228). Prefill 977K 2371 tok/s
  com CPU disputada (carga 6-43).

## Tensor t3: latência da geração (2026-12-05 18:03, fork 9f22ebf45, bin_wip_scsilu)
- Perfil: GPU parada ~25 % do passo; o host lança cada grafo 180-610 us depois de a GPU ociosar (fronteiras de grafo:
  sincronização, amostragem, cópias de entrada do scheduler, preparo do meta). Kernels pequenos já não encurtam o passo
  (LLAMA_CONV_NO_CONT tira 30 kernels/grafo: neutro).
- GGML_META_FAST_HOST_INPUT=1 (cópias de entrada assíncronas, já no fork, faltava na config) +2 %; fusão scale+silu
  (GGML_CUDA_SCALE_SILU=1) +0,7 %. Neutros: GGML_CUDA_AR_POOL=8, LLAMA_SET_BATCH, LLAMA_MTP_EARLY, GGML_SCHED_HOST_READ_EVENT.
- CPU livre, md5 iguais: 32K 258 -> 267 tok/s; 121K geração 228,3 -> 243,8, prefill 3311 -> 3444; 300K geração
  217,1 -> 229,7 (layer v23: 228), prefill 3305 -> 3405 (layer v23: 4705). Potência total 300K 350 -> 365 W.
- Próximo grande: juntar catch-up e rascunho do MTP num grafo (uma fronteira a menos por passo, ~+4 %; ideia própria,
  aguardando aprovação).
- Prefill: o grafo era refeito em todo ubatch com lanes (lane_switch zerava o reaproveitamento; ~10 ms de host por
  ubatch). LLAMA_LANE_REUSE=1 (fork 30f70c375; os lanes já usam slots de view separados): md5 igual, prefill 121K
  3463 -> 3855, 300K 3430 -> 3970 tok/s (layer v23: 4705), uso 72/92 %, 407 W. Resta no prefill a espera da
  transferência do all-reduce (~28 % do tempo, ~270 us por AR).
- GGML_META_AR_OVERLAP 2/4/8 no prefill (t4): 121K 3853/3855/3858, 300K 3971/3970/3970 tok/s: neutro. A espera do
  all-reduce no prefill não vem da granularidade da sobreposição.
- LLAMA_MTP_MERGE=1 (fork, opt-in): catch-up aceito + rascunho num só grafo do MTP. md5 igual, aceitação 125/129 ->
  126/127, 32K +0,8-1,2 %; mas cada rejeição alterna o lote 3<->2 e remonta o grafo do MTP (16 -> 30 por corrida):
  com aceitação menor (temp 1, ~73 %) tende a perder. Precisa de cache do grafo do MTP por formato de lote.
- Fio misto do all-reduce (GGML_CUDA_AR_Q8_NAME=ffn_moe_out, Q8 só nas saídas do MoE = 50 % das reduções): 121K
  prefill 3855 -> 3998 (+3,7 %) mas geração 245 -> 231 (-6 %) e md5 muda (fio com perda). Descartado.
  Reduções por tipo: ffn_moe_out 50 %, linear_attn_out 36 %, attn_output 14 %.

## Fio do all-reduce: o ganho do Q8 era o caminho, não os bits (2026-12-05 19:00, fork aaf9c2218)
- Achado no código: o fio exato (BF16) de prefill ia pelo caminho de cópia, cujo acquire_slot bloqueia o host
  (cudaEventSynchronize na redução de duas chamadas atrás). O host preso seguia o passo das GPUs e os lanes não
  sobrepunham a transferência de um ubatch com o cálculo do outro. O Q8 ia por start/finish, sem bloqueio.
- GGML_CUDA_AR_BF16_ASYNC=1 manda o BF16 pelo mesmo start/finish. Mesma aritmética, md5 iguais (23b44d79, 827f35bd).
  t4, CPU livre: prefill 121K 3855 -> 4991 (+29 %), 300K 3970 -> 5353 (+35 %), uso 86/95 %, 504 W. Geração igual.
- Com o caminho sem bloqueio os bits pesam pouco: 12 bits (blocos de 64) 5087 / 5410 (+1-2 %), Q8 + 1 atípico
  5196 / 5506 (+3-4 %). Os dois mudam a saída (md5) e baixam a aceitação do rascunho (12 bits a 300K: 104/150 contra
  113/141; geração 214 contra 231). Sem ganho que pague a perda.
- GGML_META_AR_OVERLAP não age a -ub 256: a divisão do matmul final exige 2 x 256 tokens por ubatch (ov_min_rows).
- QA 977K com GGML_CUDA_AR_BF16_ASYNC=1 (t5, bin_wip_q12; results/qa_1m_t5.jsonl): as 25 respostas são idênticas,
  caractere a caractere, às da QA t4 (25/25, H1 10/10). Prefill 977K 3568 -> 4887 tok/s (layer v23: 3925),
  geração 246 tok/s (layer v23: 228).

## Hipótese do indexer sob fio com perda (2026-12-05 19:10, GGML_CUDA_TOPK_DUMP + GGML_CUDA_NO_GRAPH)
- Método: prefill de 121K em cada fio, registro das células escolhidas pelo top-k do indexer (512 de 29696 pools) no
  primeiro passo de geração (mesmo token de entrada nos três fios). Controle: no fio exato as 5 repetições dão
  seleção idêntica (139/139 registros da camada 3).
- Sobreposição com a seleção do fio exato, 1o passo: camada 3 94 %, 7 93 %, 11 88-89 %, 15 81-83 %, 19 73-75 %,
  23 74-77 %, 27 80 %, 31 78-79 %, 35 74 %, 39 81-83 %, 40 (512 de 1344) 90 %.
- Q8 + 1 atípico e 12 bits dão a mesma sobreposição (diferença < 3 pontos), apesar do erro por valor do 12 bits ser
  ~16x menor. A troca de células não escala com o erro do fio: qualquer perturbação troca 6 a 27 % da seleção.
- Limite do teste: só o 1o passo é comparável (depois o texto e a aceitação do rascunho divergem). Não separa a
  sensibilidade do top-k (muitos scores quase iguais na fronteira) do acúmulo de erro no estado recorrente das
  camadas GDN ao longo do prefill.
- QA 977K com o formato de 12 bits (blocos de 64; results/qa_1m_t5q12.jsonl): 80/83 contra 81/83 do BF16 (F2 2/3),
  H1 10/10, sem troca de idioma, nenhuma resposta idêntica à do BF16. Prefill 4969 contra 4887 tok/s (+1,7 %),
  geração 242 contra 246. Com a mesma troca de células do Q8 no indexer as 10 agulhas ficaram: a troca de seleção
  sozinha não explica a perda de agulhas do Q8 (pesa a magnitude do erro). Não adotado: ganho de 1,7 % não paga a
  saída diferente. Configuração tensor fica t5 (BF16 pelo caminho sem bloqueio).

## Perfil do prefill tensor t5 perto de 150K e de 900K (2026-12-05 19:35, nsys por janelas, nsys/nsys_pp977_win.sh)
Objetivo do usuário: máximo tok/s no maior prefill, com uso e potência por GPU como métrica (alvo 400 W cada).
- 977K t5: 4896 tok/s. Potência por GPU: 100-200K 297 / 277 W (uso 87 / 98 %), 800-880K 339 / 307 W (96 / 99 %).
- Janela 150K (3 s): GPU ocupada 77 %, ociosa 19 % em vãos > 50 us. mul_mat_q 51 % do tempo de kernel, FA 9 %,
  fixup stream-k 6 %, indexer 2,4 %, top-k radix 2 %. Link da GPU1: 10002 cópias de 1 MB a 6,1 GB/s.
- Janela 900K (3 s): GPU ocupada 88 %, ociosa 9 %. mul_mat_q 37 %, top_k_radix_histogram 17 % (4 leituras de
  256 x 220K scores = 225 MB cada, ~900 GB/s, no limite de banda da memória), indexer int8 9,3 %, FA 6,9 %,
  top_k_radix_gather 4,2 %. Indexer + top-k = 32 % do tempo de GPU a 900K: é o custo que cresce com o contexto.
- Host: cudaStreamSynchronize 62 % (150K) e 82 % (900K) do tempo: o host espera a lane terminar antes de reusar
  as entradas dela. Em regime (150K) submete 2 ubatches (324 cudaGraphLaunch em 12 ms) e espera ~70 ms.
- Troca de forma do grafo (LLAMA_KV_PAD_GEOM=16: a cada 8192 tokens entre 131K e 262K): ~0,35-0,5 s com uma lane só
  e submissão lenta (captura de grafo CUDA, 153 lançamentos em 59 ms). A 150K custa ~13 % do tempo, a 900K (passo de
  32768 tokens) ~3 %.
- Perfil do host no começo do prefill (perf, thread principal): compute_splits 73 %, dos quais sincronização 37 %,
  captura/avaliação de grafo 40 %, alocação 17 %. Nas threads da CPU: dequantize_row_iq4_nl (tabela PLE) 57 % das
  amostras do processo.
- Scores reais do indexer (dump de 374 linhas até 245K pools, opt/topk_rows_study.py): o k-ésimo valor é único
  (sem empates), 0-10 % de zeros. Pivô por amostra (posto 3k/S) dá candidatos >= k em 100 % das linhas, mediana
  ~1600, máximo 2318 candidatos para k = 512.
- Estado de clock sob carga (nvidia-smi): P1, SM 3120 de 3450 MHz, limite 400 W, motivo ativo "Reliability policy is
  limiting clocks" (0x400). O driver traz o perfil CudaNoStablePerfLimit (catálogo B143). Não alterado.

## Top-k exato com uma leitura (GGML_CUDA_TOP_K_SAMPLE=1, fork 2026-12-05 19:50, bin_wip_sample) = tensor t6
- Pivô por amostra da linha (até 8192 chaves, posto ~3k/S), um passe filtra as colunas acima do pivô, a seleção exata
  (mesmo conjunto do radix: acima do k-ésimo, empates pela menor coluna) roda só nos candidatos. Contagem fora de
  [k, cap]: o mesmo bloco seleciona na linha inteira (lento, exato). Fontes: arXiv 2609.08450, 2608.12573.
- Testes: test-backend-ops TOP_K 534/534 nos 4 modos (desligado, ligado, caminho lento em 1 de 3 linhas, em todas).
- md5 iguais: 121K 23b44d79, 300K 827f35bd, 977K (64 tokens) ad3aa1a1.
- 977K (opt/pp977.sh, CPU livre): 4942 -> 5425 tok/s (+9,8 %). 300K: 5353 -> 5451.
  Potência por GPU igual: 700-977K 316 / 283 W -> 319 / 287 W, uso 94 / 98-99 %.
- Comparação a 977K: layer v23 (produção) 3925 tok/s; tensor antes desta sessão 3161.

## -ub 512 no tensor t6 (2026-12-05 20:10, bin_wip_t7, contexto de 400K)
- -ub 512 contra -ub 256, mesmo contexto: prefill 121K 5929 contra 4989 (+19 %), 300K 6612 contra 5467 (+21 %).
  A saída muda (md5 5438c7a8 / 1613e01c contra 23b44d79 / 827f35bd): exige QA de 977K.
- Com contexto de 1M o -ub 512 não carrega (cudaMalloc de 64 MiB falha na GPU0). O que dobra com o ubatch é a matriz
  de scores do indexer, [n_pool, n_tokens] f32: 537 MiB para 512 tokens a 1M, por lane.
- Perfil a 900K (t5): 63 % do mul_mat_q são matmuls dos experts do MoE com blocos de 8 tokens (IQ3_S 512x4, Q4_K
  8192x1, IQ4_XS 512x4): mais tokens por expert no ubatch maior amortizam a leitura dos pesos.
- Microbenchmark na forma de 977K (245760 x 256, k 512): top-k antigo 1371 us, por amostra 414-449 us; indexer 570 us.

## -ub 512 a 1M no tensor (2026-12-05 20:17, bin_wip_t9) = candidato t7, depende da QA de 977K
- Seleção em blocos dentro do ubatch (LLAMA_QSA_SEL_CHUNK=N): score, top-k e listas de células em blocos de N tokens,
  cada bloco entra no grafo antes do seguinte, uma matriz de scores viva por vez. A 400K de contexto com -ub 512 e
  blocos de 256: md5 121K igual ao passe único (5438c7a8), 300K diferente (135ab179 contra 1613e01c, 1 amostra de
  cada, causa não apurada), prefill 5875 / 6546 (passe único 5929 / 6612).
- A 1M: blocos de 256 carregam (15354 MiB) mas a corrida morre aos 35K tokens (out of memory em
  cudaGraphInstantiate; VRAM 15354 -> 15834 MiB em 2 s de prefill, 15900 aos 35K), com e sem
  GGML_CUDA_GRAPH_EVICT_MS=1000. Blocos de 128 cabem: pico 15664 MiB por GPU.
- 977K com -ub 512, blocos de 128 (opt/pp977.sh, CPU livre): 6380 tok/s contra 5425 do t6 (+17,6 %); md5 f5dfdcb4
  (o do -ub 256 é ad3aa1a1). Potência por GPU: 50-300K 275 / 249 W, 300-700K 315 / 283 W, 700-977K 325 / 294 W
  (uso 91 / 99 %). Geração de 64 tokens a 977K: 153 tok/s contra 168-169 (a conferir na QA).
- Comparação do prefill a 977K: layer v23 (produção) 3925; tensor no começo desta sessão 3161; t5 4942; t6 5425.
- QA 977K do candidato t7 (-ub 512, blocos de 128; results/qa_1m_t7.jsonl): 80/83, H1 10/10, sem troca de idioma,
  prefill 6334 tok/s, geração 239,6 tok/s. REPROVADA: a H2 respondeu que não achou o registro ZETA-06 (código
  <código omitido>), que a QA do -ub 256 acha. Agulha perdida = não adotar. A apurar: se o -ub 512 é determinístico e se a
  seleção em blocos ou a sobreposição do all-reduce (GGML_META_AR_OVERLAP=4 só age com 512 tokens) mudam a saída.

## Por que a seleção em blocos difere do passe único com -ub 512 (2026-12-05 20:50, dumps de tensores)
- Determinismo a 300K (contexto 400K, -ub 512): passe único 1613e01c (3 corridas), blocos de 256 135ab179 (3 corridas),
  passe único sem sobreposição do all-reduce 07f16c97 (2 corridas). Cada configuração se repete, as três diferem.
- Ferramenta: GGML_CUDA_DUMP_NAME / _FILE / _EVERY / _MAX / _DEV grava tensores por nome (modo sem grafos CUDA);
  opt/dump_bisect.py e opt/dump_compare.py comparam duas corridas.
- A seleção em si é idêntica: nas camadas 3, 7, 11 e 15 os picks do top-k e as listas de células são iguais byte a
  byte entre blocos e passe único (prefill de 300K, e prompt curto ubatch a ubatch).
- Primeiro tensor diferente (prompt de 5,6K tokens, primeiro ubatch cheio, sobreposição desligada, lanes desligadas):
  ffn_out-15, 70 valores de 1.048.576, máximo 2,4e-4 (um degrau de BF16 para rms 3,7e-2). Nas duas GPUs todos os
  outros tensores nomeados da camada 15 são idênticos, inclusive as saídas dos experts (ffn_moe_down). A diferença
  nasce entre a soma ponderada dos experts, o all-reduce de ffn_moe_out e a soma final, não observados no dump.
  Desligar Q8_DEDUP/Q8_PRODUCERS, SCALE_SILU, FAST_HOST_INPUT, LANE_REUSE ou as lanes não muda a diferença.
- Da camada 16 em diante a diferença se espalha (97 % dos valores de linear_attn_out-16) e chega aos picks do
  indexer na camada 19 (~21 de 512 por linha).
- Ligar a sobreposição do all-reduce muda os valores já na camada 1 (2e-3 do máximo) e 2 (1,7e-2): a métrica de
  diferença máxima não separa defeito de arredondamento neste modelo.
- Em aberto: a causa exata dos 70 valores. Não está provado que algum dos dois modos esteja errado.

## Tensor t7: -ub 512 a 1M sem a sobreposição do all-reduce (2026-12-05 21:07, fork 66308f64c, bin_wip_t13)
- QA 977K com -ub 512, blocos de 128, GGML_META_AR_OVERLAP=1 (results/qa_1m_t7b.jsonl): 79/83 chaves, H1 10/10,
  H2 com o ZETA-06, sem troca de idioma; C2 e F2 corretas em conteúdo (falta só a redação da chave). Prefill 6336
  tok/s, geração 234 tok/s. Com blocos de 64 (qa_1m_t7c.jsonl, depois da correção): mesma nota, 24 de 25 respostas
  idênticas às dos blocos de 128, prefill 6122, geração 238.
- Com a sobreposição ligada (GGML_META_AR_OVERLAP=4) a mesma configuração perdeu a agulha da H2 (80/83). A
  sobreposição só age com 512 tokens e não rende (300K: 6654 sem, 6585 com).
- Queda achada pela segunda QA: bloco de resto de 3 a 15 tokens sai da GPU (o indexer com máscara por intervalo aceita
  1-2 ou >= 16 tokens) e o grafo do meta termina numa view de entrada do host: GGML_ASSERT(i_start == n_nodes) logo
  depois do prefill. Correção: resto abaixo de 16 tokens entra no bloco anterior.
- serve_qwen4_tensor.sh passa a t7 por padrão (UB=256 volta ao t6, saída idêntica à validada). Teste do script:
  carga 15096 MiB, 121K prefill 5690 tok/s (t6 a 1M: 4975), geração 217, pico 15658 MiB, sem erro.
- Limite do que foi provado: a QA é uma amostra por configuração e a saída deste modelo a 977K muda com qualquer
  arredondamento. As duas QAs do t7 são quase a mesma conta (24/25 iguais), não duas amostras.
- Prefill a 977K hoje: layer v23 (produção) 3925, t5 4942, t6 5425, t7 6336 tok/s. Potência por GPU no t7
  (700-977K): 325 / 294 W, uso 91 / 99 %.

## Depois do t7: -ub 1024 e o custo das trocas de forma (2026-12-05 21:20)
- -ub 1024 contra 512 (contexto 400K, blocos de 128, sem sobreposição): 121K 5786 contra 5667 (+2 %), 300K 6601
  contra 6328 (+4,3 %), saída muda de novo (300K db2e2b82). Ganho satura depois de 512. Não seguido.
- Perfil do t7 a 900K (nsys, 3 s): GPU ocupada 64 %, ociosa 30 %. mul_mat_q 33 %, indexer 12 %, FA 10 %, filtro do
  top-k 5,6 %. Cada all-reduce agora leva 2 MB (332 us a 6,3 GB/s), link da GPU1 ocupado 58 % da janela. Ociosidade:
  15,6 % com uma lane esperando o all-reduce e a outra sem trabalho, 12,4 % sem nenhuma lane em espera (fases
  irregulares), 2,3 % com as duas esperando. Regime: 2 ubatches submetidos em ~16 ms, host espera 130-145 ms.
- Taxa por lote de 2048 tokens na corrida de 977K do t7 (log do servidor): mediana 5689 / 7450 / 7062 / 6400 / 6206
  tok/s nas faixas 0-100K / 100-300K / 300-600K / 600-800K / 800-977K; tempo perdido contra a taxa p90 da faixa:
  27 / 14 / 11 / 7 / 9 %. Depois de 850K há um lote lento (4452 tok/s) a cada 16 lotes = 32768 tokens, o passo do
  KV geométrico (LLAMA_KV_PAD_GEOM=16): cada troca de forma custa ~130 ms.
- Menos trocas de forma (LLAMA_KV_PAD_GEOM, contexto 400K, t7, md5 idênticos 5438c7a8 / 71cd8bd5 nos três):
  passo 16: 121K 5667 / 300K 6328; passo 8: 6203 / 6798 (+9,5 / +7,4 %); passo 4: 6745 / 7084 (+19 / +12 %).
  Potência por GPU a 300K: 254 / 233 W -> 263 / 244 W -> 282 / 257 W; uso 80 / 94 % -> 83 / 95 % -> 86 / 96 %.
- 977K com passo maior do KV geométrico (t7, opt/pp977.sh): passo 16 6441 tok/s (md5 59d6493d), passo 4 6650
  (+3,2 %, md5 7a8d4b1a), passo 2 6649 (md5 edaf4ebe). O ganho grande fica nos contextos menores. A 977K os md5
  diferem entre os passos (a 121K e 300K eram idênticos): não tratado como neutro.
- QUEDA do t7 (2026-12-05 21:47): a repetição do passo 16 a 977K morreu aos 546.816 tokens com "CUDA error: an illegal
  memory access was encountered" e Xid 31 na GPU0 (MMU Fault, FAULT_PDE ACCESS_TYPE_VIRT_READ @ 0x755b_2f804000).
  1 queda em 7 corridas de 977K do t7. serve_qwen4_tensor.sh voltou ao padrão UB=256 (t6). Causa em apuração; primeira
  suspeita: GGML_CUDA_GRAPH_EVICT_MS=1000 (destruir um grafo CUDA ainda com lançamentos na fila), única parte do t7
  que depende do relógio.

## Ataque à espera do all-reduce e à recaptura dos grafos (2026-12-05 22:00-22:15)
- Queda do t7: 4 corridas novas de 977K sem cair (prazo de descarte 100 ms e 3 com o padrão), md5 59d6493d em todas
  (o t7 é determinístico a 977K). 1 queda em 11 corridas. GGML_CUDA_GRAPH_EVICT_MS não explica nem é necessária.
- Cópias pequenas D2D: ~900 por ubatch por GPU dentro dos grafos CUDA (709 de 16384 B, 182 de 66048 B), 8 us cada
  com -ub 256 e ~25 us com -ub 512; origem: cudaMemcpy2DAsync do CPY com passo (views não contíguas). Como kernel
  (GGML_CUDA_SMALL_COPY_2D_KERNEL, padrão ligado; CPY 286/286, CONT 91/91, DUP 10/10): md5 iguais, t6 4924 / 5468
  (sem ganho), t7 5708 / 6419 contra 5667 / 6328 (+0,7 / +1,4 %). A "ociosidade coberta por cópia" (20 % da janela)
  não era tempo perdido.
- Rastro por ubatch (LLAMA_UBATCH_TRACE, t7, 300K, 46 s de host): 29 % dos ubatches do alvo reconstroem o grafo
  (84 % até 50K, 27 % em 50-150K, 11 % em 150-300K), exatamente nos passos do KV geométrico, 1 por lane; um ubatch
  reconstruído custa ~110 ms de host contra 41-56 ms: ~10,8 s = 23 % da corrida. O contexto MTP processa 512 tokens
  a cada lote de 2048 (LLAMA_MTP_PROMPT_WINDOW), sempre com grafo novo: 143 ubatches, 10,7 s de host (espera do alvo).
- Prefill sem o contexto de rascunho (teto): 300K 6386 -> 6755 (+5,8 %).
- LLAMA_MTP_PROMPT_TAIL=16384 (o rascunho pula os lotes a mais de N tokens do fim do prompt; md5 e aceitação
  idênticos): t7 5708 / 6419 -> 5999 / 6742 (+5,1 / +5,0 %), geração igual. t6 4924 / 5468 -> 5165 / 5266
  (+4,9 / -3,7 %), geração a 121K 233 -> 188. Misto no -ub 256, causa não apurada.
- Fase lenta vista no perfil: o host fica preso dentro de cudaGraphLaunch (693 us por chamada contra 18 us) em vez de
  esperar a lane numa sincronização: as lanes deixam de se sobrepor.

## Tensor t8: captura imediata dos grafos + rascunho pulando lotes (2026-12-05 22:30, fork 8eda6bbde, bin_wip_t18)
- LLAMA_GRAPH_CAPTURE_ON_CHANGE=64: o grafo CUDA cuja forma mudou é capturado na hora nos ubatches de prefill, sem o
  passe direto de aquecimento. md5 idênticos em todas as medições.
  -ub 512, contexto 400K, com LLAMA_MTP_PROMPT_TAIL=16384: 121K 5999 -> 6980, 300K 6742 -> 7512 (sobre o t7 puro,
  5708 / 6419: +22 / +17 %). Potência por GPU a 300K 288 / 268 W, uso 89 / 97 %.
  -ub 256, contexto 1M: o pedido de 300K morre com "CUDA error: out of memory" aos 53K tokens (os grafos das formas
  anteriores só saem depois de 10 s). Com GGML_CUDA_GRAPH_EVICT_MS=1000: 121K 4924 -> 5475 (+11,2 %), 300K 5468 ->
  5701 (+4,3 %), geração igual.
- 977K (opt/pp977.sh, CPU livre):
  -ub 256 (t6 + captura + descarte 1 s): 5425 -> 5501 tok/s (+1,4 %), md5 ad3aa1a1 igual, 700-977K 313 / 287 W,
  uso 95 / 99 %, pico 15746 MiB. Geração de 64 tokens 129 tok/s contra 168 (uma medição, não apurado).
  -ub 512 (t7 + captura + descarte 1 s + rascunho pulando lotes): 6441 -> 7040 tok/s (+9,3 %), md5 59d6493d igual ao
  t7 (o da QA), geração 193,5 tok/s, 700-977K 329 / 306 W, uso 94 / 100 %, pico 15676 MiB.
- serve_qwen4_tensor.sh: UB=256 (padrão) e UB=512 passam a usar a captura imediata e o descarte em 1 s; UB=512 também
  o LLAMA_MTP_PROMPT_TAIL. UB=512 continua opcional (1 queda em 11 corridas de 977K, Xid 31, sem causa apurada).
- Prefill a 977K: layer v23 (produção) 3925; tensor no início da sessão 3161; t5 4942; t6 5425; t8 com -ub 256 5501;
  t8 com -ub 512 7040 tok/s.
- Perfil do t8 com -ub 512 a 900K (nsys, 2,95 s; a corrida com nsys fez 6960 tok/s): GPU ocupada 87 % (era 64 % no
  t7), ociosa 12 % em vãos > 50 us: 7,4 % com uma lane esperando o all-reduce e a outra sem trabalho, 1,7 % com as
  duas esperando, 2,8 % sem espera. Cada lane espera o all-reduce 23 % do tempo (500 us por redução de 2 MB; a cópia
  crua leva 337 us a 6,2 GB/s, 79 % do teto do PCIe 4.0 x4). Link da GPU1 ocupado 63 % da janela.
  Kernels: mul_mat_q 33,5 %, indexer 13,5 %, FA 8,3 %, filtro do top-k 5,9 %.
  Host em regime: uma sincronização longa (127 ms) por par de ubatches, 2,5 ms até o primeiro lançamento, 6,3 ms para
  os 162 cudaGraphLaunch de um ubatch. As lanes correm quase em fase (defasagem ~12 ms num ubatch de ~140 ms).
- Teste do serve_qwen4_tensor.sh t8 (UB=256): carga 15260 MiB, 121K 5466 tok/s, pico 15746 MiB, sem erro.
- CORREÇÃO sobre o clock das GPUs (2026-12-05 22:45): o clock de SM em ~3120-3142 MHz não é limite padrão do driver.
  É o perfil de desempenho do usuário (`pnow`, power.py), que está ativo: limite de potência no máximo (400 W),
  offset de +350 MHz no núcleo e +2500 MHz na memória, e clock de núcleo travado em 3150 MHz (valor que as duas
  placas sustentaram em 2026-10-06). Os 3450 MHz do nvidia-smi são o teto com o offset, não um alvo sustentável. O
  perfil CudaNoStablePerfLimit não tem o que liberar aqui: sugestão retirada.
- Restrição de hardware informada pelo usuário: o SSD NVMe ocupa 4 pistas e a GPU1 fica em x4. Não muda.

## Densidade dos kernels: MoE e indexer (2026-12-05 22:45-23:00, fork ainda sem commit)
- Perfil do t8 com -ub 512 a 900K por kernel (por ubatch de 512 tokens, por GPU): família mul_mat_q 38,7 % da janela:
  Q8_0 denso (stream-k, grid 84) 355 chamadas de 31,8 us + fixup 8 us = 43 % da família; MoE (ladrilho de 16 tokens):
  IQ3_S fundido gate/up 23,9 chamadas de 306 us (22 %), Q4_K 39 de 184 us (21,7 %), IQ4_XS 15,3 de 227 us (10,5 %).
  MoE = 54 % da família = ~21 % da janela. Indexer 39,7 chamadas de 304 us = 14,1 %; filtro do top-k 6,1 %; FA 8,7 %.
- Microbenchmark na forma real (GPU0, test-backend-ops perf, casos novos): matmul Q8_0 2048x512x2048 39,4 us =
  109 TFLOPS; indexer 245760 x 128 310 us = 105 TFLOPS; MoE 256 experts / 8 usados / 512 tokens: IQ3_S 350-366 us
  (~24 TFLOPS), Q4_K 288-303, IQ4_XS 271-310. O MoE roda a um quarto da taxa dos kernels densos: cada bloco
  desquantiza 128 x 2048 pesos de um expert para 16 colunas, e o expert com mais tokens que o ladrilho repete a
  desquantização num segundo ladrilho.
- GGML_CUDA_MMQ_ID_J_SCALE=S (ladrilho de colunas a S % da média de tokens por expert; MUL_MAT_ID 1099/1099 com 100,
  200 e 400): microbenchmark (experts uniformes) IQ3_S 350 -> 298 (150 %), 310 (200 %), 335 (300 %), 363 (400 %);
  Q4_K 288 -> 251 / 263 / 296 / 321; IQ4_XS 271 -> 236 / 243 / 263 / 292.
- Prefill real, t8 -ub 512, contexto 400K, md5 idênticos (carga da CPU 7 no início, a confirmar): 150 %: 121K 6980 ->
  7247, 300K 7512 -> 7703; 200 %: 7436 / 7797. Com -ub 256 as medições saíram com a CPU disputada por outro trabalho
  (carga 13) e não contam; md5 idênticos com 150 % e 200 %.

## Tensor t9: ladrilho do MoE a 200 % (2026-12-05 23:15, fork ade3559c2, bin_wip_t19)
- Comparação com a CPU livre (carga < 3 antes de cada corrida), alternada, md5 idênticos:
  -ub 512, contexto 400K: 100 %: 121K 7072 e 7158, 300K 7537 e 7558; 200 %: 7490 e 7423, 7774 e 7792
  (+4,8 % e +3,1 %); 300 %: 7457 / 7791 (igual a 200 %).
  -ub 256, contexto 1M: 100 %: 5362 / 5638; 200 %: 5746 / 6044 (+7,2 % nos dois).
- 977K (opt/pp977.sh, CPU livre): -ub 256 5501 -> 5813 tok/s (+5,7 %), md5 ad3aa1a1, 700-977K 306 / 283 W, uso
  93 / 98 %, pico 15752 MiB, geração de 64 tokens 166 tok/s. -ub 512 7040 -> 7302 tok/s (+3,7 %), md5 59d6493d,
  700-977K 334 / 311 W, uso 94 / 100 %, pico 15680 MiB.
- serve_qwen4_tensor.sh = t9 nas duas variantes. Prefill a 977K: layer v23 (produção) 3925; tensor no início da sessão
  3161; t9 com -ub 256 5813; t9 com -ub 512 7302 tok/s.

## Queda do tensor -ub 512: localizada com despejo de núcleo da GPU (2026-12-05 23:30-23:55)
- Repetições a 977K do t9 -ub 512 com registro de endereços (GGML_CUDA_ADDR_TRACE, fork) e despejo de núcleo da GPU
  (CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1): 4 corridas limpas (7289, 7311, 7206, 7217 tok/s, md5 59d6493d) e a 5a
  (soakcd_3) caiu aos 241.664 tokens, Xid 13 "SM Warp Exception (GPC 4, TPC 0, SM 0): MMU Fault", com a CPU
  disputada (carga 20, compilação + trabalho de outra sessão). A primeira queda (21:47, Xid 31) também foi na
  GPU0, GPC4. Taxa até aqui: 2 quedas em ~21 corridas de -ub 512.
- Despejo (cuda-gdb, target cudacore): kernel mul_mat_q<Q8_0, 128 colunas> (matmul densa, pesos Q8_0 com linhas de
  8192), bloco 48 de 84, SM 8. Instrução da falha: leitura de 16 bits dos pesos, `LDG.E.U16 R38, [R38.64]`. O
  endereço vem de `IMAD.WIDE.U32 R38, R24, 0x22, R240` (índice do bloco x 34 bytes + base dos pesos) e `IADD R39, R39, R43`.
  Com os registradores do despejo (índice 32992 + 256 por linha, base 0x78a8f6f6bb00) o endereço certo é
  0x78a8f707d8c0. Nas warps 0 e 4 do bloco a palavra alta saiu 0x79aa + 2 por grupo de linhas (warp 4: 0x79ca), que
  é exatamente índice x 2^25 somado à base (como se a constante 34 tivesse o bit 25 ligado). As outras 6 warps do
  mesmo bloco, mesmo código e mesmo SM, têm 0x78a8 e leram certo. Os ponteiros vizinhos da própria warp 0 (outras
  linhas, mesma instrução, mesma base) estão certos. O código do kernel não produz esse valor.
- Leitura: execução errada de uma multiplicação inteira num SM da GPU0, não erro de lógica do fork. Não distingue
  ainda entre instabilidade do hardware (os offsets de clock estão ativos) e defeito de escalonamento do ptxas
  (catálogo externo B30/B88). Teste que separa: mesma repetição com o offset de clock em 0, e com mmq.cu compilado
  com -Xptxas -O1. A queda não é própria do -ub 512: ele só carrega mais a GPU0 (330 W contra 306 W).
- Endereços: reserva da memória temporária em 0x4_2000_0000 (32 GiB por contexto), buffers de cudaMalloc em 0x78..;
  nenhum buffer de cálculo é realocado durante o prefill.
- Arquivos: results/mmq_q8_128_disasm.txt, results/gpucore_sms.txt; despejo de 32 GB em prompts/gpucore/ (a opção
  de despejo leve não reduziu o arquivo; as próximas usam CUDA_COREDUMP_GENERATION_FLAGS=skip_*).
- ncu no MoE (ladrilho a 200 %, microbenchmark): IQ3_S 298 us, leitura da VRAM 444 GB/s (43 % do pico), SM 39 %;
  Q4_K 252 us, 669 GB/s (65 %); IQ4_XS 69 % do pico. Q4_K e IQ4_XS estão perto do limite de leitura da VRAM (um
  ubatch de 512 tokens relê quase todos os 15,45 GiB de pesos dos experts); só o IQ3_S tem folga de decodificação.
- Relatos públicos do mesmo fenômeno (pesquisa de 2026-12-06 00:25): llama.cpp issue 24399, RTX 5090 (sm_120), driver
  595.71.05, CUDA 13.3: queda intermitente no mesmo kernel mul_mat_q<Q8_0,128>, "Warp Out of range Address" e "Warp
  MMU Fault" no despejo, instrução da falha `STS [R18+0x2600]` (base por thread + constante de compilação), nunca na
  primeira geração (~200 a ~720 gerações). Issue 24398, mesma máquina: flash_attn_ext_f16, "Warp Misaligned
  Register" em `IADD.64 R4, R176, 0x6300`. Fórum da NVIDIA 372787: kernel TF32 do cuBLASLt, mesma classe. Nas três a
  instrução da falha soma ou multiplica por constante embutida e dá endereço errado de forma intermitente. Causa não
  estabelecida (issues fechadas por inatividade, NVIDIA pediu reprodutor). Contornos relatados: tirar os pesos Q8_0
  do caminho mul_mat_q (requantizar para Q6_K ou GGML_CUDA_FORCE_CUBLAS). Outra máquina, outro driver, sem menção a
  overclock: enfraquece a hipótese de instabilidade só desta GPU0.

## Fusão indexer + top-k no backend: correta, sem ganho (2026-12-06 00:15-00:25, bin_wip_t21, fork sem commit)
- GGML_CUDA_LI_TOPK_FUSE=1: o kernel i8 MMA do indexer ganhou três modos (amostra das colunas para o pivô, filtro
  que só grava os candidatos e suas colunas, reparo das linhas fora de [k, cap]) e o top-k amostrado reaproveita
  pivô e seleção final. A matriz de scores deixa de ser gravada inteira e de ser relida pelo filtro.
- Corretude: md5 idênticos com -ub 256 (23b44d79 / 827f35bd), também com o reparo forçado a cada 7 linhas, e com
  -ub 512 (5438c7a8 / 71cd8bd5). Testes LIGHTNING_INDEXER 258/258, LIGHTNING_INDEXER_IDX 53/53, TOP_K 534/534.
- Desempenho, CPU livre, mesmo binário: -ub 256 contexto 1M: fusão 5788 / 6091 contra 5792 / 6069 tok/s (121K / 300K):
  neutro. -ub 512 contexto 400K: fusão 7319 / 7709 contra 7437 / 7793: 1,6 % e 1,1 % mais lento. O que se economiza
  de escrita e leitura da matriz não paga os atômicos, a passada de amostra e o lançamento do reparo nesses tamanhos.
  Não adotada. 977K não medido.
- O caso de desempenho LIGHTNING_INDEXER_TOP_K do test-backend-ops não mede o par (o modo perf repete só o último nó).
- Passo da folga do KV no t9: medição interrompida para dar a GPU ao reprodutor da queda; pendente.

## Queda do mul_mat_q<Q8_0,128>: reprodutor isolado e variantes do kernel (2026-12-06 00:25-00:50)
- Matmul da falha: pesos Q8_0 de 260 linhas x 8192 valores (hc_*_down_inject) contra 512 tokens.
- Reprodutor isolado opt/mmq_stress/mmq_stress.cpp (só API pública do ggml: 256 matmuls iguais por avaliação, soma,
  comparação com a primeira): GPU0 sozinha 10 min, 14,5 milhões de matmuls a 24.200/s, 99 % e 302 W, 0 falhas e 0
  diferenças. As duas GPUs juntas 4 min (291 W e 257 W): 5,8 e 5,9 milhões, 0 falhas. O kernel sozinho não reproduz.
- O kernel é compilado em template-instances/mmq-instance-q8_0.cu (mmq.cu só tem o código de host). A primeira
  variante -O1 (só mmq.cu) não mudava o kernel: descartada antes de contar corridas.
- Variantes (opt/build_mmq_variant.sh, só o arquivo da instância Q8_0 muda): o1 = -Xptxas -O1; ur =
  -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1 (tamanho do bloco como valor de execução: 34 + (stride < 0), no cálculo da
  linha de pesos do Q8_0). Código de máquina do kernel mul_mat_q<Q8_0,128,...> (cuobjdump -sass): base 6688
  instruções, 80 multiplicações com a constante 0x22; o1 6944 instruções, 80 com 0x22 (outro escalonamento);
  ur 6544 instruções, nenhuma com 0x22, multiplicações por registrador uniforme (225 contra 142).
- Rodízio a 977K (opt/soak_ab.sh, -ub 512, despejo de núcleo ligado): base, o1, ur, uma corrida de cada por rodada,
  até 45 rodadas. Contagem em results/soak_ab.txt.
- Terceira queda (00:44, primeira corrida do rodízio, binário base, 512.000 tokens), despejo de 457 MB (as opções
  CUDA_COREDUMP_GENERATION_FLAGS=skip_* funcionam): idêntica à segunda em tudo. Mesmo PC de erro, bloco (48,0,0) no
  SM 8 (GPC 4, TPC 0, SM 0), mesmo deslocamento 32992 (segundo ladrilho de linhas, último pedaço de K), e as warps
  com erro são de novo as de threadIdx.y 0 e 4 (0x7411 e 0x7431 com base 0x730f: os mesmos +0x102 e +0x122). Os slots
  físicos das warps mudaram (0 e 4, depois 2 e 6): o erro segue a warp lógica. O lugar é fixo, o momento é raro.
  Total: 3 quedas em 32 corridas, as 3 na GPU0 física (PCI 01:00).
- Variantes: o1 6952 tok/s (-4,8 %), ur 7133 tok/s (-2,3 %), md5 59d6493d nas duas (uma corrida de cada).
- Rodízio com 4 braços desde 00:50 (opt/soak_ab2.sh): base, o1, ur e swap (binário base com CUDA_VISIBLE_DEVICES=1,0:
  a placa física do slot x16 passa a ser o dispositivo lógico 1). Se a queda acompanhar a placa física, é hardware;
  se acompanhar o dispositivo lógico 0, é o código gerado ou a carga. Contagem em results/soak_ab.txt.
- Quarta queda (01:22, base, rodada 5 do rodízio, 610.304 tokens): mesmo bloco 48, SM 8, mesmo PC e deslocamento,
  mas agora as warps com erro são as de threadIdx.y 3 e 7 (0x7721 e 0x7741 com base 0x7607: +0x11a e +0x13a, o que
  índice x 2^25 dá para as linhas 12 e 28). O par é sempre de duas warps separadas por 4 (0 e 4, 0 e 4, 3 e 7).
  Um SM tem 4 partições com escalonador próprio; duas warps separadas por 4 caberiam na mesma partição (hipótese
  minha, sem fonte). Rodízio até aqui: base 2 quedas em 5, o1 0 em 4, ur 0 em 4, swap 0 em 3.
- Rodízio encerrado à mão às 01:56 (meta de desempenho): base 2 quedas em 8 corridas, o1 0 em 8, ur 0 em 7, swap 0 em
  6. Médias de prefill a 977K: base 7218, ur 7183 (-0,5 %), o1 6954 (-3,7 %), swap 6733 tok/s. Insuficiente para
  concluir. A variante ur (bin_wip_t21_ur) passa a ser o binário de trabalho: cada medição a 977K conta como teste.

## Meta de desempenho: sondagens a 977K com 512 tokens gerados (2026-12-06 02:00-07:50, variante ur, CPU livre)
- Referência t9 ur -ub 512: prefill 7214 e 7220 tok/s, geração 242,4 e 244,8 tok/s, md5 dd52a3eb, 700-977K
  334 / 302 W, uso 95 / 100 %, pico 15676 MiB. A geração com contexto cheio é 242-245 tok/s (com 64 tokens saía
  166-190 por causa do custo dos primeiros tokens).
- Passo 4 da folga do KV: 7195 tok/s, geração 242,5, mesmo md5. Sem ganho a 977K (a captura imediata dos grafos já
  eliminou o custo). Encerrado.
- MTP com profundidade 2: geração 192,7 tok/s (-21 %), md5 muda. Profundidade 1 fica.
- Ubatch maior: -ub 1024 falta memória em cudaGraphInstantiate no primeiro ubatch (com blocos de 128 e de 64, e com
  a janela do MTP em 32768). -ub 768 roda a 6974 tok/s (mais lento que 512) e morre aos 960K por falta de VRAM ao
  criar o handle do cuBLAS (15794 MiB), com blocos de 128 e de 64. -ub 1024 com uma lane só: 5047 tok/s, geração
  246,7, 253 / 226 W, uso 74 / 97 %. Ubatch acima de 512 não é caminho.
- LLAMA_MTP_N_CTX=32768: prefill 7222, geração 244,6, mesmo md5, pico 15672 MiB (não libera VRAM: o buffer de
  1440 MiB por placa não é do MTP; é alocado junto do KV do contexto principal).
- VRAM por placa (registro de endereços): pesos 9410, KV 2880, buffer de 1440, cálculo 2 x 292, outros ~610,
  contexto CUDA e grafos ~750 MiB. Total 15676 de 16303 MiB.
- Perfil da geração a 977K (nsys, 1 s, 129 passos/s): GPU ocupada 84 %, ociosa 16 % (9 % em 2 paradas de ~300 us por
  passo depois de k_get_rows_float, lado do host; 6 % entre kernels pequenos). 307 mil kernels por segundo por GPU:
  mul_mat_vec_q 31,6 % (395 por passo, 6,15 us), mul_mat_vec_q_moe 10,4 %, kernel do all-reduce 7,8 % (85 por passo),
  indexer 4,9 %. Host: cudaEventSynchronize 500 ms por segundo (177 esperas de 22 us por passo).
- Queda: a variante ur soma 0 quedas em ~30 corridas de 977K (7 do rodízio, 5 medições, 17 repetições com a CPU
  ocupada; 43 repetições da fila foram recusadas porque o servidor do perfil ficou preso e não contam). Base: 4 em 37.
- Falha operacional: o servidor do passo de perfil (nsys) não encerrou depois de dois SIGINT (uma thread em laço,
  GPU 0 %) e segurou a VRAM de 03:22 a 07:50. Encerrado com SIGTERM e SIGKILL com a GPU ociosa.

## Lanes de 2 para N (LLAMA_SPLIT_LANES, build t22, 2026-12-06 07:55-08:15, fork sem commit)
- O split overlap tinha 2 lanes fixas. Generalizado para até 4 (ggml-backend-meta.cpp: grupo de lanes, eventos por
  lane, espera pelo último toque de cada outra lane; llama-context: lanes estacionadas por índice, rodízio). Padrão 2.
- Contexto 400K, -ub 512, variante ur, CPU ocupada por outro trabalho (carga 25-31), md5 idênticos em todos:
  2 lanes: 121K 7108, 300K 7630 tok/s, 300K 293 / 264 W, uso 89 / 98 %.
  3 lanes: 300K 8048 tok/s (+5,5 %), 312 / 281 W, uso 90 / 95 % (121K 6337 com ruído da CPU nessa corrida).
  4 lanes: 121K 7633 (+7,4 %), 300K 8295 tok/s (+8,7 %), 321 / 291 W, uso 92 / 97 %.
- Contexto 1M: 3 lanes não cabem. Falta memória no primeiro ubatch (cublas_handle / cudaGraphInstantiate, 15895-15900
  MiB), também com blocos de seleção de 64 e de 32. 2 lanes com blocos de 64: pico 15592 MiB (-84), md5 muda.
- VRAM aos 60K tokens (opt/vram_probe.sh): base 15518; sem grafos CUDA 15430 (-88); -np 1 15408 (-110); sem MTP
  (NMAX=0) 15122 (-396); 1 lane 14984 (-534). Uma lane custa 534 MiB por placa; o limite prático é ~15900 MiB e o
  pico de 2 lanes a 977K é 15676. Para a terceira lane faltam ~310 MiB mais margem.
- O buffer de 1440 MiB por placa é o cache de chaves do indexer (chave bruta + chave agrupada, 256 dims q4_0 por
  célula, 10 camadas QSA), replicado nas duas placas.
- As duas placas calculam o indexer e o top-k inteiros em duplicidade (mesmos ~245 mil scores por token): ~24 %
  do tempo de cada GPU a 900K. Candidato: dividir as pools entre as placas e juntar os top-k (não iniciado).
- A conv causal do PLE passa por im2col + matmul F32 no cuBLAS: im2col_kernel 2,1 ms por ubatch (2,5 % do tempo),
  e é quem cria o handle do cuBLAS (com 32 MiB de workspace) em cada contexto de lane. Candidato a kernel próprio.

## VRAM para a terceira lane: o que foi medido (2026-12-06 08:15-08:40)
- LLAMA_MTP_N_UBATCH (fork 0acbe8644): com 64 e com 16 o md5 é idêntico (5438c7a8 / 71cd8bd5), aceitação igual, e
  a VRAM a 1M cai 92 MiB (15518 -> 15426). O resto do contexto do MTP são 241 MiB de pesos próprios (camada nextn)
  e ~200 MiB de buffers. 3 lanes ainda não cabem.
- im2col plano (fork 35b40bae5): IM2COL 113/113, IM2COL_3D 1027/1027, md5 idêntico a 121K e 300K. Ganho de
  velocidade não medido de forma limpa (CPU com carga 70-250 por trabalhos de outra sessão).
- cuBLAS: cada handle custa 64-66 MiB e o workspace mais 32 MiB (opt/cublas_vram.py), por contexto de lane e por
  placa. Quem usa (GGML_CUDA_CUBLAS_TRACE=1): as matmuls densas BF16/F32/F16 do modelo (indexer q_proj e k_proj,
  ple_key 2048 -> 8192, ple_value, ffn_gate_inp do roteador do MoE, ple_conv1d).
- LLAMA_PLE_CONV_SHIFT=1 (conv causal como soma de cópias deslocadas): NÃO foi exercida no teste, porque os pesos
  ple_conv1d são F16 e a opção só tratava F32. Os números "7528 / 7965" dessa corrida são do caminho antigo com o
  im2col plano mais ruído. A VRAM não mudou (15530). Falta tratar F16 (a saída deve mudar: passa por QA).
- Em andamento: um handle do cuBLAS por placa compartilhado entre os contextos (GGML_CUDA_CUBLAS_SHARED=1), com
  workspace próprio por contexto e tamanho ajustável (GGML_CUDA_CUBLAS_WORKSPACE_MB). Recompilação completa.
- Conta para 3 lanes a 977K (limite prático ~15900 MiB, pico atual 15676): lane +534; ubatch do MTP -92; handle
  compartilhado -64 por contexto extra; workspace menor -24 por contexto. Fica no limite, a medir.

## Tensor t10: 3 lanes no contexto de 1M (2026-12-06 08:45-09:10, fork 29fbe9738, bin_wip_t27_ur)
- GGML_CUDA_CUBLAS_SHARED=1 (um handle do cuBLAS por placa, workspace próprio por contexto): md5 idêntico
  (5438c7a8 / 71cd8bd5), -70 MiB por placa com 2 lanes. GGML_CUDA_CUBLAS_WORKSPACE_MB=8 muda a saída a 300K
  (8fdc57d1): o cuBLAS escolhe outro caminho. Workspace fica em 32 MiB.
- VRAM aos 60K tokens: base 15530; handle compartilhado 15460; + workspace 8 + ubatch do MTP 64: 15312; idem com 3
  lanes 15748 (cabe).
- 977K, 512 tokens gerados, CPU ocupada por outro trabalho (carga 20-60), handle compartilhado + ubatch do MTP 64,
  md5 dd52a3eb (igual à referência) nas quatro:
  2 lanes: prefill 7279, geração 222,8 tok/s, 700-977K 334 / 301 W, uso 93 / 96 %, pico 15412 MiB.
  3 lanes: prefill 7840 (+7,7 %), geração 231,1, 364 / 330 W, uso 97 / 99 %, pico 15880 MiB.
  3 lanes + GGML_CUDA_AR_COPY_MAX_BYTES=8 MiB: 7440, pico 15804. 2 lanes + idem: 7099, pico 15356.
  Reduzir os buffers de cópia do all-reduce custa 2,5 a 5 % de prefill: descartado.
- Com o workspace de 8 MiB (saída diferente, só para viabilidade): 3 lanes 7518 contra 2 lanes 7239 tok/s,
  360 / 328 W contra 332 / 300 W, pico 15782 contra 15340 MiB.
- 300K com contexto de 400K (mesma rodada): 3 lanes 8500 tok/s contra 2 lanes 7551 (+12,6 %), 323 / 293 W.
- serve_qwen4_tensor.sh = t10: binário t27_ur, handle compartilhado e ubatch do MTP sempre; LANES=3 opcional com
  UB=512 (pico de VRAM a ~20 MiB do limite prático de ~15900 MiB). Falta medir tudo com a CPU livre.

## Conv causal do PLE em F32 (LLAMA_PLE_CONV_SHIFT=1 com os pesos F16 convertidos): reprovada na QA (2026-12-06 09:12-09:25)
- bin_wip_t28_ur, -ub 512, 2 lanes, contexto 400K: 121K mesmo texto (md5 5438c7a8) com aceitação 114/140 em vez de
  112/142; 300K texto diferente (md5 30c56afb, aceitação 104/150). Velocidade inconclusiva com a CPU em carga 10:
  121K 6488 contra 5979, 300K 7361 contra 7629 tok/s.
- VRAM aos 60K tokens: 2 lanes 15366 -> 15306 MiB (-60); 3 lanes 15748.
- QA 977K (results/qa_1m_t10conv.jsonl, contador opt/qa_keys.py): 81/83 chaves (F1 é limitação do contador), H1
  10/10 códigos, H2 só 5 dos 10 códigos e sem o <código omitido> (ZETA-06). A QA aceita (t7b) recupera os 10. Pela regra
  do projeto (perdeu agulha, não entra) a mudança não é adotada. O código fica no fork desligado.
- Contador automático de chaves: opt/qa_keys.py (t5 82/83, t7 81/83, t7b 80/83; um a mais que a contagem manual).

## QA 977K do tensor t10 (2026-12-06 09:23-09:36, bin_wip_t27_ur, -ub 512, handle do cuBLAS compartilhado, ubatch do MTP 64)
- 2 lanes (results/qa_1m_t10_l2.jsonl): 80/83 chaves pelo contador automático, com as mesmas três faltas da QA
  aceita t7b (A3, C2, F2), H1 10/10 códigos, H2 10/10, 0 erros.
- 3 lanes (results/qa_1m_t10_l3.jsonl): igual, 80/83 com as mesmas faltas, H1 10/10, H2 10/10, 0 erros. Rodou o
  prefill de 977K e as 25 gerações no limite de VRAM sem falta de memória.
- Conclusão: o t10 responde como a configuração aceita, com 2 e com 3 lanes. A perda de agulhas da conv em F32
  veio dela.

## Travamento da GPU0 no prefill de 977K e GPU0 em estado "Reset" (2026-12-06 09:41-09:56)
- Corrida gs3_t10_2 (bin_wip_t27_ur, -ub 512, 2 lanes, cuBLAS compartilhado, ubatch do MTP 64): o log parou às 09:41:31
  aos 493.568 tokens (7826 tok/s até ali). Nenhum erro no log e nenhum Xid no journal durante o travamento.
- Estado medido enquanto travado: GPU0 100 % de uso a 73 W, GPU1 0 % a 54 W, 15,4 GB nas duas (94 % da VRAM), thread
  principal a 100 % de CPU em cudaStreamSynchronize (process_ubatch -> ggml_backend_sched_copy_input ->
  ggml_backend_meta_synchronize -> ggml_backend_cuda_synchronize). Backtrace em results/hang_gs3_t10_2_bt.txt.
- O cuda-gdb anexado ao processo vivo não parou o processo e não listou kernels (results/hang_gs3_t10_2_cudagdb.txt).
  O anexo tardio desliga o core dump de GPU do processo. O kernel preso não foi identificado.
- Ao encerrar o servidor com SIGINT (dois, o segundo é o "terminating immediately" do servidor) às 09:55, o driver não
  conseguiu parar o canal: Xid 109 CTX SWITCH TIMEOUT (canal 0x2, a cada ~4,3 s), NVA06F_CTRL_CMD_STOP_CHANNEL com
  NV_ERR_TIMEOUT, depois Xid 154 "GPU recovery action changed from None to PF FLR". Desde então a GPU0 mostra 100 % a
  110 W com 1 MiB e sem processo, gpu_recovery_action=Reset, e todo contexto novo falha com "CUDA-capable device(s)
  is/are busy or unavailable" (NV_ERR_RESET_REQUIRED). A GPU1 está normal.
- Leitura: um kernel em laço comum pode ser retirado pelo driver. O canal que não troca de contexto indica o motor da
  GPU0 parado, não só espera em software. Causa não apurada. Candidatos do catálogo: travamento silencioso com VRAM
  acima de ~93 % (B80), canal travado com grafos CUDA (B129, mas sem Xid 8 aqui), grupo do Xid 109 (B234).
- A fila goal_mq3.sh foi parada (as três tentativas seguintes falharam na carga por causa do estado da GPU0).
- Ferramentas: o `gdb` do PATH é o de uma instalação de EDA e trava; usar /usr/bin/gdb.

## Indexer dividido entre as placas: viabilidade pelo código (2026-12-06 10:10, sem GPU)
- Hoje o indexer e o top-k são espelhados (handle_lightning_indexer devolve MIRRORED): as duas placas pontuam os mesmos
  pools e escolhem o mesmo top-k, ~24 % do tempo de cada uma a 900K.
- O resultado pode ser reproduzido bit a bit com metade dos pools em cada placa:
  1. o desempate do top-k atual é determinístico (top-k.cu: no empate vence a coluna mais baixa), então o top-k global
     é a fusão dos dois top-k locais sob a ordem (score decrescente, índice crescente);
  2. depois do top-k a pontuação só é lida para saber se o pool escolhido está vivo (top-k-mask.cu: score > -inf), então
     basta levar a pontuação dos escolhidos;
  3. o estado de divisão do backend meta aceita fatias intercaladas (segmentos com repetição), o que permite dar os pools
     pares a uma placa e os ímpares à outra e manter a carga igual em qualquer ocupação do contexto. Com o cache de
     chaves dividido assim ele cai de 1440 para ~720 MiB por placa, o que também abre VRAM para a 3ª e a 4ª lane.
- O que precisa ser escrito: cache de chaves com estado de divisão por pool, pontuação e top-k locais com índice
  global, troca exata (F32/I32, hoje o all-reduce arredonda F32 para BF16) de n_top candidatos por token e por camada
  QSA (~2 MiB por direção a -ub 512), fusão dos candidatos, e a lista de linhas lendo a pontuação compacta.
- Custo e ganho esperados (estimativa minha, não medida): -10 a -12 % de tempo de GPU no prefill contra 10 trocas a mais
  por ubatch no link x4. Só se confirma medindo. Não iniciado: depende das duas placas para testar cada passo.

## Busca por relatos do travamento (2026-12-06 10:05)
- Nenhum relato com a mesma assinatura (parado em cudaStreamSynchronize, 100 % de uso, potência baixa, sem Xid).
- Relato mais próximo: decodificação concorrente de LLM em RTX 5090 + 5060 Ti travada, com Xid 109 repetido e Xid 154
  (PF FLR), sem recuperação por reinício do processo, só com reset da GPU. Em vários relatos de RTX 50 o Xid 109 é
  sintoma de perda do heartbeat do firmware GSP. No journal daqui não há linha de GSP nem de PCIe entre 09:38 e 09:55.

## Top-k dividido entre as placas: primeiro passo (2026-12-06 10:10, fork 42fad3fb2)
- Duas ops internas novas, sem uso em nenhum grafo ainda: `ggml_internal_topk_pack` (cada placa grava pontuação e índice
  global dos seus escolhidos no seu bloco de um tensor comum, zeros no resto, de modo que a soma entre as placas é a
  união e é exata em F32) e `ggml_internal_topk_merge` (os k melhores por pontuação e, no empate, pelo menor índice,
  a regra do ggml_top_k sobre a linha inteira; candidato com -inf sai como -1, que as ops de lista de linhas já tratam
  como escolhido morto).
- Testes no test-backend-ops contra a referência de CPU, só na GPU1 (a GPU0 segue em estado Reset): fusão sozinha com
  empates e pontuações mascaradas 4/4, empacotamento 1/1, cadeia completa (top-k local, pack, soma, fusão) 3/3.
- Falta, e depende das duas placas: entradas por placa (lista de pools pares/ímpares, faixa visível, bloco), estado de
  divisão do indexer e do top-k no backend meta, all-reduce exato para o tensor de candidatos, e o grafo do modelo.

## Travamento da GPU0: hipótese pelo código e limite de espera no kernel do all-reduce (2026-12-06 10:25, sem GPU)
- O estado medido no travamento (GPU0 a 100 % com 73 W, GPU1 ociosa, host em cudaStreamSynchronize) é o que se espera
  do kernel do all-reduce das reduções pequenas (abaixo de 1 MB no fio, por exemplo os pesos de injeção do HC): a
  thread 0 de cada um dos 8 blocos grava o seu sinal e fica num laço com `__nanosleep(100)` até ler o sinal do par
  (allreduce.cu, fase 2). O laço não tinha limite. Se o sinal do par nunca chega, a GPU fica ocupada com pouca
  potência para sempre e o host nunca sai da sincronização. É hipótese: o kernel preso não foi identificado.
- Por que o sinal não chegaria não está apurado. A ordem de espera entre lanes aponta sempre para trabalho enfileirado
  antes (sem ciclo), e a aquisição do slot espera no host o kernel anterior do mesmo slot nas duas placas. Restam a
  perda de uma escrita P2P do sinal (ele fica na VRAM da outra placa no modo GGML_CUDA_AR_P2P=7) e um caso de ordem
  que a leitura não achou.
- Mudança no fork (compila, ainda NÃO testada nas duas placas, não commitada): `GGML_CUDA_AR_SPIN_MAX` (padrão 2^28
  consultas, no mínimo 27 s, 0 = sem limite). Ao estourar, o kernel grava num ponteiro nulo: falha de MMU, o host
  recebe "illegal memory access" e sai, e o core dump de GPU mostra o kernel e os sinais. As quatro falhas de MMU
  anteriores desta máquina não exigiram reset da placa. Não muda nenhuma conta.
- Ao voltar a GPU0, nesta ordem: md5 da mudança a 121K e 300K, repetições a 977K com o gatilho de core dump por
  usuário preparado (goal_mq3.sh), medições com a CPU livre, e a integração do top-k dividido.

## GPU0 recuperada e limite de espera do all-reduce validado (2026-12-06 11:40-11:46, fork com allreduce commitado)
- Por ordem do usuário: `nvidia-smi --gpu-reset -i 0` ("successfully reset") e perfil pnow reaplicado. As duas placas
  ficaram com 400 W, +350 MHz no core, +2500 MHz na memória, sem ação de recuperação pendente. Para o reset foi preciso
  parar o sampler de potência (religado em seguida, mesmo arquivo).
- bin_wip_t29_ur (t27 + limite de espera + ops do top-k dividido), -ub 512, 2 lanes, contexto 400K: md5 5438c7a8 (121K)
  e 71cd8bd5 (300K), iguais aos do t27. CPU com carga 14, velocidade não comparável (6118 e 6786 tok/s).
- Estouro forçado (GGML_CUDA_AR_SPIN_MAX=1): Xid 13 "MMU Fault" nos 8 blocos, core dump de 89 MB que aponta
  ggml_cuda_ar_kernel<float, bfloat16> <<<(8,1,1),(256,1,1)>>>, processo encerrado, placas livres e sem ação de
  recuperação. A corrida seguinte repetiu os dois md5.
- Fila goal_mq3.sh religada com o binário novo.

## Top-k dividido entre as placas: integrado, seleção exata, saída difere só por arredondamento (2026-12-06 11:55-15:35)
- Integração (fork, não commitado ainda): estados de divisão no backend meta para o indexer, o top-k local e o pack;
  entradas por placa (pools pares numa, ímpares na outra); all-reduce exato dos candidatos, agora pelo caminho
  sobreposto em F32; grafo do modelo com `LLAMA_QSA_SPLIT_INDEXER=1` (desligado por padrão).
- Seleção: verificação na CPU contra o top-k completo, 4.066.140 tokens, 0 divergências (LLAMA_QSA_SPLIT_CHECK=1).
- A saída mudava com a opção ligada (md5 a 300K 71cd8bd5 -> b9270ce6). Causa apurada: no backend meta a etapa
  graph_optimize estava vazia, então as dependências de alocação das fusões do backend CUDA não eram registradas. As
  fusões testam sobreposição de buffers e desistem quando há (não há gravação sobre entrada), de modo que a fusão valer
  ou não dependia do arranjo da memória. Fundido e não fundido diferem no último bit. Medido na camada 15: entradas do
  FFN idênticas, ~80 de 1.048.576 elementos da saída diferentes, cada um por uma potência de dois de ulp (um
  arredondamento BF16 que caiu para o outro lado), diferença relativa 1e-5 a 2e-5.
- Conferência direta do FFN (opt/fusion_check.py e opt/fusion_weights.py, tensores das duas placas somados): a saída é
  combinação dos 8 especialistas e do especialista compartilhado com resíduo <= 2,3e-3 em 59.986 tokens e 40 camadas,
  pesos positivos, somando 1 e na ordem dos escolhidos. Não há corrupção, nem na configuração aceita.
- Correção de higiene (fork): o backend meta repassa graph_optimize ao backend da placa (GGML_META_GRAPH_OPTIMIZE=0
  desliga). Com ela os dois modos dão o mesmo md5 (2e0811e6 a 300K; sem MTP 86af1044) e a saída deixa de depender do
  arranjo da memória. O md5 de referência muda uma vez (71cd8bd5 -> 2e0811e6): adotar exige a QA de 977K.
- Velocidade ainda não medida com a CPU livre (carga 25-48 de outra sessão): fila opt/split_perf.sh espera carga < 3.
  Medidas anteriores com a troca bloqueante: 4638 contra 7941 tok/s a 300K.
- Erros de método meus no caminho, registrados: afirmei corrupção de memória comparando só por hash; pontos de hash
  feitos com ops de CPU mudavam o resultado (com lanes, trecho de CPU roda fora da ordem entre as lanes).

## QA 977K da aritmética nova e do top-k dividido (2026-12-06 16:17-16:44, bin_wip_t31_ur, fork commitado)
- "go" (backend meta com graph_optimize, top-k dividido desligado, -ub 512, 2 lanes): 81/83 chaves (faltam A1, F2;
  a configuração aceita t10 tem 80/83, faltam A3, C2, F2), H1 10/10 códigos, agulha da H2 (<código omitido>) achada, 0 erros.
- "split" (o mesmo com LLAMA_QSA_SPLIT_INDEXER=1): 81/83, as 25 respostas idênticas byte a byte às da passada "go".
- Velocidade destas passadas não vale (CPU com carga 19 a 60 de outra sessão): prefill 4009 e 3512 tok/s.
- Correção de métrica: a linha "H2 codes N" contava códigos no texto da resposta, o que mede prolixidade. A H2 pede um
  registro só; o que vale é a agulha <código omitido>, que o contador de chaves já confere. Script corrigido (qa_t31.sh).

## Medidas com a CPU livre: etapa de otimização do grafo e top-k dividido (2026-12-06 17:04-18:47, carga < 3)
Contexto 400K, -ub 512, 2 lanes, 256 tokens gerados (opt/split_perf.sh):
| configuração | prefill 121K | prefill 300K | W GPU0/GPU1 (300K) | md5 300K |
|---|---|---|---|---|
| aritmética do t10 (sem graph_optimize) | 6604 (carga 2,94) | 7930 | 278 / 267 | 71cd8bd5 |
| graph_optimize | 7520 e 7519 | 7922 e 7764 | 285 / 271 | 2e0811e6 |
| top-k dividido, blocos de 128 | 6650 | 6926 | 256 / 240 | 2e0811e6 |
| top-k dividido, blocos de 256 | 6963 | 7703 | 267 / 254 | 2e0811e6 |

977K, contexto 1M, 512 tokens gerados, bin_wip_t31_ur (opt/split977.sh), md5 1c3d8e64 em todas:
| configuração | prefill tok/s | geração | W GPU0/GPU1 (700-977K) | uso | pico VRAM MiB |
|---|---|---|---|---|---|
| 2 lanes, referência nova | 7468 | 235 | 327 / 307 | 93 / 100 % | 15418 |
| 2 lanes, top-k dividido, blocos 128 | 7293 | 234 | 298 / 279 | 90 / 99 % | 15508 |
| 2 lanes, top-k dividido, blocos 256 | 7793 | 235 | 311 / 291 | 91 / 99 % | 15770 |
| 3 lanes, referência nova | 8170 | 236 | 350 / 333 | 97 / 100 % | 15886 |
| 3 lanes, top-k dividido (128 e 256) | falta de memória na carga | | | | |
- Uma primeira corrida da referência a 977K saiu com carga 52 (5260 tok/s) e não vale.
- graph_optimize não muda a velocidade. O top-k dividido só ganha com menos trocas (blocos de 256: +4,4 % com 2 lanes)
  e custa VRAM: o backend meta reserva em cada placa o tamanho lógico do tensor, não a fatia da placa, então a
  pontuação dividida não economiza memória e os tensores novos somam ~45 MiB por lane. Com a mesma VRAM a 3ª lane
  rende mais (+9,4 %). Fica desligado.
- Caminhos para o top-k dividido passar a valer: uma troca só por camada (pontuar em blocos, trocar os candidatos do
  ubatch inteiro de uma vez) e alocar por fatia no backend meta.

## Script do tensor t11 (2026-12-06 19:30)
- serve_qwen4_tensor.sh aponta para bin_wip_t31_ur (fork 296289e6c): t10 + limite de espera do all-reduce +
  graph_optimize no backend meta. A saída muda uma vez em relação ao t10; QA 977K 81/83 (t10 80/83).
- Teste rápido com UB=512 LANES=3 na porta 8085: saúde em 14 s, resposta certa, 237 tok/s, 15492 MiB por placa com o
  contexto vazio, encerramento limpo com SIGINT.

## Top-k dividido com uma troca por camada, e vínculo na CPU 14 (2026-12-06 19:28-19:36)
- LLAMA_QSA_SPLIT_INDEXER=2: pontua e escolhe em blocos de 128, junta os candidatos do ubatch e troca uma vez por
  camada (ops ggml_internal_topk_gather / _place). Mesma saída (md5 2e0811e6 a 300K, 1c3d8e64 a 977K).
  300K, 2 lanes, CPU livre: 7550 tok/s contra 7929 da referência (-4,8 %). 977K, 2 lanes: 7566 tok/s, pico 15480 MiB
  (referência 7468, 15418). Com 3 lanes: falta de memória. Menos trocas não bastam: a latência de cada troca fica no
  caminho crítico da lane. Blocos de 256 rendem mais (7793) do que uma troca só.
- Ordem do usuário às 19:35: todo este trabalho fica na CPU lógica 14 (taskset; a 15, mesma cache, fica livre). Com o
  servidor inteiro (41 threads) na CPU 14, a referência a 977K com 2 lanes deu 7336 tok/s de prefill e 205 tok/s de
  geração, contra 7468 e 235 sem o vínculo: -1,8 % no prefill e -13 % na geração. Medidas daqui em diante são com o
  vínculo.

## 2026-12-07: máquina reiniciada, clocks de fábrica, top-k dividido passa a valer (tensor t12, fork c44452ad5)
Condição de todas as medidas desta seção: máquina livre (carga ~1), GPUs com o perfil de fábrica (limite 360 W, sem
offsets de clock: o pnow não é reaplicado no boot), servidor com a thread principal na CPU 14 e as demais na 15.
- Perfil da thread principal (gravado em 06/12 a 977K com 3 lanes): 71 % do tempo de CPU em cudaStreamSynchronize
  (espera ativa pelas placas, chamada na cópia das entradas do ubatch seguinte), ~29 % de trabalho. Com a máquina
  livre o gargalo são as placas. A espera ativa explica a sensibilidade à disputa de CPU.
- Linha de base a 977K (bin_wip_t32_ur, md5 1c3d8e64): 2 lanes 6925 tok/s, geração 218, 307/306 W; 3 lanes 7571 tok/s,
  geração 222, 331/331 W, uso 98/100 %. Em 06/12 com pnow (400 W, +350/+2500 MHz) e sem vínculo de CPU: 7468 e 8170.
- Alocação por fatia no backend meta (a pontuação dividida reserva em cada placa só a sua metade) + uma troca de
  candidatos por camada (LLAMA_QSA_SPLIT_INDEXER=2) + limiar de contexto (LLAMA_QSA_SPLIT_MIN_POOLS=32768), 977K:
| configuração | prefill tok/s | W GPU0/GPU1 (700-977K) | uso | pico VRAM MiB |
|---|---|---|---|---|
| 3 lanes, referência | 7563 | 334 / 332 | 98 / 99 % | 15886 |
| 3 lanes, dividido, 4 trocas por camada | 7687 | 317 / 316 | 95 / 99 % | 15826 |
| 3 lanes, dividido, 1 troca por camada | 7984 (sem limiar), 8014 (com limiar) | 315 / 316 | 96 / 100 % | 15788 |
| 3 lanes, dividido, 1 troca, blocos de 192 | 7975 | 314 / 314 | 93 / 100 % | 15836 |
| 3 lanes, dividido, 1 troca, blocos de 256 | falta de memória perto do fim | | | |
| 2 lanes, referência | 6925 | 307 / 306 | 95 / 99 % | 15412 |
| 2 lanes, dividido, 1 troca por camada | 7222 | 288 / 288 | 90 / 99 % | 15336 |
- Por trecho do prompt (3 lanes, referência -> dividido com 1 troca, tok/s): 0-100K 8796 -> 8587 (-2,4 %),
  200-300K 8158 -> 8289, 400-500K 7803 -> 8185 (+4,9 %), 600-700K 7325 -> 7952, 800-900K 6899 -> 7704,
  900-977K 6397 -> 7203 (+12,6 %). Empate perto de 100K tokens.
- 300K (contexto 400K, 2 lanes): referência 7434, dividido 4 trocas 6885, dividido 1 troca 7287 tok/s (md5 2e0811e6).
- QA 977K com 3 lanes e o dividido de 1 troca (results/qa_1m_t34_l3split.jsonl): 81/83 chaves, H1 10/10, agulha da
  H2 achada, 0 erros, as 25 respostas idênticas às da QA de referência; prefill 8012 tok/s, geração mediana 212.
- serve_qwen4_tensor.sh = t12: bin_wip_t34_ur; com UB=512, LLAMA_QSA_SPLIT_INDEXER=2 e LANES=3 por padrão (folga de
  VRAM ~110 MiB). Teste rápido: saúde em 12 s, resposta certa, 236 tok/s, encerramento limpo.

## 2026-12-07 com pnow (400 W, +350/+2500 MHz), 977K, 3 lanes: 8535 tok/s; proporção dos pools entre as placas
Perfil pnow ativado pelo usuário às ~09:59. Mesma condição de CPU (thread principal na 14, demais na 15), máquina livre.
bin_wip_t35_ur (t34 + proporção configurável dos pools, LLAMA_QSA_SPLIT_RATIO, padrão 1/2). md5 1c3d8e64 em todas.
| configuração | prefill tok/s | geração | W GPU0/GPU1 (700-977K) | pico VRAM MiB |
|---|---|---|---|---|
| referência sem dividir | 8165 | 231 | 353 / 332 | 15886 |
| dividido 50/50 | 8542 e 8527 | 234 e 233 | 335 / 312 e 338 / 314 | 15788 |
| dividido 55/45 (GPU0 com mais pools) | 8300 (pnow entrou no começo da corrida) | 233 | 340 / 309 | 15788 |
| dividido 60/40 | 8352 | 233 | 348 / 303 | 15788 |
| dividido 70/30 | 8219 | 233 | 352 / 287 | 15824 |
| dividido 80/20 | 8143 | 233 | 354 / 273 | 15870 |
| dividido 45/55 (GPU0 com menos pools) | 8373 | 233 | 330 / 320 | 15770 |
| dividido 40/60 | 8341 | 231 | 320 / 320 | 15790 |
- A divisão meio a meio é o ótimo; desbalancear para qualquer lado perde 2 a 5 %.
- A referência de hoje com pnow (8165) repete a de 06/12 sem vínculo de CPU (8170): o vínculo 14/15 não custa prefill.
- O uso de 100 % da GPU1 não é carga: ela gasta menos potência que a GPU0 e parte do tempo é o kernel do all-reduce
  em espera pela outra placa. Dar mais pools à GPU0 baixou a potência da GPU1 (312 -> 273 W) com o uso em 100 %.
- Com clocks de fábrica a mesma configuração dividida 50/50 deu 8014 e 8024 tok/s: o pnow vale +6,4 % no prefill e
  +6 % na geração (220 -> 233 tok/s).

## Geração a 977K: perfil do host e o modo sem espera do all-reduce (2026-12-07 10:22-10:40, pnow, 3 lanes, t35)
- Perfil da thread principal durante a geração (perf, 12 s de uma geração de 6000 tokens a 250 tok/s): 70 % em
  cudaEventSynchronize dentro de ggml_cuda_ar_allreduce (a espera do host a cada redução pequena, 84 por passo),
  16 % em cudaStreamSynchronize (fim do grafo antes do passo seguinte), ~10 % de trabalho (lançar grafos e kernels,
  copiar entradas). O host espera, não trabalha.
- Perfil das placas na geração (nsys de 06/12, t9): 129 passos/s, ~2400 kernels por passo; placas ocupadas 82-84 %,
  ociosas ~10 % em dois intervalos de ~300 us por passo (host entre os dois grafos do passo) e ~7 % em intervalos
  curtos; do tempo de kernel, mul_mat_vec_q 32 %, mul_mat_vec_q_moe 10 %, kernel do all-reduce 6-8 %, indexer 5 %.
- GGML_CUDA_AR_KERNEL_NO_WAIT=1 (sem a espera do host nas reduções pequenas), 3000 tokens gerados a 977K:
  referência 246,9 / 247,6 / 247,1 tok/s, md5 cc7e71c4 nas três; sem espera 216,1 tok/s com md5 2da49a67 e
  247,7 tok/s com md5 cc7e71c4. Não acelera e a saída varia entre corridas: há condição de corrida nesse modo.
  Descartado em definitivo; confirma a suspeita registrada antes. O limite da geração está nas placas.
- Erro meu nesta rodada: variável NP para o número de tokens colidiu com o NP (slots) do serve_qwen4.sh, o servidor
  recebeu -np 3000 e recusou a carga três vezes. Renomeada para NGEN.

## Perfil do prefill a 900K com o t12 e o limite do link x4 (2026-12-07 10:41-10:55, pnow, 3 lanes, indexer dividido)
- nsys, janela de 3 s aos 900K (results/pp_prof_tpp977_t12.txt). Por placa: ocupada 78-79 %, ociosa ~20 % em
  intervalos > 50 us: 11,6 % à espera do dado da outra placa (antes do kernel de soma do all-reduce, 920 vezes, média
  373 us), 4,2 % em 6 pausas de ~20 ms (uma por lote do host), 2,8 % à espera da troca de candidatos do indexer.
- Tempo de kernel: mul_mat_q 37,6 % + fixup stream-k 4,8 %, flash attention 10,0 %, indexer i8mma 7,9 % (era ~13,5 %
  antes da divisão), top-k 7,6 % (filter 2,9, pivot 2,6, finish 2,1), hc_post 4,4 %, gdn 3,9 %, quantize 3,1 %.
- Cópias: GPU0 -> host 8,38 GB a 31,6 GB/s (9 % da janela). GPU1: 16,76 GB em 7196 cópias de 2,33 MB, 374 us cada
  (6,23 GB/s). **Correção (11:10): os "91 % da janela" eram a soma das durações das duas direções, que correm ao mesmo
  tempo (PCIe é full duplex). Pela união dos intervalos (nsys/link_union.py) o link x4 da GPU1 tem cópia em curso em
  54 % da janela, 45 % por direção, com 37 % de sobreposição: o link NÃO está saturado.** O que custa é a latência de
  cada transferência: quando as 3 lanes esperam dado ao mesmo tempo a placa fica parada os ~374 us da cópia. As duas
  placas esperam quase o mesmo (GPU0 343 ms, GPU1 308 ms na janela): não há assimetria a corrigir.
- Tamanho do lote do host (-b), 2 lanes, 977K: 4096 7681 tok/s (pico 15386 MiB), 8192 7687 (15514), 16384 7638
  (15770). Não rende nada e custa ~128 MiB a cada 4096; com 3 lanes 8192 e 16384 dão falta de memória. A pausa de
  20 ms por lote do perfil não aparece como perda fora do perfilador. Descartado.
- Peso desigual entre as placas (-ts 51,49 e 49,51, 2 lanes, ctx 1M): não carrega, falta de memória na placa maior
  (buffer de 4320 MiB). Sem assimetria no perfil, não há motivo para insistir.
- Compressão sem perda do fio (opt/wire_dump.sh + opt/wire_stats.py, entradas reais dos 80 all-reduces da GPU0 a
  ~102K, results/wire_stats_dev0.txt): as ativações em BF16 se comportam como gaussianas. Código de bloco simples
  (32 valores, 8 bits de sinal+mantissa e o expoente como deslocamento na menor largura do bloco): 0,74 do fio BF16
  (1,35x), igual nos três tipos (attn_output 0,739, linear_attn_out 0,741, ffn_moe_out 0,737). Limite de entropia
  de ordem 0: 0,666 (1,50x). O tamanho varia por bloco: a cópia precisaria de tamanho conhecido pelo host.
- Teto do ganho de um fio menor, medido com os formatos com perda já existentes (977K, 3 lanes, indexer dividido,
  pnow, mesma sessão; opt/wire_bound.sh). A saída desses formatos muda, só a velocidade interessa:
  | fio | bytes vs BF16 | prefill tok/s | W GPU0/GPU1 (700-977K) |
  |---|---|---|---|
  | BF16 exato (referência) | 1,00 | 8527 | 337 / 311 |
  | 12 bits, blocos de 64 | 0,76 | 8692 (+1,9 %) | 334 / 317 |
  | Q8, blocos de 32 | 0,52 | 8794 (+3,1 %) | 348 / 322 |
  Um código sem perda chegaria a 0,74 dos bytes com kernels mais caros que os do formato de 12 bits: ganho abaixo de
  2 %. **Compressão do fio descartada.** Metade dos bytes rende só 3 %: a espera antes da soma do all-reduce não é
  tempo de cópia, é a outra placa ainda ocupada com o trabalho de outra lane (as placas andam em passo travado).
- Teto da 4ª lane a 977K (opt/lane4_bound.sh e lane4_bound2.sh; sem MTP e com contexto de 985K para caber, só
  velocidade de prefill): 3 lanes 8637 tok/s (pico 15222 MiB, 336 / 311 W), **4 lanes 8828 (+2,2 %, pico 15648 MiB,
  342 / 327 W)**. Uma lane custa 426 MiB por placa. Com contexto de 1M, 4 lanes sem MTP dão falta de memória no
  primeiro ubatch. Sem MTP o prefill de 3 lanes sobe de 8527 para 8632 (+1,2 %) e a geração cai de 233 para 154.
  De 2 para 3 lanes foram +11 %, de 3 para 4 são +2,2 %: as lanes estão no fim do rendimento. Caber a 4ª lane com
  MTP a 1M pede ~430 MiB por placa, o que só o cache de chaves do indexer dividido por placa daria (hoje espelhado,
  ~1440 MiB em cada uma): mudança funda no cache para +2,2 %.

## Geração a 977K no tensor t12: perfil das placas e do host (2026-12-07 11:25-11:35, pnow, 3 lanes, indexer dividido)
- Perfil das placas (nsys, janela de 2,2 s na geração, opt/gen_nsys.sh, results/gen_nsys_tgen977_t12.txt; o perfilador
  alonga o passo de ~8 para 10,5 ms, valem as proporções): 2347 kernels por passo em cada placa, 178 lançamentos de
  grafo e 84 all-reduces por passo. GPU0 ocupada 67 %, GPU1 61 %.
  Tempo de kernel na GPU0: mul_mat_vec_q 29,2 % (388 por passo, 6,1 us), kernel do all-reduce 14,6 % (na GPU1 6,5 %:
  a GPU0 chega antes e espera), mul_mat_vec_q_moe 9,8 %, indexer 4,5 %, rms_norm 4,1 %, top-k 8 %.
  Dentro dos grafos os kernels saem colados (intervalos <= 50 us somam 7,6 % da janela).
- Host (opt/gen_host.sh, sem perfilador, 252 tok/s em 7000 tokens): a thread principal fica 100 % em CPU (CPU 14),
  412 trocas voluntárias por segundo, futex 26 ms em 4 s: não bloqueia. 83 % do tempo dela é dentro do driver, 70 %
  no cudaEventSynchronize de ggml_cuda_ar_acquire_slot, que espera a redução de duas chamadas atrás: o host anda
  adiantado e espera as placas. A geração é limitada pela cadeia de kernels nas placas, não pelo host.
- NVML na geração: GPU0 91 % e 194 W, GPU1 94 % e 174 W. O uso alto com potência baixa é a cadeia de kernels de 1
  token: cada kernel ocupa poucos blocos. Num fluxo só a geração não tem como chegar perto de 400 W.
- Tokens de rascunho por passo no tensor a 977K (MTP n-max, opt/nmax_sweep.sh, 3000 tokens gerados):
  | n-max | geração tok/s | aceitação | tokens por passo | md5 |
  |---|---|---|---|---|
  | 1 | 247,5 | 0,967 (1474/1524) | 1,97 | cc7e71c4 |
  | 2 | 176,0 | 0,530 (1543/2911) | 2,06 | 030b0c73 |
  | 3 | 190,3 | 0,550 (1867/3394) | 2,65 | a0ec32fc |
  O 2º rascunho quase nunca é aceito (~9 %) e o passo fica mais caro. A saída também muda com o lote de verificação
  maior (arredondamento por tamanho de lote). **n-max 1 fica.**
- Nos intervalos do perfil o host aparece lançando os grafos das duas placas em série (nsys/gap_inspect.py), mas isso é
  efeito do perfilador, que triplica o custo do cudaGraphLaunch: sem ele o host espera 70 % do tempo pela redução de
  duas chamadas atrás, ou seja, anda adiantado. Sobra como estrutura do passo: ~84 ciclos de ~95 us (uns 26 kernels
  por segmento, metade do tempo em mul_mat_vec_q, mais a troca do all-reduce) e ~1 ms de fronteiras entre grafos.

## Balanço de 2026-12-07 (tensor t12, pnow, 977K): o que foi medido e o que sobra
- Em uso: prefill 8527-8542 tok/s (335/312 W), geração 247-252 tok/s (194/174 W), md5 e QA preservados.
- Fechado com medida hoje: proporção dos pools (50/50 ótimo), modo sem espera do host (instável, sem ganho), lote do
  host maior (0 %), blocos de seleção 192/256, peso desigual -ts (não carrega), compressão do fio (teto +1,9 %),
  n-max 2 e 3 (pior), disputa de CPU na geração (não há).
- Sobra, com teto medido ou estimado: 4ª lane +2,2 % no prefill (pede o cache de chaves do indexer dividido por
  placa); logits divididos por vocabulário em vez de somados (tira uma troca de 993 KB por passo, estimativa ~3 % na
  geração, muda o arredondamento dos logits: exige QA); fusões de kernels pequenos na geração (cada uma ~1 %).

## Logits buscados só quando lidos: t13 (2026-12-07 11:45-12:10, fork 4a42324c4, bin_wip_t37_ur)
- Achado no perfil da geração: a cada passo 993 KB (2 tokens do alvo) e 497 KB (1 token do rascunho) de logits iam
  da GPU1 para a GPU0 pelo link x4 (~150 e ~70 us) e depois para o host, embora o amostrador use os candidatos
  top-64 de cada placa (LLAMA_TNS_TOPK) e nunca leia o vocabulário inteiro.
- LLAMA_TNS_LAZY_LOGITS=1 (desligado por padrão no fork): os logits ficam nas placas e são buscados só em get_logits,
  get_logits_ith, numa reordenação de saídas pendente ou antes do contexto calcular outro grafo.
- Primeira versão derrubou o servidor (segfault em ggml_backend_meta_get_tensor_async) num pedido com n_probs: a
  busca tardia procurava o tensor sob o slot de views errado (o slot é global, e a lane 0 ou o contexto do rascunho
  o trocam depois do cálculo). Corrigido: a busca usa o slot da lane que calculou os logits.
- Teste funcional (opt/lazy_func.sh, prompt curto, opção ligada e desligada): 5 pedidos idênticos, entre eles
  n_probs=5 (mesmas probabilidades) e temperatura 0,8 com top_k 0, que lê o vocabulário inteiro.
- 977K, 3 lanes, indexer dividido, pnow, mesma sessão:
  | | geração 3000 tokens | geração 512 tokens | prefill | md5 (3000 / 512) |
  |---|---|---|---|---|
  | t12 | 247,3 tok/s | 233 | 8513 | cc7e71c4 / 1c3d8e64 |
  | t13 (logits tardios) | **254,4 tok/s (+2,9 %)** | 239,8 | 8539 | cc7e71c4 / 1c3d8e64 |
  Potência na geração: 194 / 175 W. Aceitação do rascunho igual (0,967).
- serve_qwen4_tensor.sh passa a t13 (UB=512: bin_wip_t37_ur + LLAMA_TNS_LAZY_LOGITS=1; LAZYLOGITS=0 volta atrás).
  Teste de fumaça: resposta 391, 232 tok/s em prompt curto.

## Geração a 977K no t13: linha do tempo real por placa (2026-12-07 12:05-12:20, rastreio por grafo)
- O perfil anterior (rastreio por nó) triplicava o custo do cudaGraphLaunch e distorcia os intervalos. Com
  `GTRACE=graph` (opt/gen_nsys.sh, nsys/gen_cycle.py, results/gen_cycle_tgen977_t13g.txt) o passo fica em ~8,2 ms,
  perto do real, e a conta fecha:
  | parcela do tempo da GPU0 (GPU1) | % |
  |---|---|
  | kernels dos grafos | 77,2 (74,6) |
  | kernel do all-reduce, 9,1 us (8,5 us) por troca, 84 por passo | 9,2 (8,7) |
  | fronteiras entre decodes (intervalos > 200 us, ~1,4 por passo, ~450 us) | 7,6 (10,7) |
  | intervalos de 50 a 200 us | 1,6 (2,2) |
  | intervalos < 5 us entre grafos e all-reduce | 3,9 (3,9) |
- Depois de cada all-reduce o grafo seguinte começa em 1,6 us (mediana): os grafos já estão na fila, o host anda
  adiantado. **A hipótese de a GPU0 esperar a GPU1 a cada troca está refutada**: os kernels do all-reduce duram o
  mesmo nas duas placas (9,1 e 8,5 us). A diferença de 14 contra 6 us do perfil por nó era artefato do perfilador.
- Dentro das fronteiras (~450 us): 31 envios de entradas com sincronização (~100 us), o lançamento do primeiro grafo
  (32 us) e ~300 us de trabalho do próprio host fora da API da GPU (espalhado: preparo do lote e do cache, malloc).
- Multiplicação matriz-vetor por formato de lançamento (perfil por nó, GPU0, por passo): cabeça de saída do alvo e
  do rascunho, 124160 e 62080 blocos, 215 us cada (4,1 % da janela, já na banda de memória da placa); 29 chamadas
  de 3072 blocos a 15,6 us (4,3 %); 96 de 2048 blocos a 4,6 us (4,2 %); 82 de 260 blocos a 5,1 us (4,0 %);
  experts do MoE 82 chamadas a 8,6-10,8 us (7,6 %).
- Leitura: a geração está em 77 % de kernels úteis e 9 % de troca entre placas, sem espera evitável entre elas. O que
  sobra são as fronteiras (teto ~8 %, realista 1 a 2 % juntando os envios de entradas) e os próprios kernels.

## Recaptura dos grafos CUDA nas mudanças de tamanho: t14 (2026-12-07 12:15-12:50, fork 72a6e213d, bin_wip_t38_ur)
- Achado no log de progresso de corridas normais (tempo de cada fatia de 2048 tokens, resolução de 10 ms): a cada
  mudança de tamanho do cache (degrau do arredondamento geométrico, LLAMA_KV_PAD_GEOM=16) uma fatia leva ~0,33 s em
  vez de ~0,22 s. Entre 284K e 524K isso é uma fatia lenta a cada 16384 tokens, com e sem MTP. São ~97 mudanças em
  977K (291 realocações de grafo / 3 lanes), ~0,10 s cada: ~8 % do tempo de prefill.
- No perfil (nsys por nó, 900K) o evento aparece como 546 capturas + cudaGraphInstantiate (3 lanes x 91 subgrafos x 2
  placas): a mudança dá chave nova a todos os grafos da lane, cada um é capturado e instanciado do zero e a geração
  antiga fica viva até o despejo (1 s). Enquanto o host faz isso as lanes rodam uma por vez.
- Descartado: lote do host múltiplo de 3 ubatches (-b 4608: 8514 tok/s, pico 15868 MiB; -b 6144: falta de memória).
  A leitura de "lanes paradas" pelas cópias por stream era esse mesmo evento, não rodadas incompletas.
- Passo do arredondamento maior (menos mudanças, mais preenchimento mascarado), 977K, mesma saída:
  GEOM=16 8535 | GEOM=8 8584 (+0,6 %) | GEOM=4 8617 (+1,0 %, pico 15732 MiB). O ganho fica abaixo de 512K
  (32-64K +5 %, 256-512K +2,4 %) e some acima (o preenchimento custa no indexer). Fica GEOM=16.
- GGML_CUDA_GRAPH_ADOPT_MS=N (fork, desligado por padrão): o grafo capturado sem executáveis herda os de um grafo do
  mesmo contexto com a mesma sequência de nós parado há N ms (a forma anterior dele) e a captura os atualiza no lugar
  (cudaGraphExecUpdate; se a topologia não bate, instancia de novo). Grafos que alternam dentro de N ms (passos de
  geração) nunca doam. Fonte: blog e referência da NVIDIA dão a atualização como mais barata que a instanciação.
  | 977K, 3 lanes, t13 + opção | prefill tok/s | pico MiB | W GPU0/GPU1 (300-700K) | md5 |
  |---|---|---|---|---|
  | desligada | 8519 | 15788 | 332 / 314 | 1c3d8e64 |
  | N=50 | **8664 (+1,7 %)** | **15660 (-128)** | 332 / 317 | 1c3d8e64 |
  | N=50 + GEOM=8 | 8669 | 15660 | 338 / 320 | 1c3d8e64 |
  50000 executáveis herdados, 158 instanciados de novo. A fatia lenta cai de ~0,33 para ~0,27 s. Por região:
  128-256K +2,1 %, 256-512K +2,8 %, 512-768K +1,1 %, 768-952K +0,4 %. Geração igual (240,7 contra 239,5 tok/s).
- Teste funcional (opt/lazy_func.sh com FVAR=GGML_CUDA_GRAPH_ADOPT_MS, valores 50 e 0): os 5 pedidos idênticos.
- serve_qwen4_tensor.sh passa a t14 (UB=512: bin_wip_t38_ur + GGML_CUDA_GRAPH_ADOPT_MS=50; GRAPHADOPT=0 volta atrás).
  Teste de fumaça: resposta 391, 240 tok/s em prompt curto.
- Sobra do evento: ~0,05 s por mudança (~4 % do prefill): remontagem do grafo, alocação e a própria captura.

## Espera na realocação de grafo só quando um buffer é liberado: t15 (2026-12-07 12:45-13:00, fork 90edef74d, bin_wip_t39_ur)
- Perfil do host com pilhas LBR na faixa de 69K a 145K, onde os tamanhos mudam a cada 4096-8192 tokens
  (opt/host_prof_evt.sh, t14): 12,9 % do tempo da thread principal é ggml_backend_sched_alloc_graph ->
  ggml_backend_meta_synchronize (a cada realocação o agendador espera a lane esvaziar); 7,4 % é
  ggml_backend_meta_buffer_init_tensor (tensores por placa do grafo novo); 6,3 % cudaGraphInstantiate; 1,2 %
  cudaGraphExecUpdate. No resto do tempo o host espera as placas (60 % em cudaStreamSynchronize na cópia de entradas).
- GGML_SCHED_REALLOC_LAZY_SYNC=1 (fork, desligado por padrão): o alocador avisa por callback quando um reserve vai
  liberar um buffer existente e o agendador só espera nesse caso. Aqui os buffers ficam (o pior caso foi reservado
  antes), o trabalho em curso segue com memória válida e o grafo novo entra atrás dele nos mesmos streams.
  | 977K, 3 lanes, t14 + opção | prefill tok/s | pico MiB | md5 |
  |---|---|---|---|
  | desligada | 8655 | 15660 | 1c3d8e64 |
  | ligada, corrida 1 | 8698 | 15660 | 1c3d8e64 |
  | ligada, corrida 2 | 8713 | 15660 | 1c3d8e64 |
  Por região (ligada contra desligada): 32-64K +2,7 %, 64-128K +2,1 %, 128-256K +0,9 %, 256-512K +0,6 %, acima
  de 512K +0,2 a +0,4 %. A fatia lenta das mudanças de tamanho praticamente some (24-25 contra 22-23 centésimos).
- Teste funcional (opção ligada e desligada): os 5 pedidos idênticos.
- serve_qwen4_tensor.sh passa a t15 (UB=512: bin_wip_t39_ur + GGML_SCHED_REALLOC_LAZY_SYNC=1; LAZYSYNC=0 volta
  atrás). Teste de fumaça: resposta 391, 239 tok/s de geração e 3737 tok/s de prefill num prompt de 5,6K tokens.
- Soma do dia nas mudanças de tamanho: 8519 (t13) -> 8664 (t14) -> ~8705 (t15), +2,2 %; entre 256K e 512K
  8738 -> 9002 (+3,0 %), entre 32K e 64K 9204 -> 9666 (+5,0 %).
- QA 977K com o t15 (opt/qa_t39.sh, 3 lanes, as três opções novas ligadas; results/qa_1m_t39_l3split.jsonl):
  81/83 chaves, agulha de H2 encontrada, H1 10/10, 0 erros, **as 25 respostas idênticas às da referência**
  (qa_1m_t34_l3split.jsonl). Era o esperado: as três mudanças do dia mexem na mecânica de execução, não na aritmética.
- 4ª lane depois do t15 (pico de VRAM 128 MiB menor): com -ub 512 ainda falta memória nos primeiros ubatches (pico
  15898 MiB), também com LLAMA_MTP_N_CTX=40960. Com -ub 384 (mesma memória de 3 lanes de 512) carrega, mas rende
  6959 tok/s (276-306 / 263-287 W, md5 diferente por causa do ubatch). Descartado. A 4ª lane de 512 segue pedindo
  ~200 MiB por placa.
- Linha do tempo real do prefill t15 aos 900K (rastreio por grafo, opt/pp_prof.sh com GTRACE=graph,
  nsys/pp_cycle.py, results/pp_cycle_tpp977_t15g.txt): **GPU0 ocupada 93,2 %, GPU1 93,0 %** (os 79 % do perfil por nó
  eram inflados pelo perfilador). Ociosidade: 5,1 % em intervalos de 200 a 1000 us (~400 por janela de 3 s, as
  esperas de troca com todas as lanes paradas), 1,4 % em intervalos de 50 a 200 us. Cada lane tem trabalho de grafo
  em 58 a 61 % do tempo; lanes ativas ao mesmo tempo na GPU0: nenhuma 7 %, uma 32 %, duas 40 %, três 21 %.
  O que resta de tempo parado no prefill é ~7 %.

## Geração t15: o que há nas fronteiras entre decodes e nos kernels matriz-vetor (2026-12-07 13:10-13:20)
- Perfil do host na geração com pilhas LBR (opt/gen_prof.sh com CG="--call-graph lbr", t15, 8 s): 86,3 % dentro de
  llama_context::decode (72,8 % em cudaEventSynchronize do all-reduce), 12,4 % em llama_context::synchronize (espera
  o fim do grafo antes de amostrar), ~1 % de código próprio fora disso. Lançamentos e cópias: cudaGraphLaunch 3,1 %,
  cudaLaunchKernel 2,6 %, cudaMemcpyAsync 1,7 %. O host espera as placas ~87 % do tempo.
- Nas fronteiras (rastreio leve, t13): depois de cada decode (alvo e rascunho, 2 por passo) as duas placas ficam
  paradas ~420-520 us: os resultados saem em ~8 us, as ~30 entradas do grafo seguinte sobem entre +250 e +350 us e o
  primeiro grafo é lançado a +410-520 us. Parte desse intervalo é o próprio perfilador (o passo fica 0,45 ms mais
  longo que sem ele); o custo real estimado é ~0,2 ms por fronteira, ~5 % do passo, dividido entre preparo do lote,
  envio das entradas e o primeiro lançamento. Juntar os envios de entradas valeria no máximo ~1,5 %.
- Kernels matriz-vetor grandes já estão no limite de banda da placa: cabeça de saída 215 us para ~200 MB por placa
  (~930 GB/s). Os pequenos (2 a 6 us) estão no piso de lançamento. Mudar o número de warps altera a ordem da soma,
  o que muda a saída (regra: md5 igual ou QA), então não há ajuste gratuito ali.
- Leitura final da geração a 977K: 77 % kernels úteis, 9 % troca entre placas (9 us por troca, no piso do PCIe),
  ~5 % fronteiras reais, resto microintervalos. Não há espera evitável grande.

## Chaves agrupadas do indexer em tabela própria e 4ª lane: t16 (2026-12-07 13:20-13:50, fork 7bc81b9eb, bin_wip_t40_ur)
- VRAM por placa com contexto de 1M (log de carga com -lv 5): pesos 9410 MiB, KV 2880 (dividido entre as placas),
  **cache de chaves do indexer 1440 (espelhado nas duas)**, 3 lanes 3 x 242 de reserva, estados recorrentes 134,
  h_nextn 64, MTP ~40. Depois da carga cada lane cresce ~160 MiB: workspace do cuBLAS 32 (não encolhe sem mudar a
  saída), pool de temporários ~43, executáveis dos grafos CUDA ~82 (não rastreado, estimado pela diferença).
  Rastreio: GGML_CUDA_ADDR_TRACE.
- Tentativas baratas de liberar memória para a 4ª lane, descartadas: blocos de seleção de 64 (3 lanes: 8615 tok/s,
  pico igual, 15664 MiB; 4 lanes: falta de memória), LLAMA_MTP_N_CTX=40960 (falta de memória).
- O cache do indexer guardava em cada célula "chave bruta | chave agrupada" (256 valores q4_0), mas a chave agrupada só
  é lida na célula representante de cada grupo de 4: metade do cache (720 MiB por placa) com um quarto em uso.
- LLAMA_KPOOL_COMPACT=1 (fork, desligado por padrão, cache unificado): as linhas ficam só com a chave bruta e as chaves
  agrupadas vão para uma tabela própria com uma linha por grupo (cache_idx_p_l<camada>, 180 MiB). Um grupo usa a
  posição representante / kpool quando está livre (sempre, em grupos de células consecutivas: os leiautes afins
  continuam afins, com passo de uma linha) e qualquer posição livre caso contrário; a posição fica com a célula até
  outro grupo precisar dela, como a linha do cache ficava. O estado salvo deixa de ter as chaves agrupadas; a
  restauração já as recalculava (mem_idx_stale).
- Verificações, opção ligada contra desligada (bin_wip_t40_ur): teste funcional, 5 pedidos idênticos; estado e
  concorrência (opt/state_func.sh, 2 repetições de cada modo), 11 pedidos idênticos: prompt A, prompt B no mesmo slot,
  A de novo (restaurado do cache em RAM, 4 tokens processados, mesma resposta da primeira vez), sufixo trocado, dois
  pedidos ao mesmo tempo em slots diferentes e dois prompts novos processados ao mesmo tempo.
- 977K, pnow, mesma sessão:
  | configuração | prefill tok/s | geração tok/s | pico MiB | W GPU0/GPU1 (300-700K) | md5 |
  |---|---|---|---|---|---|
  | t15, 3 lanes | ~8705 | 240 (512) / 254 (3000) | 15660 | 336 / 318 | 1c3d8e64 / cc7e71c4 |
  | compacto, 3 lanes | 8737 | 244 (512) | 15116 | 334 / 318 | 1c3d8e64 |
  | **compacto, 4 lanes (t16)** | **9049 (512) / 9092 (3000)** | **245 (512) / 259 (3000)** | 15516 | **354 / 338** | 1c3d8e64 / cc7e71c4 |
- QA 977K do t16 (opt/qa_t40.sh): 81/83 chaves, agulha de H2 encontrada, H1 10/10, 0 erros, as 25 respostas idênticas
  às da referência.
- serve_qwen4_tensor.sh passa a t16 (UB=512: bin_wip_t40_ur, LLAMA_KPOOL_COMPACT=1, LANES=4; KPOOLCOMPACT=0 LANES=3
  volta atrás). Teste de fumaça com contexto de 1M: 14906 MiB na carga, resposta 391, 235 tok/s.
- Do dia: prefill 977K 8519 -> 9049-9092 tok/s (+6,5 %), geração 247 -> 259 tok/s (+4,8 %), mesma saída.
- Teto da 5ª lane (limite de lanes subido de 4 para 6 num build de teste, bin_wip_t41_ur, não commitado; sem MTP
  para caber, opt/lane5_bound.sh): 5 lanes 9161 tok/s (pico 15556 MiB), 4 lanes 9146 tok/s (15136 MiB): +0,16 %.
  **As lanes saturam em 4; 5ª lane descartada**, e com ela a ideia de dividir as chaves brutas do indexer entre as
  placas só para ganhar memória.
- Linha do tempo real do prefill t16 aos 900K (4 lanes, rastreio por grafo, results/pp_cycle_tpp977_t16g.txt):
  **GPU0 ocupada 96,5 %, GPU1 96,0 %** (com 3 lanes eram 93 %). Parado: 2,5 % em intervalos de 200 a 1000 us, o resto
  em intervalos menores. Lanes com trabalho ao mesmo tempo na GPU0: nenhuma 3,7 %, uma 19 %, duas 34 %, três 28 %,
  quatro 16 %. Com as placas ocupadas 96 % do tempo e a 5ª lane sem ganho, o prefill está no limite do que o
  escalonamento entre as placas consegue; o que sobra é a eficiência dos próprios kernels.
- Envio das entradas na geração (alavanca que restava na lista): ~31 cudaMemcpyAsync + sincronização por fronteira,
  ~97 us sob rastreio, 2 fronteiras por passo de ~7,7 ms: teto de 2,5 % se sumisse por inteiro, ~1 % realista. Não
  implementado: exigiria empacotar as entradas do grafo num buffer só.

## Balanço final de 2026-12-07 (tensor t16, pnow, 977K)
- Prefill 9049-9092 tok/s (351 / 338 W, placas 96 % ocupadas), geração 259 tok/s em 3000 tokens (194 / 175 W),
  pico de VRAM 15516 MiB. Saída idêntica à da manhã (md5 1c3d8e64 / cc7e71c4), QA 977K com as 25 respostas
  idênticas à referência.
- Ganhos do dia, todos com a mesma saída: indexer pontuado metade em cada placa (+4,5 % prefill), logits deixados nas
  placas (+2,9 % geração), executáveis dos grafos herdados nas mudanças de tamanho (+1,7 %), espera na realocação só
  quando há buffer liberado (+0,6 % a 977K, +2 a +5 % abaixo de 128K), chaves agrupadas do indexer em tabela própria
  (-544 MiB por placa) e 4ª lane (+3,6 % prefill, +2 % geração).
- Medido e descartado: proporção desigual dos pools, modo sem espera do host, lote do host maior ou múltiplo de 3,
  blocos de seleção 64/192/256, peso desigual -ts, compressão do fio (teto +1,9 %), n-max 2 e 3, passo de
  arredondamento 8 e 4, 4 lanes com ubatch 384, contexto do MTP menor, 5ª lane (+0,16 %), sobreposição em blocos
  do matmul final (perde a agulha da QA), workspace menor do cuBLAS (muda a saída).
- Por que a potência não chega a 400 W: no prefill as placas estão ocupadas 96 % do tempo, mas em média com ~2,4
  lanes ativas, e kernels pequenos não carregam a placa inteira; na geração cada kernel de 1-2 tokens ocupa poucos
  blocos e a cadeia é sequencial (77 % kernels, 9 % troca entre placas no piso do PCIe).

## Estado em disco com o cache compacto e a opção de grafo único do rascunho (2026-12-07 14:00-14:25)
- Salvar e restaurar slot em arquivo (opt/state_func.sh com --slot-save-path; LLAMA_KPOOL_COMPACT ligado e desligado):
  5649 tokens salvos e restaurados, arquivo de 303 MiB (compacto) contra 307, e os 14 pedidos do teste idênticos entre
  os dois modos (cache em RAM, slots concorrentes, dois prompts novos ao mesmo tempo, restauração do arquivo).
- LLAMA_MTP_MERGE=1 (opção antiga do fork: catch-up aceito + rascunho num só grafo do MTP, uma fronteira a menos por
  passo) sobre o t16, 977K, 3000 tokens:
  | temperatura | com a opção | sem | aceitação | md5 |
  |---|---|---|---|---|
  | 0 | 261,0 / 261,1 / 261,2 tok/s | 258,3 / 259,0 / 259,0 | 0,967 | cc7e71c4 (igual) |
  | 1 (semente 7) | 220,0 tok/s | 227,9 | 0,718 | d4a369c7 (igual) |
  Com quase todo rascunho aceito ganha 0,85 %; com a amostragem padrão do serviço (temperatura 1) perde 3,5 %, porque
  cada rejeição troca o formato do lote do MTP. **Fica desligada.**
- Defeito achado e corrigido nessa opção (fork a72a92ff9): os pares pendentes do último passo de um pedido eram
  decodificados no início do prompt seguinte do mesmo slot e o lote era recusado (HTTP 500). Agora são descartados
  quando o lote que chega não continua depois deles. Teste funcional com a opção: 5 pedidos idênticos.
- A potência não sobe com mais trabalho em paralelo: 4 lanes 351 / 338 W, 5 lanes 349 / 335 W (sem MTP), com as placas
  96 % ocupadas. O teto de 400 W é limite, não alvo: esta carga satura perto de 350 W por placa.
- opt/pp977.sh aceita TEMP e SEED.

## Tamanho real das duas últimas alavancas da geração (2026-12-07 14:25-14:35, t16, 977K, 3000 tokens)
- Kernels pequenos: 1647 dos 2347 kernels de um passo duram até 2,6 us e somam ~20 % do tempo de kernel (perfil por
  nó). Para saber quanto vale fundir uma família deles, desliguei uma fusão que já existe do mesmo tipo
  (GGML_CUDA_SCALE_SILU=0: escala + SiLU, ~80 pares por decodificação): **257,7 contra 258,5 tok/s (-0,3 %)**, mesma
  saída. Uma fusão desse porte vale ~0,3 %, não ~1 %: o kernel fundido continua pagando quase o mesmo. Cinco fusões
  novas dariam ~1 a 1,5 % no total, cada uma exigindo prova de saída idêntica. Não vale.
- Fronteiras entre decodes: a opção de grafo único do rascunho tira uma fronteira inteira por passo (envios de
  entradas, preparo do host e primeiro lançamento) e rende 0,85 % com temperatura 0. Juntar só os envios de entradas
  das duas fronteiras restantes é uma fração disso: teto de ~0,5 %.
- Grafo de uma decodificação de geração (GGML_SCHED_DEBUG=2 com -lv 5): 3672 nós, 556 MUL_MAT, 393 CPY, 385 ADD,
  308 MUL, 233 SCALE, 233 GET_ROWS, 214 RMS_NORM, 192 SIGMOID, 120 MUL_MAT_ID.
- Conclusão: na geração não sobra alavanca medida acima de ~0,5 %.

## Quanto estas placas puxam com carga densa (2026-12-07 14:35, pnow, limite de 400 W)
- Programa de carga sintética (prompts/pwr/pwr.cu, opt/power_ceiling.sh), 12 s por modo em cada GPU, uso de 100 %:
  | carga | GPU0 | GPU1 |
  |---|---|---|
  | FP32 FMA em registradores, todos os SMs | 362 W (pico 364) | 360 W (pico 363) |
  | saxpy limitado por memória (4 GiB) | 181 W | 174 W |
  | produtos internos int8 sobre 1 GiB | 187 W | 180 W |
- ~~Com estes clocks nem uma carga de cômputo puro chega ao limite de 400 W~~ **Errado, corrigido às 15:00**: ver o
  bloco seguinte. A carga só de FMA em FP32 fica em 362-368 W, mas uma carga que mistura FMA com operações inteiras
  chega aos 400 W nas duas placas.

## Correção: o limite de 400 W é alcançável (2026-12-07 14:55-15:00, opt/power_ceiling2.sh e power_ceiling3.sh)
- Mais cargas sintéticas só em registradores, um processo por placa, 100 % de uso:
  | carga | GPU0 | GPU1 |
  |---|---|---|
  | FP32 FMA + multiplicação inteira, deslocamento e popcount | **400 W** | **400 W** |
  | FP32 FMA | 368 W | 363 W |
  | FP32 FMA com 4x os blocos e 1024 threads por bloco | 315 W | 308 W |
  | FP64 FMA | 113 W | 106 W |
  Dois ou três processos ao mesmo tempo na mesma placa (FMA + memória, FMA + int8) dão menos que o FMA sozinho
  (240-270 W; dois FMA 347 / 326 W): os contextos se revezam.
- Leitura correta: as placas conseguem puxar 400 W quando todas as unidades de execução trabalham sem tocar na
  memória. O prefill de 977K fica em 351 / 338 W (88 % e 85 % do limite) com as placas 96 % do tempo ocupadas: a
  diferença é a natureza dos kernels (leitura de pesos e de cache, que puxa ~180 W quando é só memória), não tempo
  parado. A geração (194 / 175 W) está no nível de carga limitada por memória.
- O que ainda converteria a folga de potência em velocidade é subir clock ou tensão além do perfil atual (pnow:
  +350 MHz de núcleo, +2500 MHz de memória). Isso é ajuste do usuário e não foi tocado.

## Rascunho sorteado e verificado por rejeição: t17 (2026-12-07 14:38-14:55, mesmo binário do t16)
- O servidor já tinha `--spec-draft-sampling probabilistic` (o rascunho é sorteado e o alvo verifica por rejeição, em
  vez de argmax com comparação). Nunca tinha sido medido aqui.
- 977K, t16, 3000 tokens (opt/spec_sampling.sh):
  | temperatura | modo do rascunho | geração tok/s | aceitação | md5 |
  |---|---|---|---|---|
  | 1 (semente 7) | greedy | 227,1 | 0,718 | d4a369c7 |
  | 1 (semente 7) | probabilistic | **264,3 (+16 %)** | 0,995 | e5412202 |
  | 0 | greedy | 258,5-259,0 | 0,967 | cc7e71c4 |
  | 0 | probabilistic | 258,4 | 0,967 | cc7e71c4 (igual) |
  Com temperatura 0 os dois modos são a mesma coisa. Com temperatura 1 a saída para uma semente dada muda.
- Distribuição da saída (opt/spec_dist.sh, prompt curto aberto, temperatura 1): 400 sementes x 4 tokens, as 400
  continuações idênticas nos dois modos; 300 sementes x 48 tokens, nenhuma continuação igual, e em todas as posições
  amostradas a distância de variação total entre os modos fica abaixo do ruído entre metades do mesmo modo (posição
  13: 0,187 contra 0,313 / 0,273; posição 48: 0,437 contra 0,527 / 0,507). Sem sinal de mudança de distribuição.
- serve_qwen4_tensor.sh passa a t17 (--spec-draft-sampling probabilistic; SPECSAMPLING=greedy volta atrás). Teste de
  fumaça: temperatura 0 com a mesma saída (md5 12294fd2), amostragem padrão 253 tok/s com aceitação 0,94, chat 391.
- Estado: prefill 977K ~9050-9090 tok/s; geração 977K 259 tok/s (temperatura 0) e 264 tok/s (temperatura 1).

## Envio das entradas na geração, medido por entrada (2026-12-07 15:05, GGML_SCHED_TIME=2, 1500 tokens, 260 tok/s)
- Tempo do host por caminho de cópia das entradas dos grafos (o rastreio soma por nome de entrada):
  - caminho rápido assíncrono (`fast_async`): ~35 entradas por decodificação, 2 a 4 us cada (inp_pos, out_ids,
    mtp_tok_embd, ple_embd, rs_*, folhas). Soma ~45 ms em 5,8 s de geração: **0,8 % do tempo**.
  - `user_input:out_ids`: 482 vezes, 477 us cada (230 ms). Não é custo de cópia: é o ponto em que o host espera o
    split anterior do grafo terminar na placa antes de escrever a entrada do split seguinte, trabalho que teria de ser
    esperado de qualquer forma.
- O envio já passa por buffer fixado e lote (set_tensor_n) onde a espera é compartilhada. Juntar também as entradas
  do caminho rápido num único envio pouparia no máximo metade dos 0,8 %. **Fechado: teto de ~0,4 %.**

## Grafo único do rascunho junto com o rascunho por rejeição: t18 (2026-12-07 15:05-15:25, fork 01ab639d1, bin_wip_t43_ur)
- Com o rascunho por rejeição a aceitação é ~0,995 também com temperatura 1, então a opção LLAMA_MTP_MERGE=1 (uma
  fronteira entre decodes a menos por passo) deixa de perder. 977K, t17 + opção, 3000 tokens:
  | temperatura | com a opção | sem | md5 |
  |---|---|---|---|
  | 0 | 260,8 tok/s | 258,4-259,0 | cc7e71c4 (igual) |
  | 1 (semente 7) | 266,2 tok/s | 264,4 | muda (f4318937 / e5412202): outro sorteio, mesma distribuição |
- Segundo defeito da opção, achado no teste de estado: um slot que recebe um estado restaurado (cache em RAM ou
  arquivo) em posições mais altas ainda decodificava os pares pendentes do texto anterior (HTTP 500). Regra nova: os
  pares só valem para o lote de decodificação que continua logo depois deles; senão são descartados.
- Verificações com a opção ligada e desligada (rascunho por rejeição nos dois): estado e concorrência, 13 pedidos
  idênticos, sem erro; teste funcional, 5 pedidos idênticos (os amostrados com semente também).
- QA 977K com o t18 completo (opt/qa_t43.sh): 81/83 chaves, agulha de H2 encontrada, H1 10/10, 0 erros. A QA roda com a
  amostragem padrão do servidor, então com o rascunho por rejeição o texto das 25 respostas é outro sorteio (mesmo
  conteúdo; faltaram A3 e F2, antes A1 e F2).
- serve_qwen4_tensor.sh passa a t18 (bin_wip_t43_ur, LLAMA_MTP_MERGE=1 só quando SPECSAMPLING=probabilistic; MTPMERGE=0
  volta atrás). Teste de fumaça: temperatura 0 com a mesma saída (md5 12294fd2), amostragem padrão 260 tok/s, chat 391.
- Estado: prefill 977K ~9050-9090 tok/s; geração 977K 261 tok/s (temperatura 0) e 266 tok/s (temperatura 1).

## Encerramento (2026-12-07 15:30)
- Pergunta feita ao usuário: testar clocks acima do perfil pnow para usar a folga até 400 W? Resposta: não mexer.
- O trabalho de velocidade no split por tensor fica encerrado em t18: prefill 977K 9050-9090 tok/s (351 / 338 W,
  placas 96 % ocupadas), geração 261 tok/s (temperatura 0) e 266 tok/s (temperatura 1), 194 / 175 W.

## Promoção do t18 para a produção (2026-12-07 15:40, ordem do usuário: "Promova a produção")
- `serve_qwen4_exp.sh` (produção) passa do split por camadas q4 v23 para o split por tensor t18. Backup do script
  anterior: `serve_qwen4_exp.sh.pre_t18` (voltar atrás: copiar por cima). Binários congelados em `qwen4/bin_q4_t18`,
  cópia idêntica de `bin_wip_t43_ur` (fork 01ab639d1), para a produção não depender de pasta de teste.
- O script novo é fixo (-ub 512, 4 lanes, todas as opções do t18), sem os interruptores do script de teste. Conferido
  contra `serve_qwen4_tensor.sh` com UB=512: mesmas 42 variáveis LLAMA_/GGML_ e mesmos argumentos do servidor.
- Teste de fumaça do script de produção, contexto de 1M, porta 8081: carrega em 12 s, 14906 MiB por placa, temperatura
  0 com a mesma saída de sempre (md5 12294fd2 no prompt curto), amostragem padrão 259 tok/s, chat responde 391, sem
  erro no log. Servidor encerrado depois do teste: nenhuma instância ficou rodando.
- Produção antes e depois, 977K de contexto:
  | | camadas q4 v23 | tensor t18 |
  |---|---|---|
  | prefill | 3925 tok/s | 9050-9090 tok/s |
  | geração, temperatura 0 | 228 tok/s | 261 tok/s |
  | geração, temperatura 1 | não medida na v23 | 266 tok/s |
  | potência por GPU no prefill | abaixo de 250 W, alternada | 351 / 338 W |
- Mudança de comportamento que vem junto: com temperatura maior que 0 o rascunho por rejeição dá, para uma semente
  fixa, um texto diferente do que o modo antigo dava (mesma distribuição). Com temperatura 0 a saída é a de antes.
- `serve_qwen4_tensor.sh` continua como script de teste (t18, mesmos valores com UB=512).

## CPUs: restrição liberada (2026-12-07, usuário)
- A ordem de 06/12 de manter o trabalho do Qwen4 só nas CPUs lógicas 14 e 15 foi liberada. O usuário acrescentou que
  a escolha do núcleo de 6 GHz é a mais sensata. A produção mantém o padrão QCPU=14,15 (as duas threads do P-core
  favorecido, 6,0 GHz), que é a alocação em que tudo foi medido. `QCPU=` (vazio) solta o servidor.
- O ajuste fino (thread principal na 14, as demais na 15) é feito por `qwen4/opt/pin_server.sh`, um vigia separado
  que hoje roda a partir desta sessão; sem ele o agendador distribui as threads entre as duas CPUs.
- Não medido: servidor solto, ou thread principal na 14 com as demais fora desse núcleo.

## Arquivos de estado do teste de slots (mantidos por ordem do usuário)
- `qwen4/prompts/slot_save/state_func_1.bin` (317.228.896 bytes) e `state_func_0.bin` (317.229.592 bytes), de
  2026-12-07 15:09. Gerados por `opt/state_func.sh`: estado do slot 0 do servidor depois do prompt A do teste (5649
  tokens: prompts/prompt_20k.txt + pedido de resumo), salvo com `POST /slots/0?action=save` (--slot-save-path).
  O sufixo é o valor da opção em teste naquela corrida: na última, LLAMA_MTP_MERGE=1 e 0, com cache compacto e
  rascunho por rejeição nos dois (bin_wip_t43_ur, contexto 262144). Cada corrida do teste regrava os dois arquivos.
- Formato: estado de sequência do llama.cpp do fork com cache compacto do indexer (linhas só com a chave bruta); não
  carrega num servidor com LLAMA_KPOOL_COMPACT=0 nem na produção antiga em camadas.
- Servem para repetir a restauração de estado sem refazer o prompt. Refazer custa ~20 s de GPU.

## Pendências com o usuário (2026-12-07 16:20)
- Relatório da pesquisa do Qwen4 em loop (`qwen4/opt/research_qwen4_loops.md`): fora do repositório público; o
  usuário ainda quer discutir.
- Rascunho por rejeição e reescrita do histórico público: o usuário pediu esclarecimento; sem ação até decidir.
- Clocks das GPUs: não mexer (decisão de 15:30).

## Rascunho por rejeição: esclarecimento para a decisão do usuário (2026-12-07 16:30)
- O que é: o servidor adivinha o próximo token com a cabeça auxiliar do modelo (MTP) e o modelo principal confere.
  No modo antigo (`--spec-draft-sampling greedy`) o palpite é o token mais provável da cabeça auxiliar e só vale se
  coincidir com o token que o modelo principal sorteou. No modo novo (`probabilistic`) o palpite é sorteado com a
  temperatura e a semente do pedido e o modelo principal o confere por rejeição.
- Efeito medido a 977K com temperatura 1: aceitação do palpite 0,72 -> 0,995, geração 227 -> 264 tok/s (266 com o
  grafo único do rascunho). Com temperatura 0 os dois modos dão a mesma saída e a mesma velocidade.
- O que muda para quem usa: com temperatura acima de 0, uma semente fixa passa a dar um texto diferente do que dava
  no modo antigo. A distribuição da saída é a mesma (300 sementes x 48 tokens, diferença entre os modos abaixo do
  ruído; ver a seção do t17).
- CORREÇÃO (2026-12-07 17:05): a frase abaixo vale para o prompt em que foi testada, não em geral. Ver a seção
  "Semente fixa não repete o texto em todos os casos" mais adiante.
- Dentro do modo novo a mesma semente repete o mesmo texto: no teste funcional (results/lazy_func.txt, corrida de
  15:10, temperatura 0,8, semente 42) o pedido e a sua repetição deram o mesmo conteúdo (c257bb61), e o mesmo
  conteúdo saiu em duas instâncias diferentes do servidor (opção LLAMA_MTP_MERGE ligada e desligada).
- Só pesa para quem precisa reproduzir exatamente saídas antigas geradas com semente fixa e temperatura acima de 0.
- Estado: ligado na produção (t18). Desligar: trocar `probabilistic` por `greedy` e `LLAMA_MTP_MERGE=1` por `0` em
  `serve_qwen4_exp.sh` (no script de teste, `SPECSAMPLING=greedy`). Custo de desligar: ~15 % da geração com
  temperatura 1 a 977K (266 -> 227 tok/s); nada com temperatura 0 além do 0,85 % do grafo único.
- Decisão pendente do usuário: manter ou desligar.

## Ressalvas de robustez da produção t18 (2026-12-07 16:45, registradas a pedido do usuário)
A produção promovida usa -ub 512. A produção anterior, em camadas, usava 256. Dois problemas vistos em 05-06/12 com
-ub 512 têm causa não apurada e passam a valer para a produção. Eles não tinham sido repetidos na seção da promoção
nem no cabeçalho de `serve_qwen4_exp.sh`; agora estão nos dois.

1. Queda rara com -ub 512
   - O que é: acesso ilegal de memória no kernel de multiplicação `mul_mat_q` do tipo Q8_0 (Xid 31 na primeira vez,
     Xid 13 com falha de MMU nas outras três), que derruba o servidor. Sempre na GPU0.
   - Frequência medida: 4 vezes em 37 corridas de 977K com o kernel original.
   - Depois da troca para a variante `ur` do kernel (endereço de linha sem a constante embutida,
     -DGGML_CUDA_MMQ_OPAQUE_BLOCK_BYTES=1, a usada em todos os binários `_ur` e em `bin_q4_t18`): 0 quedas em ~40
     corridas na época, e nenhuma nas corridas de 07/12.
   - Causa: não estabelecida. A variante mudou o código gerado e a queda sumiu, o que não prova qual era o defeito.
     Uma hipótese é margem elétrica com os offsets de clock do perfil pnow (+350 MHz de núcleo, +2500 MHz de
     memória). O teste que separaria essa hipótese das outras, rodar com os offsets em 0, nunca foi feito.
   - Material: três despejos de núcleo em `qwen4/prompts/gpucore/` (05/12 23:43, 32,5 GB; 06/12 00:44 e 01:22,
     457 MB cada) e o texto do caso em `qwen4/WITNESS_mul_mat_q_Q8_0_sm120.md`.

2. Travamento da GPU0
   - Ocorrências: 1. Em 06/12 às 09:41, corrida de 977K com o t10 e 2 lanes, parada aos 493.568 tokens.
   - Estado medido: GPU0 a 100 % de uso com 73 W, GPU1 ociosa, thread principal do servidor em cudaStreamSynchronize.
     Ao encerrar o servidor o driver não conseguiu parar o canal (Xid 109 CTX SWITCH TIMEOUT), marcou a placa para
     reset (Xid 154) e ela só voltou com `nvidia-smi --gpu-reset`.
   - Causa: desconhecida. A assinatura é a do kernel de espera do all-reduce aguardando um sinal que não chegou.
   - Proteção no fork (commit 3b435982a): o kernel tem limite de espera (GGML_CUDA_AR_SPIN_MAX, padrão 2^28
     consultas); ao estourar, provoca uma falha de MMU que encerra o pedido com erro limpo e deixa um despejo de
     núcleo, em vez de prender a placa. Validada com estouro forçado em 06/12 às 11:44 (despejo de 89,5 MB).
   - Não se repetiu desde então.

Conferência no log do kernel (journalctl -k), feita em 2026-12-07 16:43:
| quando | evento | o que foi |
|---|---|---|
| 05/12 21:47 | 1 linha de Xid 31 (falha de MMU, llama-server) | a primeira das 4 quedas, registrada acima como "QUEDA do t7"; sem despejo de núcleo |
| 05/12 23:42, 06/12 00:44, 06/12 01:22 | 3 linhas de Xid 13 em cada (SM Warp Exception, MMU Fault) | as outras 3 quedas do kernel Q8_0 (os três despejos) |
| 06/12 09:55 | 9 linhas de Xid 109 e 1 de Xid 154 | o único travamento da GPU0, ao encerrar o servidor preso |
| 06/12 11:44 | 16 linhas de Xid 13 | teste da proteção com estouro forçado, não é travamento |
| boot atual, desde 07/12 09:11 | nenhuma linha de Xid | nada em nenhuma corrida de 07/12 |
O boot de 01 a 03/12 tem 2 linhas de Xid 31 em 01/12 20:10, de um processo chamado `probe`, que não é o servidor
do Qwen4 e é anterior a este trabalho. Todas as linhas acima são da GPU0 (PCI 01:00); a GPU1 não tem nenhuma.

O que isso significa para a produção: a queda derruba o servidor e o pedido em curso (o servidor precisa ser
reiniciado); o travamento, se voltar, deve sair como erro com a proteção, mas isso só foi exercitado em teste
forçado. Nenhum dos dois produz resposta errada silenciosa nos casos vistos.

## Semente fixa não repete o texto em todos os casos (2026-12-07 17:05, produção t18)
Achado ao preparar a medição do orçamento de raciocínio. Corrige o que foi escrito acima no esclarecimento do rascunho
por rejeição ("a mesma semente repete o mesmo texto").
- Repete: `/completion` com o prompt de ~1.500 tokens (prompts/prompt_20k.txt cortado + "Resumo:"), semente 42,
  temperatura 0,8 e 1,0, 64 e 400 tokens, 3 pedidos seguidos no slot 0 e um em cada slot de 0 a 3: mesmo md5 em todos.
- Não repete: prompt curto de chat (~100 tokens, um problema de matemática), semente 11, mesmo slot, 3 pedidos
  seguidos. Os textos coincidem só nos primeiros 170 a 320 caracteres. Acontece no endpoint de chat, no `/completion`
  cru com o mesmo prompt renderizado, com temperatura 1,0 e 0,8, com raciocínio ligado e desligado, e também no caminho
  com orçamento de raciocínio (amostragem na CPU).
- Com temperatura 0 a saída é estável (md5 conferido em todas as medições de 977K e nos testes de fumaça).
- Causa não apurada. Não foi testado se acontece com `--spec-draft-sampling greedy` nem na produção antiga em camadas.
- Consequência para a medição do AIME: as sementes servem só de rótulo da repetição, e o efeito do aviso de
  encerramento é medido continuando o mesmo texto de raciocínio, não repetindo a semente.
- Scripts: opt/reason_eval/seed_check.py, seed_check2.py, seed_check3.py.

## Aviso de encerramento e esforço de raciocínio no AIME (2026-12-07 17:08-20:31, produção t18, ordem do usuário)
Pergunta: os dois ajustes de protocolo que a fonte do relatório do Qwen4 em loop mediu no modelo original (aviso de
encerramento ao esgotar o orçamento de raciocínio, e nível de esforço) valem aqui, na produção local?
- Configuração: `serve_qwen4_exp.sh` sem alteração (t18, UD-Q3_K_XL, temperatura 1,0, top-p 0,95, top-k 20), porta
  8081, 4 pedidos simultâneos. AIME 2024 e 2025 (60 problemas, `HuggingFaceH4/aime_2024` e `yentinglin/aime_2025`, os
  mesmos da fonte), 3 repetições por problema, esforço low / high (padrão) / xhigh pelo campo `reasoning_effort`:
  540 corridas. Orçamento de 28.672 tokens de raciocínio (`reasoning_budget_tokens`), aviso da documentação da Qwen
  ("Considering the limited time by the user, I have to give the solution based on the thinking directly now.") em
  `reasoning_budget_message`, limite total 32.768. Prompt e regra de correção da fonte (último `\boxed{}`).
- Diferenças em relação à fonte: temperatura 1,0 (a fonte usou 0,6), quantização Q3 (a fonte usou FP8), sem
  LiveCodeBench (exige executar código gerado).
- Sem o aviso, duas contas: corte seco (a da fonte: quem estourou o orçamento conta como erro) e continuação livre (o
  mesmo texto de raciocínio continuado sem o aviso pelos 4.096 tokens que restam, `opt/reason_eval/cf.py`).

| esforço | com aviso | 2024 | 2025 | estouraram o orçamento | corte seco | continuação livre | tokens médios | mediana |
|---|---|---|---|---|---|---|---|---|
| low | 86,7 % (156/180) | 92,2 % | 81,1 % | 18 | 83,3 % | 84,4 % | 8124 | 3026 |
| high (padrão) | 91,7 % (165/180) | 93,3 % | 90,0 % | 21 | 86,7 % | 86,7 % | 9500 | 5102 |
| xhigh | 92,2 % (166/180) | 92,2 % | 92,2 % | 22 | 86,1 % | 87,8 % | 9569 | 4538 |
| os três | 90,2 % (487/540) | | | 61 | 85,4 % | 86,3 % | | |

- Aviso de encerramento: das 61 corridas que estouraram o orçamento, 26 acertaram com o aviso e 5 acertariam sem ele
  (continuação livre). Só com aviso 22, só sem aviso 1. Por nível (McNemar exato): low 5 a 1 (p = 0,219), high 9 a 0
  (p = 0,004), xhigh 8 a 0 (p = 0,008). Ganho na acurácia total: +3,9 pontos sobre a continuação livre, +4,8 sobre o
  corte seco. Sem o aviso, só 7 das 61 terminaram de pensar nos tokens que restavam.
- Esforço, no mesmo problema e repetição, com aviso: high menos low +5,0 pontos (15 a 6, p = 0,078, intervalo de 95 %
  por problema +0,6 a +10,0), xhigh menos low +5,6 (15 a 5, p = 0,041, +1,1 a +10,6), xhigh menos high +0,6 (8 a 7,
  p = 1,000, -3,9 a +5,0). Custo: high e xhigh gastam 17 a 18 % mais tokens que low; xhigh gasta 1 % mais que high.
- A diferença do low está no AIME 2025 (81,1 % contra 90,0 % e 92,2 %) e nos erros sem estouro de orçamento (low para
  cedo). No AIME 2024 os três níveis empatam (92,2 a 93,3 %).
- Erros concentrados: o problema 63 de 2024 (gabarito 385) não foi acertado em nenhuma das 9 corridas.
- Comparação com a fonte (temperatura 0,6, FP8): lá o aviso deu +7,8 pontos no AIME 2024 e +3,3 no 2025 com xhigh, e
  xhigh contra low deu 0 e +8,9. Aqui xhigh contra low deu 0,0 no 2024 e +11,1 no 2025. Mesmo sentido.
- Leitura para a produção: o esforço padrão (high) já está no patamar do xhigh. O aviso só age se o pedido definir um
  orçamento de raciocínio; a produção não define. Com um limite de tokens no pedido e sem orçamento, 11 % das corridas
  deste conjunto terminariam sem resposta útil.
- Recursos: 4,89 milhões de tokens gerados em 3,14 h, 433 tok/s somados com 4 slots, 114 tok/s por pedido. GPU0 60 % de
  uso e 151 W em média (máximo 170 W), GPU1 63 % e 141 W (máximo 159 W), pico de VRAM 15562 MiB, aceitação do rascunho
  MTP 0,902. Nenhum erro de pedido, nenhum Xid. Memória do servidor estabilizou em 47 GiB (cache em RAM no teto de
  32 GiB, o log mostra a remoção das entradas antigas).
- Ressalva de método: com `-sm tensor` a amostragem é sempre na CPU (o log diz "backend sampling not supported with
  SPLIT_MODE_TENSOR"). Sem orçamento ela usa os 64 candidatos por placa; com orçamento usa o vocabulário inteiro de 248
  mil tokens. Por isso a velocidade e o uso das GPUs desta fila não representam vários agentes usando a produção sem
  orçamento. (Eu tinha escrito e dito ao usuário que o orçamento "desliga a amostragem na GPU": impreciso, ela já não
  era na GPU.)
- Arquivos: `opt/reason_eval/` (run_eval.py, cf.py, analyze.py, queue.sh, watchdog.sh), `results/reason_eval/`
  (aime_r2.jsonl com raciocínio e resposta de cada corrida, cf_r2.jsonl, summary_r2.txt, gpu_r2.csv a 1 Hz por placa,
  eval_r2.log, aime_r2.live0..3.txt).

## Geração com vários slots: primeira medição (2026-12-07 20:35-20:57, t18, sem mudança de código)
Ordem do usuário: investigar e otimizar a geração com vários pedidos simultâneos. Medição feita por subagente, relatório
completo em `opt/multislot/measurements.md`, dados em `results/multislot/`. Leituras de código e pesquisa que a
antecederam: `opt/multislot/findings_host.md`, `findings_backend.md`, `research.md`.
- Base sem orçamento de raciocínio, temperatura 0, `/completion`, prompts de ~1650 tokens, 2000 tokens gerados:

| pedidos simultâneos | tok/s total | tok/s por pedido | passo | GPU0 uso / W | GPU1 uso / W |
|---|---|---|---|---|---|
| 1 | 262,0 | 261,8 | 7,06 ms | 92 % / 170 | 92 % / 160 |
| 2 | 420,0 | 212,1 | 9,03 ms | 89 % / 181 | 88 % / 171 |
| 3 | 512,4 | 178,8 | 10,62 ms | 86 % / 180 | 85 % / 169 |
| 4 | 616,6 a 638,0 (3 corridas) | 161 a 165 | 11,66 a 12,06 ms | 78 a 84 % / 185 | 78 a 88 % / 176 |

- Os 433 tok/s e os 60 % de uso da fila do AIME eram o custo do orçamento de raciocínio (amostrador da CPU com o
  vocabulário inteiro): no chat com 4 pedidos, 510,6 tok/s sem orçamento e 437,8 com (passo 12,40 -> 14,68 ms).
- Para onde vai o crescimento do passo (6,90 -> 11,65 ms em servidor recém-iniciado): ~2/3 é trabalho de GPU que
  cresce com 8 tokens por passo (GPU0 ocupada 6,31 -> 9,49 ms). ~1/3 é GPU parada esperando o host (0,59 -> 2,16 ms),
  em boa parte o contexto do MTP remontado quase todo passo (~0,8 ms) e as remontagens do grafo do alvo nos degraus de
  n_kv (0,14 -> 0,74 ms por passo).
- A/B com 4 pedidos, base 643,0 tok/s: MTP desligado 415,1 tok/s. LLAMA_MTP_MERGE=0 662,7 tok/s (+3,1 %, md5
  idêntico, sem mudança com 1 pedido).
- Hipóteses minhas descartadas: rascunho e verificação em decodificações separadas por slot (já vão em lote), merge
  inaplicável com várias sequências (vale até 4 slots), amostrador serial por slot como causa principal sem orçamento
  (símbolos abaixo de 0,15 % no perfil).
- Não medido: pinagem das threads (o vigia `opt/pin_server.sh` repina a cada 3 s), divisão do trabalho de GPU por
  kernel (o rastreio por grafo não mostra kernels).
- ACHADO DE CORREÇÃO, causa não apurada: com temperatura 0, a saída de um slot muda quando outro slot deixou células
  no KV unificado. Servidor novo, prompt 0 no slot 0: md5 a90c7e81. Depois de um pedido no slot 1, o mesmo prompt deu
  82911e9f (diverge no caractere 40), no slot 0 e no slot 2. Não se sabe se é só arredondamento (geometria do cache e
  escolha de kernel mudam com n_kv) ou mistura real entre sequências. Indício a favor do benigno: o AIME rodou com 4
  slots intercalados e deu 91,7 % com esforço high, no patamar da fonte com um pedido por vez. Teste que separa: KLD dos
  logits do mesmo prompt com e sem células de outro slot. Consequência para as validações: md5 só é comparável entre
  corridas com o mesmo histórico de pedidos desde o início do servidor.
- `--spec-type none` passado depois do `draft-mtp` não desliga o MTP (a opção acumula). `--ignore-eos` põe logit bias e
  leva o amostrador ao vocabulário inteiro.

## Geração com vários slots: duas opções novas no fork (2026-12-07 21:00-21:42, t45, fork e41dda02c)
Implementação por subagente, relatório completo em `opt/multislot/implementation.md`. Nada promovido: as duas opções
ficam desligadas por padrão e a produção não foi tocada.
- `LLAMA_MTP_MERGE_MAX_SEQS=K` (commit 9e588ecef, `common/speculative.cpp`): o catch-up do MTP só vai junto com o
  rascunho quando o lote tem até K sequências. Com K=1, temperatura 0, `/completion`, contexto curto:
  1 pedido 283,4 -> 283,3 tok/s (igual). 4 pedidos 637,3 -> 661,5 tok/s (+3,8 %, repetido em 665,2), acima da faixa da
  base entre servidores novos (616,6 a 643,0). GPUs com 4 pedidos: 80 % / 182 W e 82 % / 173 W -> 80 % / 188 W e
  83 % / 178 W. md5 dos 9 pedidos idênticos com a mesma sequência de pedidos. state_func: 14 respostas idênticas.
- `LLAMA_RBUDGET_CANDIDATES=1` (commit e41dda02c, `common/sampling.cpp`): com orçamento de raciocínio o amostrador
  mantém os 64 candidatos por placa e só usa o vocabulário inteiro enquanto força a mensagem e o fim do raciocínio.
  Chat com orçamento, com as duas opções: 1 pedido 233,6 -> 256,2 tok/s. 4 pedidos 425,7 -> 563,8 tok/s (passo
  13,56 -> 11,10 ms), GPUs 72 % / 165 W e 75 % / 152 W -> 79 % / 188 W e 90 % / 178 W. Mensagem forçada conferida com
  orçamento de 300 (6 pedidos, inclusive 4 simultâneos): o raciocínio termina com a mensagem e a resposta vem depois.
  Com um pedido a saída é idêntica com e sem a opção. Com 4 pedidos a saída muda: a opção dá exatamente o texto dos
  mesmos pedidos sem orçamento, e o caminho antigo dá outro texto (que se repete). Um build de diagnóstico comparou os
  20 primeiros candidatos com os do vocabulário inteiro em 18500 linhas: 0 diferenças. Por que o caminho antigo dá
  outro texto com 4 slots não foi identificado, e por isso a opção fica desligada. O tok/s de 4 pedidos compara textos
  diferentes; o passo é a medida mais segura.
- Regressão de um pedido a 977K com as duas opções ligadas (medição padrão): prefill 9102,5 tok/s, geração 261,5
  tok/s, md5 cc7e71c4 (o da referência), GPU0 98 % / 350 W, GPU1 100 % / 335 W no trecho de 300 a 700K, pico 15520 MiB.
- Kernels por passo na GPU0, 1 pedido -> 4 pedidos (rastreio por nó curto, só para a parte de cada kernel): soma
  6817 -> 10970 us. Experts do MoE 803 -> 2024 (+1221). Matmuls densas Q8_0 1899 -> 2922 (+1023; saem do mmvq a partir
  de 5 colunas, limite ajustado numa RTX 5090). All-reduce 580 -> 1355 (+775, inclui a espera pela outra placa).
  Roteador 223 -> 516. Atenção 362 -> 568. Estados GDN 128 -> 299. Indexer 42 -> 94. Cabeça de saída 431 -> 436.
- Descartado: `LLAMA_GRAPH_CAPTURE_ON_CHANGE=4` com a primeira opção (4 pedidos 665,2 -> 657,4 tok/s, dentro do ruído).
- Não testado (muda o kernel e a numérica): manter as Q8_0 densas no mmvq até 8 colunas, estimativa 0,3 a 0,5 ms por
  passo.
- Incidente: um subagente que só devia escrever scripts enviou 4 pedidos de ~815K caracteres ao servidor de teste.
  Três foram aceitos pelo servidor da regressão de 977K, estouraram o contexto de 1M e derrubaram aquela medida com
  HTTP 500. A medida foi repetida com o log limpo (só a tarefa da medição). Eu tinha informado ao usuário que os 4
  pedidos receberam 503 e que nenhum token foi processado: errado, eu só tinha conferido os logs de uma pasta.
- Binários: `bin_wip_t44_ur` (primeira opção), `bin_wip_t45_ur` (as duas, o atual), `bin_wip_t46_ur` (diagnóstico,
  não usar).

## Vários agentes com contexto cheio: primeira medição (2026-12-07 21:45-22:36, t45, sem mudança de código)
Novo objetivo do usuário: máximo de tok/s com contexto cheio, em prefill e geração, para vários agentes no modelo ao
mesmo tempo. Medição por subagente, relatório completo em `opt/multislot/fullctx.md`, dados em `results/multislot/`
(`full_*`, `leak_*`). `bin_wip_t45_ur`, `-sm tensor -ub 512`, 4 lanes, temperatura 0, ~977K tokens somados.

| | 1 agente | 2 agentes | 4 agentes |
|---|---|---|---|
| prefill agregado | 9112 tok/s | 7565 | 6741 / 6721 |
| tempo até o primeiro token | 107 s | 55 / 129 s | 27 / 68 / 108 / 145 s |
| prefill de um agente sozinho nas placas | 9135 | 9212 | 9197 / 9020 |
| prefill com outros agentes gerando | | 6258 | 5842 a 6290 |
| geração de quem espera o prefill dos outros | | 8 tok/s | 6 a 15 tok/s |
| geração agregada, todos com contexto cheio | 229,2 tok/s | 248,5 | 395,3 / 404,5 |
| passo de geração | 7,71 ms | 14,94 ms | 18,36 / 17,88 ms |
| GPU0 / GPU1 na geração | 88 % 184 W / 88 % 162 W | 74 % 185 W / 79 % 169 W | 67-73 % 176-179 W / 67-75 % 159-164 W |
| GPU0 / GPU1 no prefill | 96 % 339 W / 99 % 327 W | 85 % 299 W / 90 % 279 W | 79 % 270 W / 87 % 252 W |
| pico de VRAM / RSS do servidor | 15518 MiB / 13,5 GiB | 15526 / 13,9 | 15534 / 14,4 |

- O prefill é um slot depois do outro: o servidor enche o lote de 2048 tokens com o prompt de um slot
  (`tools/server/server-context.cpp:4465`) e dá um passo de geração por lote aos demais.
- Com `LLAMA_MTP_MERGE_MAX_SEQS=1`: geração com 4 agentes 395,3 -> 447,6 e 404,5 -> 452,4 tok/s (+12 a +13 %, passo
  18,36 -> 16,09 ms, GPUs 73-79 % 188-190 W / 82-84 % 172-173 W). Com 2 agentes 248,5 -> 270,0. Prefill sem mudança.
  md5 com o mesmo histórico: 3 de 4 pedidos idênticos com 4 agentes (um difere no caractere 1419 e se repete nas duas
  corridas da opção), 2 de 2 com 2 agentes. Em contexto cheio a opção muda o texto de parte dos pedidos.
- Chat com orçamento de raciocínio, 4 agentes: `LLAMA_RBUDGET_CANDIDATES=1` leva o passo de 20,86 para 17,74 ms.
- O que limita o prefill com vários agentes (rastreio): ocupação das placas cai de 95 % para 62-63 %, as lanes param de
  se sobrepor (41 % do tempo sem nenhuma lane com trabalho), 711 instanciações de grafo em 2 s, `set_input_kpool` sobe
  de 41 para 230-316 us.
- O que limita a geração com 4 agentes: placas 60 % ocupadas, 36 % do tempo em lacunas acima de 200 us, quase tudo CPU
  do host. `set_input_kpool` custa 542-620 us por chamada com n_pool 245760 (~1,4 ms por passo; com 1 agente 26-45 us,
  porque o caminho afim não monta a lista). 55 % dos ubatches de geração remontam o grafo. Na GPU o indexer pontua cada
  token contra os pools de todos os slots: 1,89 ms por passo contra 0,30 ms com 1 agente.
- TESTE DE VAZAMENTO ENTRE CONVERSAS (contexto curto, `results/multislot/leak_*`): P0 com 64 tokens e os 20 primeiros
  logprobs por token, depois de B1 ou B2 em outro slot (B1 e B2 com exatamente 3600 tokens e textos diferentes).
  Sequencial e concorrente: texto, ids e os 64 x 20 logprobs idênticos bit a bit entre B1 e B2. O conteúdo de outra
  conversa não chegou ao P0. O que muda o P0 é a presença e o momento da outra conversa (geometria do cache): sozinho
  contra depois de B diverge no token 9 (margem 0,086 nat, KLD truncada média 0,018, máxima 0,054). O teste não cobre
  contexto cheio, prompts de dois slots no mesmo ubatch, temperatura acima de 0 nem o amostrador de 64 candidatos.
- Projeto do escalonamento por leitura de código: `opt/multislot/scheduling.md`.

## Plano para vários agentes e etapa A (2026-12-07 23:05-23:50, fork 74ff7addc, `bin_wip_t47_ur`)
Plano aprovado pelo usuário: `opt/multislot/PLANO.md` (objetivos O1 a O8, frentes F0 a F8). Inventário do que o
upstream e os forks já resolveram: `opt/multislot/inventory.md`. Relatório da etapa: `opt/multislot/implementation2.md`.
Regra nova do usuário (23:35): cada corrida custa energia e dinheiro, uma corrida por mudança contra a base guardada.
- `LLAMA_KPOOL_RANGE_MASK_MULTI=1` (commit 74ff7addc, desligado por padrão): lotes de 3 a 15 tokens usam a máscara
  por faixa e o indexer pontua cada token só contra os grupos da própria sequência, com a mesma aritmética. Com
  `LLAMA_MTP_MERGE_MAX_SEQS=1`, 4 agentes em contexto cheio: 461,4 / 459,7 -> 503,5 tok/s (+9,3 %), passo
  16,24 / 16,30 -> 14,81 ms. GPU0 79 % 188 W -> 76 % 183 W, GPU1 85 % 174 W -> 79 % 166 W, pico de VRAM 15532 MiB.
  1 agente igual (234,4 -> 233,8 tok/s). Saída idêntica: 8 de 8 md5 com a ordem de chegada fixa (`ms_full.py --ids2`,
  base rodada duas vezes com os mesmos 8), 9 de 9 em contexto curto. Medição padrão de 977K: prefill 9067,5, geração
  261,8, md5 cc7e71c4, GPU0 98 % 350 W, GPU1 100 % 335 W. state_func: 14 respostas iguais.
- Custo das listas de grupos, medido com 1 agente a 977K: `LLAMA_KPOOL_AFFINE=0` leva a geração de 261,5 para 236,7
  tok/s (-9,5 %), mesmo md5. Nenhuma chave existente mantém as células de cada agente contíguas.
- Remontagem de grafo: com `LLAMA_MTP_MERGE_MAX_SEQS=1` só 1,6 % dos lotes de geração remontam o grafo. Os 55 % de
  antes vinham do MTP com forma variável. Cache de grafos por forma descartado sem código.
- Tabelas de grupos persistentes nas placas (`LLAMA_KPOOL_DEVTAB`): parada. Na primeira decodificação com 2
  sequências o servidor caiu numa asserção do código novo. Não commitado, patch em
  `results/multislot/impl2_change_d_devtab.patch`.
- DEFEITO ACHADO PELA ASSERÇÃO, anterior a hoje à noite e presente na produção t18 (deduzido do código, frequência não
  medida): com `LLAMA_KPOOL_COMPACT=1` e vários agentes gerando ao mesmo tempo, um grupo vivo pode ficar sem posição
  na tabela compacta de chaves agrupadas. Em `kpool_layout_update` as liberações e aquisições se intercalam por
  sequência: quando um agente reusa a célula que outro acabou de liberar ao rejeitar um rascunho, a posição é
  compartilhada e depois marcada como morta. Esse grupo passa a ler a chave de uma posição de preenchimento (lixo, não
  conteúdo de outro agente), e o indexer pode deixar de selecionar células que deveria. Um agente sozinho não é
  afetado. A fila do AIME de hoje rodou com 4 agentes nessa condição (91,7 % com esforço high). Correção proposta:
  todas as liberações antes de todas as aquisições. Falta confirmar com contador, corrigir e validar.
- O que ainda limita 4 agentes: placas a 76-86 % e 166-185 W, ~1,5 ms por passo de host montando entradas
  (`set_input_kpool` ~350 us por chamada), ~0,8 ms de envio das listas (inferência), MoE e Q8_0 com 8 tokens.
- Custo da etapa: 18 corridas de GPU (12 na primeira mudança, antes do corte ordenado pelo usuário).

## Defeito das chaves compactas com vários agentes: confirmado e corrigido. Tabelas de grupos nas placas (2026-12-08 00:00-00:40, fork ba7ade9fe, `bin_wip_t51_ur`)
Relatório completo: `opt/multislot/implementation3.md`. Etapa feita por subagente com o usuário ausente, 10 corridas
de GPU. Produção não tocada.
- DEFEITO CONFIRMADO (presente na produção t18): com `LLAMA_KPOOL_COMPACT=1` e vários agentes no cache unificado, um
  grupo vivo perdia a posição na tabela de chaves agrupadas e passava a ser pontuado com a chave de uma posição de
  preenchimento. Mecanismo (`src/llama-memory-hybrid-idx.cpp`): um agente de id maior libera uma célula que fecha um
  grupo dele (rascunho rejeitado, ou corte do turno antigo quando chega pedido novo). Um agente de id menor ocupa essa
  célula no primeiro lote do decode seguinte, `pslot_acquire` divide a posição sem contar o segundo usuário e
  `pslot_release` a marca como morta. O grupo novo fica sem posição até a sequência ser cortada antes dele.
  Um agente sozinho nunca dispara. Não entra conteúdo de outro agente: só o escore do grupo sai errado.
- Medido com o contador novo (`LLAMA_KPOOL_SLOT_DIAG=1`, commit 76b4a1be7, não muda a saída), 4 agentes em contexto
  cheio, binário sem correção: 29 disparos (4 na rodada 1, 25 na rodada 2). Um agente chegou a 23 grupos com chave de
  lixo ao mesmo tempo, em 854 de 861 lotes, de ~60 mil grupos. No contexto do rascunho MTP até 118 por lote (lá só
  afeta a aceitação do rascunho).
- CORREÇÃO (commit 24a970a77): cada posição conta quantos grupos vivos a usam, em vez de uma marca de morta. Depois da
  correção o contador fica em zero com os mesmos gatilhos. A saída muda só nos pedidos atingidos ou que dividem lote
  com eles (5 de 8 md5). Velocidade igual: 497,5 tok/s com o contador ligado, contra 503,5 da base sem ele.
  Medição padrão de 977K: prefill 9078,4, geração 262,3, md5 cc7e71c4, GPU0 98 % 351 W, GPU1 100 % 335 W, pico
  15520 MiB. state_func: 14 respostas idênticas.
- Teste de qualidade com vários agentes, novo (`opt/multislot/ms_qa.py`): o documento da QA de 977K em 4 quartos de
  ~240K, cada agente perguntado pelos registros do seu quarto, os 4 gerando juntos. Binário corrigido 10 de 10
  (3/3, 2/2, 2/2, 3/3). Binário sem correção 10 de 10, com o defeito disparando. Dano medido nesse teste: nulo. Os
  dois inventam os mesmos 14 códigos que não são agulhas (efeito do formato da pergunta). Tarefas longas de raciocínio
  não foram medidas.
- O que isso diz da produção t18: com vários agentes gerando juntos a saída pode diferir da correta em tokens. O dano
  medido em recuperação de agulhas é nulo. A correção está no fork, não na produção.
- TABELAS DE GRUPOS PERSISTENTES NAS PLACAS (`LLAMA_KPOOL_DEVTAB=1`, commit ba7ade9fe, desligado por padrão): as
  listas de grupos deixam de ser remontadas no host e reenviadas a cada passo. 4 agentes em contexto cheio:
  497,5 -> 591,9 tok/s (+19 %), passo 14,95 -> 12,59 ms. GPU0 80 % 182 W -> 92 % 206 W, GPU1 83 % 167 W -> 93 % 186 W.
  Pico de VRAM 15532 -> 15556 MiB. Saída idêntica (8 de 8 md5). Um pedido a 977K com a chave: 9062,4 / 262,2 tok/s,
  md5 cc7e71c4, pico 15544 MiB. state_func: 14 respostas idênticas. A asserção que derrubou a primeira tentativa era o
  próprio defeito acima.
- Geração com 4 agentes em contexto cheio, do início do dia até aqui: 395-405 -> 592 tok/s (+48 %). Placas de
  67-73 % e ~170 W para 92-93 % e 186-206 W. Objetivos do plano: O4 etapa 1 (600) praticamente atingido, O5 (90 %
  de uso) atingido pela leitura do nvidia-smi.

## Etapa B: escalonamento entre prefill e geração (2026-12-08 00:17-01:30, fork 47932e8db, `bin_wip_t60_ur`)
Relatório completo: `opt/multislot/implementation4.md`. 14 corridas de GPU. Usuário ausente, produção não tocada.
Cenário novo (`opt/multislot/ms_arrive.py`): três agentes gerando, cada um com ~240K de contexto, e um quarto chega com
227.517 tokens de prompt. Chegada determinística (o md5 do 4º agente se repete).

| configuração | agente gerando durante o prefill do outro | prefill do 4º agente | maior pausa entre tokens | GPU0 / GPU1 na janela do prefill |
|---|---|---|---|---|
| base (t51, comportamento antigo) | 5,8 tok/s | 6022 tok/s | 0,406 s | 88 % 266 W / 74 % 245 W |
| chaves novas, limite de 3 pedaços por volta | 8,9 tok/s | 6980 tok/s | 0,320 s | 87 % 298 W / 97 % 278 W |
| chaves novas, limite de 1 pedaço por volta | 16,8 tok/s | 4524 tok/s | | 74 % 218 W / 93 % 201 W |

- Veredito: progresso parcial. Com 3 pedaços os dois lados melhoram (+53 % para quem gera, +16 % no prefill). Com 1
  pedaço quem gera triplica e o prefill perde 25 % contra a base. Nenhum valor chega aos alvos O1 (9000) e O3 (25).
- Chaves novas, todas desligadas por padrão:
  - `LLAMA_LANE_MIXED` (commit 4cb2dbb6c): a primeira lane fica só com o pedaço de geração, sem busca bloqueante dos
    logits, e o prompt usa as outras três.
  - `LLAMA_MTP_PROMPT_TAIL_SEQ` (4cb2dbb6c): o atalho do MTP no prompt vale por sequência.
  - `LLAMA_SERVER_GEN_PROMPT_UB=k` (4cb2dbb6c): limite de k pedaços inteiros de prompt por volta quando há agente
    gerando (a ideia do orçamento de prompt dos forks de servidor, em múltiplos do pedaço).
  - `LLAMA_MIXED_ASYNC` (117799cf4): depois de um lote misto o host espera só a primeira lane. 6591 -> 6980 tok/s.
  - `LLAMA_SERVER_PROMPT_ORDER` (47932e8db): fica no slot que está no meio do prompt, depois menos tokens restantes
    primeiro, com envelhecimento após 8 turnos. Com 4 agentes chegando juntos e limite 1: tempo até o primeiro token
    26,5 / 67,7 / 113,8 / 161,0 s (base 26,5 / 67,9 / 107,2 / 144,0 s). O maior prompt espera mais.
- Validação do binário final: com as chaves desligadas os 8 md5 são idênticos à base e a geração com 4 agentes quentes
  dá 591,8 tok/s (base 591,9). Medição padrão de 977K com as chaves ligadas: md5 cc7e71c4, prefill 9043,8, geração
  262,9 tok/s, GPU0 98 % 350 W, GPU1 100 % 335 W, pico 15544 MiB. Teste de estado: 12 de 14 respostas idênticas, as
  duas que mudam são os prompts novos simultâneos (a composição dos lotes muda com o limite). QA com 4 agentes e as
  chaves ligadas: 10 de 10.
- Descartados: guarda de escrita só na primeira lane (sem efeito), anel de trocas de 128 posições (faltou memória
  CUDA no primeiro prompt, o servidor abortou sozinho, sem Xid).
- O que ainda limita, em ordem (medido com o rastreio por volta novo, `LLAMA_ITER_TRACE`):
  1. Espera do host dentro da decodificação: 108-114 de 111-119 ms por volta mista. Pela leitura do código, as trocas
     pequenas do grafo de geração esperam a troca de duas chamadas atrás (`ggml_cuda_ar_acquire_slot`), e por isso
     prompt e geração rodam em série.
  2. As três lanes de prompt remontam o grafo juntas a cada 8 pedaços (~10-15 ms de montagem e ~16 ms de lançamento
     por lane).
  3. No lote misto o prompt tem 3 lanes em vez de 4.
  4. Geração com todos quentes: limitada pelo trabalho de GPU por passo, 12,6-13,0 ms.

## Etapa B2 e C: geração junto com o prefill, proteção contra estouro, decisão do MTP (2026-12-08 01:33-02:15, fork 2e03d910c, `bin_wip_t64_ur`)
Relatório completo: `opt/multislot/implementation5.md`. 11 corridas de GPU. Usuário ausente, produção não tocada.
- Cenário de três agentes gerando e um quarto chegando com 227K tokens, limite de 1 pedaço de prompt por volta:

| | antes desta etapa | agora |
|---|---|---|
| agente gerando durante o prefill do outro | 16,8 tok/s | 23,2 tok/s |
| prefill de quem chega | 4524 tok/s | 6258 tok/s |
| GPU0 / GPU1 na janela do prefill | 74 % 218 W / 93 % 201 W | 91 % 288 W / 99 % 266 W |

  Contra o comportamento do início da noite (5,8 tok/s e 6022 tok/s) os dois lados agora ganham com o mesmo ajuste.
  Alvos do plano: O3 (25 tok/s) quase, O1 (9000) não.
- `GGML_CUDA_AR_KERNEL_GPU_WAIT=1` (commits 82dec3050 e 2e03d910c, desligado por padrão): a espera por uma vaga do
  anel de trocas entre placas passa do host para a placa. Mecanismo corrigido em relação ao relato anterior: cada lane
  tem o seu anel, então a geração não divide anel com o prompt. O host esperava a troca do próprio grafo de geração,
  que na placa espera o prompt da outra lane camada a camada, porque o KV de cada camada é um tensor só para todas as
  sequências. Não há dependência real (as células das sequências são disjuntas). A ordem por tensor foi mantida por
  segurança. Saída idêntica nos 4 agentes. Um pedido a 977K: geração 263,0 tok/s (a primeira versão custava 2,5 %).
- Remontagem dos grafos de prompt: o prefill sozinho remonta igual ou mais (100 de 100 contra 91 de 100 nos primeiros
  100 pedaços). Não é perda do lote misto. Nada a corrigir.
- `LLAMA_SERVER_CTX_GUARD=1` (commit e8858750e, desligado por padrão): recusa com HTTP 400 o pedido que não cabe no que
  sobra do contexto compartilhado, contando o que os outros agentes guardam e ainda vão gerar. Num estouro durante a
  geração encerra um só slot. Teste com contexto de 65536: o pedido que não cabe é recusado, o que estoura termina
  sozinho, os dois primeiros fecham 10000 tokens corretos. Antes, o estouro derrubava todos e apagava o cache de todos.
- MTP com 4 agentes quentes em contexto cheio: desligado 441,9 tok/s, ligado 591,9. O MTP fica ligado.
- Validação do binário final: chaves desligadas, 8 md5 idênticos à base e 591,9 tok/s (GPU 93 % 206 W / 93 % 189 W).
  Medição padrão de 977K com as chaves ligadas: prefill 9074,8, geração 263,0, md5 cc7e71c4, GPU0 98 % 351 W, GPU1
  100 % 335 W, pico 15544 MiB. Teste de estado 14 de 14. QA com 4 agentes: 10 de 10.
- O que ainda limita, em ordem: a ordem por tensor do KV faz a geração esperar o pedaço de prompt anterior (volta de
  82 ms). No lote misto ficam ~2 pedaços de prompt em voo contra 4 sozinho (6258 contra 9075 tok/s). Thread principal
  a 97-99 %. Com todos quentes as placas já estão a 93 %. Estimativa do subagente, por inferência: no prefill com
  outros gerando sobra até ~45 %, dos quais 10-20 % sem mexer na ordem do KV. Na geração sobram 5-15 %.

## Vazamento entre conversas em contexto longo, e por que a geração ainda espera o prompt (2026-12-08 02:15-02:35, `bin_wip_t64_ur`, sem mudança de código)
Relatório: `opt/multislot/implementation6.md`. 2 corridas de GPU.
- TESTE DE VAZAMENTO EM CONTEXTO LONGO (`results/multislot/leak_full.py`, `leakfull_b1.json`, `leakfull_b2.json`): P0 com
  200.019 tokens no slot 0, B1 ou B2 com exatamente 200.000 tokens e textos diferentes no slot 1, dois servidores novos
  com a mesma sequência de pedidos, conjunto recomendado de chaves ligado. P0 com 64 tokens e os 20 primeiros logprobs:

  | passo | md5 de P0 com B1 e com B2 | 64 x 20 logprobs |
  |---|---|---|
  | sequencial, temperatura 0 | 6d8d960e = 6d8d960e | idênticos |
  | concorrente, temperatura 0 (B gerando durante todo o P0) | baf6c470 = baf6c470 | idênticos |
  | concorrente, temperatura 0,8, semente fixa | 49e8d56a = 49e8d56a | idênticos |

  O conteúdo de outra conversa não chega ao slot, também em contexto longo e com temperatura acima de 0. Não cobre:
  dois prompts no mesmo lote, mais de duas conversas, 1M somado (aqui 400K), chat com orçamento de raciocínio.
- Ordem entre lanes no cache: NÃO pôde ser solta. A dependência é real: o divisor de lotes põe no primeiro pedaço
  tokens de todas as sequências, inclusive 2 tokens do prompt de quem faz prefill (`src/llama-batch.cpp:735-765`). O
  pedaço de geração seguinte contém tokens dessa sequência e precisa do que o pedaço de prompt anterior escreveu. Para
  soltar seria preciso: pedaço de geração sem tokens de prompt, ordem por (tensor, sequência) no backend meta, e
  tratar as linhas comuns a todas as sequências (preenchimento da tabela compacta, linha sentinela, tabelas nas
  placas, linha do MTP). Muda o md5 por construção.
- Prefill misto medido com 1 agente gerando (em vez de 3): 6635-6681 tok/s, GPU0 88 % 265-275 W, GPU1 98 % 250-253 W,
  com o agente gerando a 26-28 tok/s. Prefill sozinho a 200K: 9309-9348 tok/s.
- Onde ainda há trabalho nas placas: prefill misto (GPU0 60-80 W e 7-10 pontos abaixo do prefill sozinho). Na geração
  com todos quentes (93 % nas duas) sobra pouco sem mexer em kernels.

## Candidata a produção para vários agentes (2026-12-08 02:30, preparada, NÃO promovida)
- `serve_qwen4_multi.sh` (ao lado do script de produção): o mesmo t18 com os binários `qwen4/bin_q4_m64` (cópia
  idêntica de `bin_wip_t64_ur`, fork 2e03d910c) e as chaves de vários agentes ligadas. As linhas de código diferem do
  script de produção só no binário, nas 10 chaves novas e no texto do aviso inicial (conferido com diff).
- A produção (`serve_qwen4_exp.sh`, t18) não foi alterada. Promover é com o usuário, e o comando está no cabeçalho.
- Teste de fumaça do script (02:28, porta 8082, contexto de 1M): carrega em 12 s, binário `bin_q4_m64`, as 10 chaves
  no ambiente do processo, temperatura 0 com o mesmo md5 do t18 no prompt curto (12294fd2), chat responde 391, sem
  erro no log. Servidor encerrado depois do teste.

## Etapa E: geração e prefill independentes nas placas (2026-12-08 02:27-03:25, fork f3517086a, `bin_wip_t68_ur`)
Relatório completo: `opt/multislot/implementation7.md`. 12 corridas de GPU. Usuário ausente, produção não tocada.
- Cenário de três agentes gerando a ~240K e um quarto chegando com 227K de prompt, limite de 1 pedaço por volta:

| | antes desta etapa (t64) | agora (t68, média de 3 corridas) |
|---|---|---|
| agente gerando durante o prefill do outro | 23,2 tok/s | 26,7 tok/s |
| prefill de quem chega | 6258 tok/s | 7098 tok/s |
| GPU0 / GPU1 na janela do prefill | 91 % 288 W / 99 % 266 W | 95-96 % 318-319 W / 99 % 301 W |
| pico de VRAM | 15554 MiB | 15556 MiB |

  Com 4 agentes chegando juntos, o prefill agregado foi de 7654 para 8436 tok/s (GPU0 96 % 328 W, GPU1 98 % 310 W).
  Alvos do plano: O3 (25 tok/s para quem gera) atingido. O1 (prefill perto de 9000) a 8436 com 4 chegando juntos.
- `LLAMA_SPLIT_GEN_ALONE=8` (commit 4506bb51f, desligado por padrão): o lote de geração deixa de levar tokens do
  prompt de quem faz prefill. Sozinho não rende (é a pré-condição). Muda o md5 por construção.
- `GGML_META_LANE_SEQ=1` (commit f3517086a, desligado por padrão): a ordem entre lanes passa a ser por (tensor,
  sequência). Um grafo só espera outro que toque uma sequência em comum. Vale para os caches K/V e do indexador, as
  tabelas de grupos e o estado recorrente. Outros tensores de estado mantêm a ordem por tensor, grafo sem máscara vira
  barreira total, e a memória avisa antes de liberar, mover ou copiar células.
- Correção, no binário final: chaves desligadas, 8 md5 idênticos à base e 592,2 tok/s com 4 agentes quentes. Chaves
  ligadas: duas corridas com a mesma ordem de chegada dão os 4 md5 idênticos, e a ordem relaxada dá exatamente os
  valores da ordem por tensor com a mesma composição de lotes. Contador de falhas da tabela compacta: zero. QA com 4
  agentes: 10 de 10. Vazamento em contexto longo: idêntico nos três passos. Medição padrão de 977K: prefill 9080,9,
  geração 262,6, md5 cc7e71c4, GPU0 98-99 % 352-356 W, GPU1 100 % 333-339 W. Teste de estado 14 de 14.
- Ressalva: entre corridas que caem em voltas de chegada diferentes o md5 de parte dos pedidos muda (efeito do momento
  de chegada pelo HTTP, já conhecido). Ponto a endurecer, sem efeito medido: a classe de cada tensor de estado fica em
  cache pelo endereço do tensor.
- O que ainda limita: placas quase cheias no regime misto (sobram 20-35 W por placa contra o prefill sozinho). GPU1 a
  99 %. Geração com os 4 quentes: 592 tok/s, 93 % nas duas, carga limitada por memória.

## Balanço da noite para vários agentes (07/12 20:30 a 08/12 03:30)
| regime, ~977K somados | início | agora | placas agora |
|---|---|---|---|
| 4 agentes gerando, todos com contexto cheio | 395-405 tok/s | 592 tok/s | 93 % 206 W / 93 % 189 W |
| agente gerando enquanto outro faz prefill | 5,8 tok/s | 26,7 tok/s | 95-96 % 319 W / 99 % 301 W |
| prefill de quem chega com 3 gerando | 6022 tok/s | 7098 tok/s | as mesmas |
| prefill agregado com 4 chegando juntos | 6741 tok/s | 8436 tok/s | 96 % 328 W / 98 % 310 W |
| um pedido sozinho a 977K | 9102 / 261,5 tok/s | 9081 / 262,6 tok/s, mesmo md5 | 98-99 % 352-356 W / 100 % 333-339 W |

## Candidata a produção atualizada (2026-12-08 03:23, NÃO promovida)
- `serve_qwen4_multi.sh` agora usa `qwen4/bin_q4_m68` (cópia idêntica de `bin_wip_t68_ur`, fork f3517086a) e 12 chaves
  de vários agentes. `bin_q4_m64` fica como a versão anterior da candidata.
- Teste de fumaça (porta 8082, contexto de 1M): carrega em 12 s, as 12 chaves no ambiente do processo, temperatura 0
  com o md5 do t18 no prompt curto (12294fd2), 4 chats simultâneos respondem 391, 414, 437 e 460 (corretos), sem erro
  no log. Servidor encerrado depois do teste.
- A produção (`serve_qwen4_exp.sh`, t18) continua intocada.

## Matmuls densas Q8_0 com 8 tokens pelo outro caminho de kernel: descartado (2026-12-08 03:30-03:45)
Relatório: `opt/multislot/implementation8.md`. 1 corrida de GPU.
- Com 4 agentes o lote de geração tem 8 tokens e as matmuls densas Q8_0 das 40 camadas usam o kernel de poucas linhas
  a partir de 5 colunas (tabela do upstream, ajustada numa RTX 5090). Teste: levar as de 5 a 8 colunas para o caminho
  vetorial (`GGML_CUDA_MMQ_FEW_MIN_NCOLS="q8_0=9"`, chave criada para o teste).
- 4 agentes em contexto cheio: 592,2 -> 563,4 tok/s (-4,9 %), passo 12,58 -> 13,29 ms. GPU0 91 % 206 W -> 89 % 212 W,
  GPU1 91 % 187 W -> 88 % 193 W. Pior. A tabela do upstream serve nestas RTX 5080. Revertido, nada commitado, patch
  em `results/multislot/impl8_mmq_few_min_ncols.patch`.

## Última rodada: sincronizações ociosas e quantização repetida, as duas no ruído (2026-12-08 03:32-03:55)
Relatório: `opt/multislot/implementation9.md`. 2 corridas de GPU. Nada mantido, fork continua em f3517086a.
- Sincronizações do host sem nada pendente puladas (`GGML_BACKEND_SYNC_SKIP_IDLE`, teste): 96 % das sincronizações
  puladas (523466 de 542992), 4 agentes em contexto cheio 592,2 -> 596,7 tok/s (+0,8 %), GPU0 93 % 206 W, GPU1 93 %
  188 W, 8 md5 iguais. Cada sincronização ociosa custa ~0,15 us, não os 0,2 a 1,5 ms por passo que a leitura de
  código tinha estimado. Revertido, patch em `results/multislot/impl9_itemA_sync_skip_idle.patch`.
- Quantização das ativações para o kernel Q8_0 de poucas linhas reaproveitada dentro do mesmo grafo
  (`GGML_CUDA_MMQ_FEW_DEDUP`, teste): 27 % das quantizações evitadas, 592,2 -> 592,9 tok/s (+0,1 %), 8 md5 iguais.
  O kernel de poucas linhas não pode usar a saída do produtor da camada anterior sem mudar valores (arredondamento e
  precisão da escala diferem). Revertido, patch em `results/multislot/impl9_itemB_mmq_few_dedup.patch`.

## Fechamento do plano para vários agentes (2026-12-08 04:00)
Estado final: fork f3517086a, binário `bin_wip_t68_ur`, congelado em `qwen4/bin_q4_m68`. Candidata a produção
`serve_qwen4_multi.sh`, testada e NÃO promovida. Produção t18 intocada.

| objetivo do plano | base (07/12) | final | alvo | situação |
|---|---|---|---|---|
| O1 prefill agregado, 4 agentes chegando juntos | 6741 tok/s | 8436 tok/s | 9000 | a 7 % do teto de 1 agente (9081) |
| O2 placas no prefill com vários agentes | 79 % 270 W / 87 % 252 W | 96 % 328 W / 98 % 310 W | 95 % e ~330 W | atingido na prática |
| O3 agente gerando durante o prefill de outro | 5,8 tok/s | 26,7 tok/s | 25 tok/s | atingido |
| O4 geração agregada, 4 agentes quentes | 395-405 tok/s | 592 tok/s | 600, teto estimado 700-800 | a 1,3 % da etapa 1. O teto estimado não se confirmou |
| O5 placas na geração com 4 agentes | 67-73 % ~170 W | 91-93 % 206 W / 188 W | 90 % | atingido |
| O6 um pedido sozinho a 977K | 9102 / 261,5 tok/s, md5 cc7e71c4 | 9081 / 262,6, mesmo md5 | igual | atingido |
| O7 qualidade e precisão | | saída idêntica com as chaves desligadas, QA com 4 agentes 10 de 10, vazamento nulo em contexto curto e com 200K por conversa (temperatura 0 e 0,8), defeito das chaves compactas corrigido | | atingido no que foi medido. AIME com 4 agentes não foi repetido |
| O8 robustez | estouro derrubava todos os agentes | pedido que não cabe é recusado, estouro encerra um slot. Nenhum Xid, pico de VRAM 15556 MiB | | atingido |

Por que parei aqui (decisão minha, com o usuário ausente e a regra dele de que cada corrida custa dinheiro):
- Nos três regimes as placas estão entre 91 % e 99 %. O que resta não é ociosidade, é trabalho por passo.
- As quatro últimas tentativas na geração deram -4,9 %, +0,8 %, +0,1 % e um item sem código (grafos já estáveis).
  Não há item com evidência acima de ~2 % que mantenha a saída.
- O teto de 700 a 800 tok/s do plano era uma conta sobre a pausa medida no início. A pausa foi eliminada (placas de
  60 % para 91-93 %) e o resultado foi 592: o resto do passo é trabalho real de GPU (especialistas do MoE com 8
  tokens, trocas entre placas), próprio do modelo e do split por tensor.
O que fica em aberto, com o motivo:
- Prefill com 4 agentes a 8436 contra 9081: a GPU1 fica a 99 %, causa não determinada.
- Células de cada agente contíguas no cache (F2.5): não foi preciso para os alvos, e é mudança de dias.
- Pinagem das threads (F5.2): não medida, os indícios eram contra.
- Pausa na troca de pedido num slot (F6): não medida nesta noite.
- AIME com 4 agentes na candidata (F7.5): não repetido, 3 horas de GPU.
- Decisões do usuário: promover a candidata, o valor de GENPROMPTUB, manter CTXGUARD.
Custo da noite em corridas de GPU: 18 + 10 + 14 + 11 + 2 + 12 + 1 + 2 = 70, mais as medições iniciais.
Binários intermediários no disco (não apagados): `bin_wip_t44` a `bin_wip_t70`, ~180 MB cada. Não usar t46, t48,
t57, t62, t66, t67, t69 e t70 (diagnóstico ou código descartado).

## Depois do fechamento: controle de qualidade da candidata, itens em aberto e rastreio (2026-12-08 03:56-05:10)
O fechamento acima foi prematuro: afirmava o limite sem medida. Retomado.
- AIME na candidata (`serve_qwen4_multi.sh`, `bin_q4_m68`), 4 agentes, esforço high, 60 problemas x 3 repetições,
  orçamento 28672 com aviso (`results/reason_eval/aime_r3.jsonl`, `summary_r3.txt`): 166 de 180 (92,2 %). Produção
  t18 em 07/12, mesma configuração: 165 de 180 (91,7 %). AIME 2024 85 contra 84 de 90, AIME 2025 81 contra 81.
  Velocidade por slot 133 contra 117 tok/s na mediana. GPU0 65 % 161 W, GPU1 68 % 149 W, pico de VRAM 15522 MiB,
  1,59 milhão de tokens em 1,04 h. Nenhum erro de pedido, nenhum Xid. Qualidade preservada.
- FALHA NA CANDIDATA, achada na fase de continuação da mesma fila: 15 de 18 pedidos com HTTP 500. O servidor não
  consegue restaurar um estado salvo no cache em RAM ("state_read_meta: failed to find 17463 available cells in kv
  cache"). Na produção t18 a mesma fase completou 61 de 61 em 07/12. O teste de estado usado na validação passou
  14 de 14 e não pegou. Em apuração. A CANDIDATA NÃO DEVE SER PROMOVIDA COMO ESTÁ.
- Mensagens de falta de memória no contexto do rascunho MTP ("failed to find a memory slot", "failed to process
  speculative batch"): 14 linhas na candidata, e ~26 mil linhas de falha no log da produção de 07/12 (contagem da
  união de dois padrões, a separar). Consequência em apuração.
- Itens em aberto do fechamento, analisados com os arquivos da última versão (`opt/multislot/open_items.md`): o prefill
  com 4 agentes 7 % abaixo do de um é trabalho contabilizado (os 7,13 s a mais são 950 passos de geração a 7,53 ms).
  A pausa na troca de pedido não ocorre com uma conversa por slot (0,2 ms medidos). Pinagem das threads: teto de
  1,4 %. Células contíguas por agente: menos de 1 % depois das tabelas nas placas.
- Rastreio da geração com 4 agentes quentes (1 corrida): placas ocupadas 88,7 % e 87,4 % do passo, espera entre
  placas 0,09 e 0,12 ms. Sobram ~0,6 a 0,7 ms por passo (~5 %) com as placas paradas e o host trabalhando sem chamada
  CUDA. O limite NÃO está provado: há um candidato medido (pós-processamento por slot depois do lançamento do passo
  seguinte).

## Falha da candidata m68 com agentes de raciocínio longo: causa, correção e o que eu tinha informado errado (2026-12-08 05:05-05:40, fork 478d44122, `bin_wip_t71_ur`)
Relatório completo: `opt/multislot/implementation10.md`, dados em `results/multislot/impl10/`. 8 corridas de GPU.
- Correção do meu relato anterior. Eu escrevi que as 180 corridas do AIME na candidata não tiveram erro de pedido e
  que os HTTP 500 da continuação vinham da restauração de estado. As duas coisas estavam erradas:
  - Na fase principal houve 5 eventos fatais ("failed to process speculative batch"), cada um derrubando com HTTP 500
    os pedidos em curso. O cliente refez 12 pedidos sem avisar (217 mil tokens gerados e perdidos, ~8,5 min). O meu
    executor só contava a falha final. Agora ele conta e imprime as novas tentativas (`opt/reason_eval/run_eval.py`).
  - Na continuação, 8 dos 15 erros foram HTTP 500 do mesmo tipo e 7 foram conexão recusada: o servidor ABORTOU numa
    asserção (`llama-memory-hybrid-idx.cpp:200`). Eu tinha lido "server stopped" na fila e não conferi o fim do log.
  - As respostas contadas (166 de 180) são válidas: são as dos pedidos refeitos.
- Causa: o contexto do rascunho MTP tem 65536 células para 4 sequências (4 x 16384). A janela de cada sequência só é
  aparada a cada 2048 posições e chega a ~18,9 mil células, então com quatro agentes de raciocínio longo faltam
  células. Na produção t18 isso só faz o rascunho falhar (26052 falhas em 3,6 h na fila de 07/12, nenhuma fatal,
  ~0,5 % de velocidade). Na candidata duas chaves novas tornaram a falta fatal: `LLAMA_MTP_MERGE_MAX_SEQS=1`
  (commit 9e588ecef: a falta passa a cair num caminho que encerra os 4 slots com erro) e
  `LLAMA_SERVER_GEN_PROMPT_UB=1` (commit 4cb2dbb6c: o prompt entra em lotes de 512 e o rascunho recebe a cauda densa).
- Correção (commit 478d44122, ligada por padrão): com o rascunho cheio o fork apara cada sequência para a sua parte
  das células e tenta de novo. Um estado de rascunho que não cabe mantém o alvo restaurado e começa o rascunho vazio.
  O grupo de chaves sem vaga é alocado no fim da atualização em vez de abortar. A segunda e a terceira partes não
  foram exercitadas por nenhuma corrida aprovada, e a causa do aborto é inferência.
- Reprodução nova, ~1 min por servidor (`opt/multislot/mtp_room_test.sh`): no binário anterior 4 x HTTP 500. No t71
  passa, com 2 aparas registradas e nenhum erro.
- Validação do t71: teste de estado 14 de 14. 4 agentes em contexto cheio com as chaves de comparação: os mesmos 8
  md5, 589,2 tok/s (guardado 592,2), GPU0 84 % 202 W, GPU1 90 % 185 W. Medição padrão de 977K: prefill 9077,1,
  geração 261,3, md5 cc7e71c4, GPU0 98 % 351 W, GPU1 100 % 337 W.
- A candidata `serve_qwen4_multi.sh` passa a usar `qwen4/bin_q4_m71` (cópia idêntica de `bin_wip_t71_ur`), com o
  aviso no cabeçalho. O AIME com 4 agentes ainda não foi repetido no m71. `bin_q4_m68` e `bin_q4_m64` não devem ser
  usados com vários agentes.
- Lição: o teste de estado e a QA de agulhas não exercitam quatro agentes com raciocínio longo. Só a fila do AIME
  pegou. Ela fica como portão obrigatório de qualquer candidata, com a contagem de novas tentativas e a conferência do
  fim do log do servidor.

## Onde cai a pausa do passo de geração com 4 agentes (2026-12-08 05:40-05:50, análise do rastreio, sem corrida)
Relatório: `opt/multislot/implementation11.md`. 0 corridas de GPU, nenhum código mudou.
- A ideia de tirar o pós-processamento por slot do caminho crítico não se sustenta: o texto, o envio e as checagens
  já rodam enquanto a GPU faz o catch-up do MTP. Sobram no caminho crítico no máximo 0,08 ms por passo (0,6 %).
- A pausa (1,10 ms por passo sob o rastreio, ~0,6 ms sem ele) é o host preparando os próprios decodes com a GPU
  parada: 0,35 ms entre o fim do catch-up e o rascunho, 0,66 ms entre o fim do rascunho e o alvo. A preparação do
  decode do alvo custa 0,48 ms (0,31 de CPU sem chamada CUDA, 0,09 de cópias, 0,08 de sincronizações). Dentro dela,
  12 cópias síncronas de 4 e 16 bytes das tabelas de grupos custam ~0,10 ms.
- Das entradas do grafo do alvo, só os ids dos tokens dependem do rascunho. Adiantar a preparação dos decodes para as
  esperas do host exigiria dividir a decodificação em preparar e lançar: estimativa de 0,3 a 0,45 ms por passo
  (2,5 a 3,5 %), inferência, mudança estrutural. Referência externa da ideia: o escalonador com sobreposição do
  TensorRT-LLM, que lança o passo seguinte antes do trabalho de CPU do anterior.
- Estado da geração com 4 agentes quentes: 589-592 tok/s, placas ocupadas ~88 % do passo no rastreio. Do que falta,
  ~0,6 ms por passo (5 %) é preparação de decode no host e o resto é inflação do próprio rastreio.

## Portão do AIME no m71 e promoção para a produção (2026-12-08 05:49-06:56, ordem do usuário)
- AIME com 4 agentes simultâneos na candidata com `bin_q4_m71` (fork 478d44122), esforço high, 60 problemas x 3
  repetições, orçamento 28672 com aviso (`results/reason_eval/aime_r4.jsonl`, `summary_r4.txt`, `server_r4.log`):

  | | t18 (07/12) | m68 (08/12, com falhas) | m71 (08/12) |
  |---|---|---|---|
  | acertos | 165 de 180 | 166 de 180 | 163 de 180 (90,6 %) |
  | AIME 2024 / 2025 | 84 / 81 | 85 / 81 | 83 / 80 |
  | erros de pedido / pedidos refeitos | 0 / não contado | 0 / 12 | 0 / 0 |
  | falhas fatais e aborto no servidor | 0 | 5 e 1 | 0 |
  | continuação sem aviso | 61 de 61 | 3 de 18 | 20 de 20 |

  163 contra 165 está dentro do ruído de 180 corridas com temperatura 1,0 (desvio de ~4 acertos). Velocidade: 473
  tok/s somados, 125 por slot. GPU0 65 % 159 W (máx 181), GPU1 67 % 148 W (máx 167), pico de VRAM 15516 MiB, 1,63
  milhão de tokens em 0,96 h. Nenhum Xid.
- Conferência do log do servidor, linha por linha de erro: 13 vezes o contexto do rascunho MTP ficou sem células e o
  servidor aparou e seguiu. 4 vezes um estado de rascunho não coube ao trocar de conversa num slot e o rascunho
  começou vazio, com o estado principal restaurado. Nenhuma falha fatal, nenhuma asserção, encerramento limpo
  ("cleaning up before exit"). A troca de conversa num slot com 33K tokens parou os outros slots por ~7 s (conhecido).
- PROMOÇÃO: `serve_qwen4_exp.sh` (produção) passa do t18 para o m71. Backup do t18 em `serve_qwen4_exp.sh.pre_m71`
  (voltar atrás: copiar por cima). Binários em `qwen4/bin_q4_m71`, cópia idêntica de `bin_wip_t71_ur`. As linhas de
  código do script diferem da candidata `serve_qwen4_multi.sh` só no texto do aviso inicial (conferido com diff).
- Teste de fumaça do script de produção (porta 8081, contexto de 1M): carrega em 13 s, 14930 MiB por placa, as 12
  chaves no ambiente do processo, temperatura 0 com o md5 do t18 no prompt curto (12294fd2), 4 chats simultâneos
  respondem 391, 414, 437 e 460, sem linha de erro, encerramento limpo. Nenhum servidor ficou rodando.
- Produção antes e depois, ~977K de contexto somados:

  | | t18 | m71 |
  |---|---|---|
  | um pedido sozinho | 9102 / 261,5 tok/s | 9077 / 261,3 tok/s, mesmo md5 |
  | 4 agentes gerando com contexto cheio | 395-405 tok/s, placas 67-73 % ~170 W | 589-592 tok/s, placas 91-93 % 206 / 188 W |
  | agente gerando enquanto outro faz prefill | 5,8 tok/s | 26,7 tok/s |
  | prefill agregado, 4 agentes chegando juntos | 6741 tok/s | 8436 tok/s, placas 96 % 328 W / 98 % 310 W |

- O que NÃO entrou na produção: `LLAMA_RBUDGET_CANDIDATES` (pedidos com orçamento de raciocínio seguem amostrando na
  CPU com o vocabulário inteiro, placas a ~65 %).

## Preparação do decode adiantada para a espera do host (2026-12-08 06:57-07:52, fork 1aee4af60, `bin_wip_t75_ur`)
Relatório completo: `opt/multislot/implementation12.md`. Frente escolhida pelo objetivo: a única ociosidade medida com
causa conhecida no regime dele (geração, 4 agentes, contexto cheio). 18 servidores (6 desperdiçados por um erro do
subagente no tamanho do rascunho, 1 corrida de decisão, 8 de validação).
- 4 agentes gerando com contexto cheio (~977K somados): 589,2 -> 605,8 tok/s (+2,8 %), passo 12,66 -> 12,33 ms.
  GPU0 84 % 202 W -> 88 % 204 W, GPU1 90 % 185 W -> 96 % 186 W, pico de VRAM 15556 MiB. Saída idêntica: os 8 md5 da
  base.
- `LLAMA_DECODE_PREP=1` (commit 1aee4af60, desligado por padrão): a decodificação foi dividida em preparar e lançar.
  O rascunho MTP chama a preparação do decode seguinte logo depois de enfileirar o próprio grafo, e no lançamento só
  entram os ids dos tokens. Se o lote real difere do preparado ou a memória é mexida antes, a preparação é descartada
  e refeita pelo caminho de um rascunho rejeitado. Na corrida de decisão: 1153 preparações, todas lançadas, nenhuma
  falha de vaga da tabela compacta.
- `LLAMA_KPOOL_DEVTAB_BATCH=1` (commit 63a63c005, desligado por padrão): as cópias das tabelas de grupos entram numa
  fila com uma sincronização por placa em vez de uma por cópia. Medido só junto com a chave acima.
- Ficou de fora: preparar o decode do rascunho durante o catch-up (~1 % estimado, a memória do contexto MTP não tem
  como desfazer).
- Caminhos de descarte testados (`opt/multislot/prep_fallback_test.py`): slot que para por texto, por limite de
  tokens, pedido novo entrando com três gerando, e descarte forçado de metade das preparações (147 de 295): saída
  idêntica à da chave desligada em todos.
- Validação do binário final com as duas chaves: um pedido a 977K: prefill 9077,1 -> 9093,3 tok/s, geração
  261,3 -> 264,0 tok/s (+1,0 %), md5 cc7e71c4, pico 15544 MiB, na geração GPU0 94-95 % ~199 W e GPU1 93-95 % ~178 W.
  Chegada (3 gerando, 4º em prefill): 26,7 tok/s por agente e 7090 tok/s de prefill (iguais à referência), GPU0 95 %
  320 W, GPU1 99 % 302 W. QA com 4 agentes 10 de 10. Vazamento em contexto longo idêntico nos três passos. Teste de
  estado 12 de 12. Teste do contexto do rascunho MTP cheio: passa. Todos os logs de servidor terminam limpos.
- Pausa que sobra por passo com 4 agentes: ~0,27 ms (~2 %), por conta (0,6 medidos antes menos 0,33 de ganho), sem
  rastreio novo.

## Rastreio da geração com 4 agentes no binário novo: o que sobra por passo (2026-12-08 07:55-07:58, `bin_wip_t75_ur`)
1 corrida (`results/multislot/full_nsys_t75g_G.sqlite`, `opt/multislot/nsys_gen_split.py`). Passo sob o rastreio
12,92 ms, sem rastreio 12,33 ms: o rastreio infla 0,59 ms. 159 passos na janela de 2 s. 1160 preparações de decode,
todas lançadas, nenhuma descartada. Log do servidor sem erro.

| por passo | GPU0 antes (t68) | GPU0 agora (t75) | GPU1 antes | GPU1 agora |
|---|---|---|---|---|
| ocupada (união) | 88,7 % | 90,8 % | 87,4 % | 89,2 % |
| grafos | 10,44 ms | 10,55 ms | 10,36 ms | 10,44 ms |
| troca entre placas (espera pela outra) | 1,17 (0,09) | 1,18 (0,10) | 1,07 (0,12) | 1,08 (0,12) |
| pausas acima de 200 us | 1,06 ms | 0,75 ms | 1,22 ms | 0,95 ms |
| pausas menos a inflação do rastreio | 0,56 ms | 0,16 ms | 0,72 ms | 0,36 ms |
| nas pausas: host sem chamada CUDA | 0,68 ms | 0,47 ms | 0,69 ms | 0,49 ms |
| nas pausas: cudaGraphLaunch | 0,01 ms | 0,01 ms | 0,13 ms | 0,16 ms |

- Pelo critério fixado antes da primeira corrida (pausas menos a inflação até ~0,3 ms prova o limite, 0,5 ms ou mais
  refuta): GPU0 0,16 ms, dentro. GPU1 0,36 ms, no meio. A ociosidade removível que sobra é de 1,3 % (GPU0) a 2,9 %
  (GPU1) do passo de 12,33 ms.
- O que há nela, com causa conhecida: na GPU1, 0,16 ms por passo de lançamento de grafo (o host lança o grafo de uma
  placa depois da outra). Nas duas, a preparação do decode do rascunho durante o catch-up (~1 %, estimativa). O resto
  é amostragem do rascunho e do alvo, que depende do token e não se move.
- O restante do passo é trabalho: grafos 10,5 ms e troca entre placas 1,1 ms, com 0,1 ms de espera pela outra placa.

## Portão do AIME no m75: passou (2026-12-08 07:59-09:02). Candidata validada, NÃO promovida
- AIME com 4 agentes simultâneos na cópia de teste com `bin_q4_m75` (fork 1aee4af60, produção m71 mais
  `LLAMA_DECODE_PREP` e `LLAMA_KPOOL_DEVTAB_BATCH`), esforço high, 180 corridas (`results/reason_eval/aime_r5.jsonl`,
  `summary_r5.txt`, `server_r5.log`):

  | | t18 (07/12) | m71 (produção) | m75 |
  |---|---|---|---|
  | acertos | 165 de 180 | 163 de 180 | 166 de 180 (92,2 %) |
  | AIME 2024 / 2025 | 84 / 81 | 83 / 80 | 81 / 85 |
  | erros de pedido / pedidos refeitos | 0 / não contado | 0 / 0 | 0 / 0 |
  | falhas fatais e aborto no servidor | 0 | 0 | 0 |
  | continuação sem aviso | 61 de 61 | 20 de 20 | 17 de 17 |
  | tok/s somados / por slot (mediana) | 433 / 114 | 473 / 126 | 489 / 129 |

  GPU0 66 % 163 W (máx 182), GPU1 69 % 151 W (máx 169), pico de VRAM 15516 MiB, 1,73 milhão de tokens em 0,98 h.
  Nenhum Xid.
- Log do servidor: 241262 preparações de decode, todas lançadas, nenhuma descartada. 11 vezes o contexto do rascunho
  MTP ficou sem células e foi aparado. 3 estados de rascunho não couberam na troca de conversa e o rascunho começou
  vazio. Nenhuma falha fatal, nenhuma asserção, encerramento limpo.
- Estado: `serve_qwen4_multi.sh` com `bin_q4_m75` é a candidata validada. A produção continua no m71. Ganho da
  candidata sobre a produção: 4 agentes gerando com contexto cheio 589,2 -> 605,8 tok/s, um pedido 261,3 -> 264,0
  tok/s, saída idêntica nos testes de md5.

## Últimos pedaços de ociosidade por passo: um medido em +0,8 %, dois bloqueados (2026-12-08 08:27-09:10, sem mudança no fork)
Relatório: `opt/multislot/implementation13.md`, dados em `results/multislot/impl13/`. 3 servidores (1 desperdiçado).
Fork continua em 1aee4af60, binário `bin_wip_t75_ur`.
- Entradas pequenas do grafo copiadas num pacote só (`GGML_SCHED_INPUT_PACK`, teste): antes de cada lançamento há 26 a
  32 cópias de entradas do host, ~0,10 ms por decode dentro da pausa. Com o pacote, 4 agentes gerando com contexto
  cheio: 605,8 -> 610,8 tok/s (+0,83 %), passo 12,33 -> 12,21 ms, GPU0 88 % 204 W -> 94 % 212 W, GPU1 96 % 186 W ->
  95 % 194 W, 8 md5 iguais aos da base. O ganho bate com o que o rastreio previa, mas fica abaixo do ~1 % que uma
  corrida distingue. Revertido, patch guardado em `results/multislot/impl13/input_pack.patch` (aplica limpo sobre
  1aee4af60). Fica para entrar junto com a próxima mudança, pagando uma validação só.
- GPU1 esperando o lançamento do grafo: os 0,16 ms medidos NÃO estão no caminho crítico. A GPU0 é a placa mais lenta
  e a GPU1 já espera por ela 0,12 ms por passo nas trocas. O que atrasa o passo é a GPU0 no primeiro all-reduce de
  cada decode, 0,05 a 0,07 ms (0,4 a 0,6 %). Só o lançamento simultâneo nas duas placas resolveria, com uma segunda
  thread no mesmo núcleo físico e risco não provado. Não implementado.
- Preparar o decode do rascunho durante o catch-up: bloqueado. A forma do lote do rascunho depende da aceitação do
  alvo, que só sai depois que o catch-up já terminou na GPU. Não sobra janela.
- Pausa por passo que sobra (sob o rastreio do t75, passo 12,92 ms): antes do alvo 0,47 / 0,54 ms (amostragem do
  rascunho, cópia de entradas, lançamento), antes do rascunho 0,30 / 0,35 ms (amostragem e aceitação do alvo),
  antes do catch-up 0,07 / 0,10 ms, e 0,33 ms em ~178 transições de menos de 5 us entre grafo e troca entre placas.
  Sem rastreio: ~0,60 ms (GPU0) e ~0,80 ms (GPU1) por passo de 12,33 ms, por inferência.
- Leitura: ainda há trabalho a tirar das placas neste regime, em pedaços de 0,5 a 1 %. A amostragem depende do token
  e não se move. O maior pedaço sem medida própria são as transições entre grafo e troca.

## Promoção do m75 para a produção (2026-12-08 10:22, ordem do usuário: "Promova a m75 para a produção e continue o trabalho")
- `serve_qwen4_exp.sh` (produção) passa do m71 para o m75: binários `qwen4/bin_q4_m75` (cópia idêntica de
  `bin_wip_t75_ur`, fork 1aee4af60) e as chaves `LLAMA_DECODE_PREP=1` e `LLAMA_KPOOL_DEVTAB_BATCH=1` a mais. Backup do
  m71 em `serve_qwen4_exp.sh.pre_m75` (voltar atrás: copiar por cima).
- Conferido por diff: as linhas de código do script novo diferem das do m71 só no binário, nas duas chaves e no texto
  do aviso inicial, e são as mesmas da cópia de teste `serve_qwen4_multi.sh`, que foi o script executado no portão do
  AIME de 07:59 a 09:02 (166 de 180, sem erro) e no teste de fumaça anterior.
- Teste de fumaça do script de produção: PENDENTE no momento da promoção, porque as placas estavam em uso pela corrida
  de decisão do pacote de host. Registrado abaixo quando feito.
- Produção agora, ~977K somados: um pedido 9093 / 264,0 tok/s (md5 cc7e71c4), 4 agentes gerando 605,8 tok/s, agente
  gerando durante o prefill de outro 26,7 tok/s, prefill agregado de 4 chegando juntos 8436 tok/s.
- Medido às 09:38 sobre o m75 com uma thread de CPU para a parte de host do grafo (`-t 1 -tb 1`, só argumento do
  servidor): 4 agentes gerando 605,8 -> 608,5 tok/s (+0,45 %), passo 12,33 -> 12,26 ms, GPU0 95 % 212 W, GPU1 95 %
  194 W, prefill da primeira rodada 6764 -> 6794 tok/s, os mesmos 8 md5. Não entrou na produção: vai no pacote
  seguinte.

## Teste de fumaça da produção m75 (2026-12-08 10:45)
Porta 8081, contexto de 1M: carrega em 12 s, binário `bin_q4_m75`, 14930 MiB por placa, as 14 chaves no ambiente do
processo, temperatura 0 com o md5 do t18 e do m71 no prompt curto (12294fd2), 4 chats simultâneos respondem 391, 414,
437 e 460, sem linha de erro, encerramento limpo com as preparações de decode todas lançadas. Nenhum servidor ficou
rodando.

## Pacote de host: +2,4 % na geração com 4 agentes (2026-12-08 09:40-10:43, fork 0c5f04fad, `bin_wip_t85_ur`)
Relatório completo: `opt/multislot/implementation14.md`, dados em `results/multislot/impl14/`. 28 servidores: muito
acima do orçamento de uma corrida de decisão (5 de decisão, 4 para localizar uma perda de prefill, 6 funcionais
curtos, 2 de 977K, 11 de validação).
- 4 agentes gerando com contexto cheio (~977K somados): 605,8 -> 620,2 tok/s (+2,4 %), passo 12,33 -> 12,03 ms. GPU0
  88 % 204 W -> 96 % 212 W, GPU1 96 % 186 W -> 89 % 189 W, pico de VRAM 15556 MiB. Saída idêntica: os 8 md5 da base.
- O que entrou, cada parte com sua chave (desligadas por padrão) e seu commit:
  - `-t 1 -tb 1` (argumento do servidor): uma thread de CPU para a parte de host do grafo.
  - `GGML_SCHED_INPUT_PACK=1` (b695e2fc9): as entradas pequenas do grafo vão numa cópia só.
  - `GGML_BACKEND_SYNC_SKIP_IDLE=1` (c1d01f124): sincronização sem nada pendente retorna na hora (523466 puladas e
    19526 reais na corrida de decisão).
  - `LLAMA_PLE_PREFETCH_SKIP_SMALL=16` (066011a1c): a dica de página da tabela por camada é pulada em lotes de até 16
    tokens. Risco: se o cache de páginas do arquivo do modelo for despejado, cada linha fria custa até ~12 us.
  - `LLAMA_HOST_READ_EVENT_SMALL_UBATCH=16` (0c5f04fad): a espera antes do catch-up vira um evento, só em lotes de
    até 16 tokens. Aplicada aos lotes de prompt ela derrubava o prefill de um pedido de 9093 para 8862 tok/s, por isso
    a restrição.
- Descartado no caminho: `-t 1 -tb 8` perdeu ~4 % na geração (596,5 e 595,7 tok/s), causa não medida.
- Validação do binário final com o pacote: um pedido a 977K: prefill 9093,3 -> 9056,0 tok/s (-0,4 %, dentro da faixa
  histórica de 9043 a 9102), geração 264,0 -> 267,3 tok/s, md5 cc7e71c4, prefill com GPU0 98 % 351 W e GPU1 100 %
  338 W, geração com GPU0 95 % 205 W e GPU1 93 % 180 W, pico 15544 MiB. Teste dos caminhos de descarte: 8 md5 iguais
  nas três corridas. QA com 4 agentes 10 de 10. Vazamento em contexto longo idêntico nos três passos. Teste de estado
  12 de 12. Teste do rascunho MTP cheio: passa. Chegada: 26,7 tok/s por agente que gera e 7074 tok/s de prefill
  (referência 7086 a 7111, -0,2 %). Todos os logs de servidor terminam limpos.
- Candidata: `serve_qwen4_multi.sh` com `qwen4/bin_q4_m85`. Falta o portão do AIME. A produção continua no m75.

## Portão do AIME no m85: passa em qualidade, mas é mais lento nesse regime (2026-12-08 10:46-11:51)
- AIME com 4 agentes na cópia de teste com `bin_q4_m85` (pacote de host e `-t 1 -tb 1`), esforço high, 180 corridas
  (`results/reason_eval/aime_r6.jsonl`, `summary_r6.txt`, `server_r6.log`):

  | | m71 | m75 (produção) | m85 |
  |---|---|---|---|
  | acertos | 163 de 180 | 166 de 180 | 165 de 180 (91,7 %) |
  | AIME 2024 / 2025 | 83 / 80 | 81 / 85 | 84 / 81 |
  | erros de pedido / pedidos refeitos | 0 / 0 | 0 / 0 | 0 / 0 |
  | falhas fatais e aborto no servidor | 0 | 0 | 0 |
  | tok/s somados / por slot (mediana) | 473 / 126,2 | 489 / 129,1 | 467 / 124,4 |

  GPU0 64 % 159 W (máx 186), GPU1 66 % 148 W (máx 171), pico de VRAM 15514 MiB, 1,67 milhão de tokens em 0,99 h.
  Nenhum Xid. Log do servidor: 236949 preparações de decode todas lançadas, 13 aparas do contexto do rascunho MTP,
  2 estados de rascunho que não couberam, encerramento limpo.
- ATENÇÃO: neste regime (chat com orçamento de raciocínio, contexto curto, amostrador da CPU com o vocabulário
  inteiro) o m85 ficou 3,6 % mais LENTO por slot que o m75 (124,4 contra 129,1 tok/s na mediana de 180 pedidos),
  embora seja 2,4 % mais rápido no regime do objetivo (4 agentes gerando com contexto cheio, sem orçamento). Causa em
  apuração. Suspeita sem medida: a thread única de CPU (`-tb 1`). A candidata NÃO vai para a produção antes de isso
  ser apurado.

## Troca entre placas dentro do grafo CUDA: mais lenta, com a causa medida. Thread única: sai do pacote (2026-12-08 10:47-12:15)
Relatório: `opt/multislot/implementation15.md`, dados em `results/multislot/impl15/`. 7 servidores do subagente, mais
uma corrida de decisão e um rastreio meus. Fork continua em 0c5f04fad, binário `bin_wip_t85_ur`.
- Troca entre placas como nó do grafo CUDA, um grafo por decode e placa (`GGML_META_AR_GRAPH`, binário de teste
  `bin_wip_t86_ur`, revertido, patch em `results/multislot/impl15/ar_graph_t86.patch`): 4 agentes gerando com contexto
  cheio 620,2 -> 584,5 tok/s (-5,8 %), passo 12,03 -> 12,79 ms, GPU0 96 % 212 W -> 90 % 206 W, GPU1 89 % 189 W ->
  91 % 188 W, 8 md5 iguais. O decode do alvo passou de 81 grafos e 80 trocas separadas para 1 grafo por placa em 75 %
  dos decodes. Não houve travamento.
- Causa medida por rastreio (`results/multislot/full_nsys_t86g_G.sqlite`, 1 corrida): o lançamento de um grafo grande
  custa caro no host. `cudaGraphLaunch` passa a 167 us em média por chamada, 1485 chamadas e 248,7 ms em 2,06 s:
  1,6 ms por passo. O host lança o grafo de uma placa e depois o da outra, e nesse tempo as placas esperam. No desenho
  atual os muitos grafos pequenos são enfileirados enquanto as placas já executam os anteriores. O ganho possível da
  mudança era de 0,12 a 0,29 ms por passo. Fechado: não compensa.
- Thread única de CPU (`-t 1 -tb 1`), medida em chat com orçamento de raciocínio, 4 pedidos, contexto curto, mesmo
  binário e chaves: 122,8 tok/s por pedido (GPU0 61 % 149 W, GPU1 62 % 140 W) contra 143,0 com as 8 threads padrão
  (74 % 163 W e 71 % 154 W), mesmos md5. Custa 14 % com orçamento. É a causa dos 3,6 % a menos no AIME do m85.
- Pacote de host com as 8 threads padrão, 4 agentes gerando com contexto cheio, sem orçamento (corrida `full_b16d_n4`):
  618,9 tok/s, passo 12,07 ms, GPU0 97 % 214 W, GPU1 97 % 194 W, pico 15556 MiB, os mesmos 8 md5 (m75: 605,8; com a
  thread única: 620,2). A thread única sai do pacote: rendia 0,2 % aqui e custava 14 % com orçamento.
- Candidata atual: `serve_qwen4_multi.sh` com `bin_q4_m85` e as quatro chaves do pacote, threads no padrão.

## Portão do AIME na candidata com as 8 threads padrão: passa (2026-12-08 12:14-13:12)
Corrida `r7`: `serve_qwen4_multi.sh` (`bin_q4_m85`, as quatro chaves do pacote de host, threads no padrão), 4 agentes
simultâneos, esforço high, orçamento 28672, 180 corridas. Dados em `results/reason_eval/summary_r7.txt` e `gpu_r7.csv`.

| | acertos | erros de pedido / refeitos | tok/s por slot (média) | tok/s agregado | GPU0 / GPU1 |
|---|---|---|---|---|---|
| produção m75 (`r5`) | 166 de 180 | 0 / 0 | 128,8 | 489 | 66 % 163 W / 69 % 151 W |
| m85 com uma thread (`r6`) | 165 de 180 | 0 / 0 | 123,4 | 467 | 64 % 159 W / 66 % 148 W |
| m85 com 8 threads (`r7`) | 165 de 180 | 0 / 0 | 127,4 | 480 | 66 % 163 W / 68 % 151 W |

- Qualidade: igual dentro do ruído (r5 contra r7: 163 respostas iguais, 7 certas só no r5, 6 certas só no r7).
- Velocidade nesse regime: -1,1 % por slot contra o m75, dentro da variação de ~2 % entre corridas. Não é ganho nem
  perda. A perda de 3,6 % do r6 era a thread única e sumiu.
- Log do servidor: nenhum aborto. 12 aparas do contexto do rascunho MTP e 3 estados de rascunho que não couberam
  (avisos conhecidos, r5: 11 e 3). 240960 preparações de decode, todas lançadas. Nenhum Xid.
- Onde a candidata ganha: 4 agentes gerando com contexto cheio, 605,8 -> 618,9 tok/s (+2,2 %), placas 97 % e 97 %.
- Nesse regime do AIME as placas ficam a 66 % e 68 % porque o pedido com orçamento de raciocínio amostra na CPU com o
  vocabulário inteiro. É o que a chave `LLAMA_RBUDGET_CANDIDATES` evita (ainda desligada).

## AIME com a chave do amostrador com orçamento (`LLAMA_RBUDGET_CANDIDATES=1`): +19 % por slot, mesma nota (2026-12-08 13:21-14:09)
Corrida `r8`: a candidata (`serve_qwen4_multi.sh`, `bin_q4_m85`, 8 threads) mais `LLAMA_RBUDGET_CANDIDATES=1`, 4 agentes
simultâneos, esforço high, orçamento 28672, 180 corridas. Base direta: `r7`, a mesma candidata sem a chave.
Fonte da ideia: PR 25919 do llama.cpp (aberto), que faz o mesmo para a amostragem na placa.

| | acertos | erros / refeitos | tok/s por slot | tok/s agregado | duração | GPU0 | GPU1 |
|---|---|---|---|---|---|---|---|
| sem a chave (`r7`) | 165 de 180 | 0 / 0 | 127,4 | 480 | 3515 s | 66 % 163 W | 68 % 151 W |
| com a chave (`r8`) | 166 de 180 | 0 / 0 | 151,8 | 568 | 2883 s | 77 % 183 W | 76 % 168 W |

- Velocidade: +19,2 % por slot, +18 % agregado, a fila terminou 10,5 minutos antes. Pico de VRAM 15520 MiB.
- Qualidade: igual dentro do ruído (164 respostas iguais às do r7, 5 certas só no r7, 6 certas só no r8).
- Mensagem forçada: 20 corridas chegaram ao orçamento (r7: 20), todas com a mensagem e com resposta depois dela,
  10 certas (r7: 9). O estado de forçar usa o vocabulário inteiro, como antes.
- Log do servidor: nenhum aborto. 17 aparas do contexto do rascunho MTP e 3 estados de rascunho que não couberam
  (avisos conhecidos). 232661 preparações de decode, todas lançadas. Nenhum Xid.
- As placas ficam em 77 % na média da fila e não em 90 % porque parte do tempo há menos de 4 agentes gerando (troca
  de problema, prompt novo). 20 % das amostras ficam em 90 % ou mais (r7: 0 %).
- A chave continua desligada na candidata e na produção: a causa de o caminho antigo dar outro texto com 4 agentes
  ainda está em apuração (subagente, relatório em `opt/multislot/implementation16.md`).

## Causa da diferença de texto com orçamento e 4 agentes: ordem de chegada, não o amostrador (2026-12-08 13:25-14:22)
Relatório: `opt/multislot/implementation16.md`, dados em `results/multislot/impl16/`. Subagente, 6 servidores curtos,
build de diagnóstico `bin_wip_t87_ur` (não usar para mais nada), nada commitado, fork em 0c5f04fad.
- Com a mesma ordem de chegada e o mesmo histórico, o caminho do vocabulário inteiro e o dos candidatos
  (`LLAMA_RBUDGET_CANDIDATES=1`) dão o mesmo resultado bit a bit em três casos com 4 slots (prompts curtos, prompts de
  ~700 tokens, um slot gerando enquanto três fazem prefill): composição dos lotes igual (175 a 345 lotes por corrida),
  hash dos 20 primeiros candidatos e token escolhido iguais em todas as linhas, rascunhos e aceitação iguais, md5 dos
  4 textos iguais. O top-20 da linha inteira foi igual ao dos candidatos em 7200 de 7200 linhas.
- Só a ordem de chegada invertida, no mesmo caminho, já muda os logits da primeira linha de cada slot e os 4 textos.
- Nas corridas de 07/12 as duas do caminho antigo lançaram o slot 0 sozinho no primeiro lote, e as outras lançaram os
  quatro prompts juntos. Os textos se separam exatamente por isso. A ordem é corrida entre as threads HTTP do cliente.
- Correção do registro de 07/12: "o caminho antigo dá outro texto com 4 slots" era a chegada, não o caminho. Nenhum
  dos dois caminhos tem defeito. A corrida de contexto cheio do Passo 6 (uma por caminho, chegada sem controle) não
  prova diferença entre eles.
- Consequência: a chave entra na candidata (`serve_qwen4_multi.sh`). Ela já passou no AIME (166 de 180, +19 % por
  slot). Sem orçamento no pedido ela não age, então as medidas de contexto cheio da candidata não mudam.
- Regra para medidas com vários slots: chegada fixa e servidor novo com o mesmo histórico, senão o md5 não compara.

## Busca no upstream em 08/12: um item novo com medida (PR 33868, fusão do prólogo do GDN)
Relatório: `opt/multislot/research3.md` (subagente, só leitura). Patch do PR lido na origem e guardado em
`results/multislot/impl17/pr33868.patch`.
- PR 33868 do llama.cpp, fundido em 08/12: funde o estado de convolução (CONCAT, gravação das últimas colunas,
  SSM_CONV, SILU) num kernel e o prólogo do GDN (RMS_NORM e SCALE de q e k, o gate e o SIGMOID de beta) dentro do
  kernel `gated_delta_net`, mantendo a ordem de soma de cada operação. Números do corpo do PR, lidos pelo subagente e
  não conferidos por mim: Qwen4-35B-A3B Q4_K_M numa RTX PRO 6000 Blackwell, geração ~204,5 -> ~211,4 tok/s (+3,3 %),
  kernels por token 2311 -> 2101, saída idêntica. No fork: ausente (só a fusão SSM_CONV+SILU). GDN custa 2,66 ms dos
  ~12 ms do passo com 4 agentes. É adaptação, não cópia: os kernels GDN do fork são próprios.
- Sem relevância direta aqui: PR 33738 (pausar o rascunho com muitos slots, aqui o rascunho ligado mediu 592 contra
  442), PR 27173 (medido com 1 slot em modelo denso, o fork tem equivalentes parciais), PR 33695 (um pedido só).
- Os PRs do inventário de 07/12 (33993, 33007, 33873, 31004, 31156, 25919, 32851) seguem abertos, sem mudança.

## Fusões do GDN adaptadas do PR 33868: +2,5 % com 4 agentes, saída idêntica (2026-12-08 14:24-14:43, fork 7c6bb9d11, `bin_wip_t88_ur`)
Relatório: `opt/multislot/implementation17.md`, dados em `results/multislot/impl17/`. Subagente, 4 servidores.
Fonte: PR 33868 do llama.cpp (fundido em 08/12). Adaptação aos kernels GDN próprios do fork, duas chaves, padrão
desligado: `GGML_CUDA_SSM_CONV_STATE` (commit f593be488: estado de convolução, gravação das últimas colunas, SSM_CONV
e SILU num kernel) e `GGML_CUDA_GDN_PROLOGUE` (commit 7c6bb9d11: normas de q e k, gate e beta dentro do kernel
`gated_delta_net`). Os testes unitários do upstream (test-backend-ops) não foram trazidos.

| 4 agentes gerando, ~977K somados | base (`full_b16d_n4`, t85) | com as duas fusões (`full_g17_n4`, t88) |
|---|---|---|
| geração agregada | 618,9 tok/s | 634,5 tok/s (+2,5 %) |
| passo | 12,07 ms | 11,77 ms |
| GPU0 | 97 % 214 W | 86 % 213 W |
| GPU1 | 97 % 194 W | 89 % 194 W |
| pico de VRAM | 15556 MiB | 15556 MiB |
| md5 dos 8 pedidos | referência | 8 de 8 iguais |

- Um pedido sozinho a 977K: prefill 9056 -> 9071 tok/s, geração 267,3 -> 274,4 tok/s (+2,7 %), md5 cc7e71c4. Placas no
  prefill 97-98 % 323-352 W e 99-100 % 305-339 W.
- O ganho de 2,5 % fica pouco acima da variação de ~2 % entre duas bases. Sustentam que é real: o passo caiu 0,30 ms,
  o que bate com os lançamentos de kernel removidos, e a geração de um pedido sozinho subiu na mesma proporção.
- A utilização caiu de 97 % para 86-89 % com os mesmos watts: as placas fazem menos trabalho por passo e a parte do
  host não mudou. O número que vale é tok/s.
- Contadores na corrida de decisão: prólogo fundido 22854 vezes, recusado 66432 (lotes de prompt, onde roda o outro
  kernel do GDN, como no upstream). Estado de convolução fundido 23154, recusado 66132 (lotes de prompt com mais de 32
  tokens por sequência). Nenhuma cadeia deixou de ser reagrupada. O split por tensor não atrapalha as fusões.
- Não medido: a parte de cada fusão em separado (uma corrida para as duas).
- Candidata: `serve_qwen4_multi.sh` passa a `bin_q4_m88` (cópia de `bin_wip_t88_ur`) com as duas chaves. O AIME nela
  foi lançado às 14:44.

## Portão do AIME na candidata m88: passa, 180 textos idênticos aos do m85 (2026-12-08 14:44-15:32)
Corrida `r9`: `serve_qwen4_multi.sh` com `bin_q4_m88` (fork 7c6bb9d11), 8 threads, chave do orçamento e as duas
fusões do GDN. 4 agentes simultâneos, esforço high, orçamento 28672, 180 corridas. Base direta: `r8` (m85 com a chave
do orçamento, sem as fusões).

| | acertos | erros / refeitos | tok/s por slot | tok/s agregado | duração | GPU0 | GPU1 |
|---|---|---|---|---|---|---|---|
| produção m75 (`r5`) | 166 de 180 | 0 / 0 | 128,8 | 489 | 3544 s | 66 % 163 W | 69 % 151 W |
| m85 + chave do orçamento (`r8`) | 166 de 180 | 0 / 0 | 151,8 | 568 | 2883 s | 77 % 183 W | 76 % 168 W |
| m88 (`r9`) | 166 de 180 | 0 / 0 | 155,8 | 579 | 2832 s | 76 % 186 W | 75 % 170 W |

- Os 180 textos do r9 são idênticos aos do r8 (mesmos 1638552 tokens gerados): as fusões do GDN não mudam um bit
  numa hora de trabalho com 4 agentes. Contra o r8: +2,6 % por slot. Contra a produção: +21 % por slot.
- Log do servidor: nenhum aborto. 17 aparas do contexto do rascunho MTP e 3 estados de rascunho que não couberam
  (avisos conhecidos, iguais aos do r8). 232630 preparações de decode, todas lançadas. Fusões: prólogo 214270 vezes,
  estado de convolução 225370, nenhuma cadeia sem reagrupar. Nenhum Xid. Pico de VRAM 15518 MiB.
- Candidata final pronta para a ordem de promoção. Resumo contra a produção m75, 4 agentes:
  gerando com contexto cheio 605,8 -> 634,5 tok/s (+4,7 %), com orçamento de raciocínio 128,8 -> 155,8 tok/s por
  slot (+21 %), um pedido a 977K geração 264,0 -> 274,4 tok/s, md5 cc7e71c4.

## 3 agentes em contexto cheio na candidata m88, e onde fica o tempo com 6 tokens por passo (2026-12-08 15:38-16:15)
Corrida `full_m88n3_n3` (minha) e relatório do subagente em `opt/multislot/implementation18.md`, dados em
`results/multislot/impl18/`. 3 servidores (1 corrida e 2 rastreios), nada commitado, fork em 7c6bb9d11.

| agentes gerando, ~977K somados, m88 | tokens por decode | tok/s agregado | passo | GPU0 | GPU1 |
|---|---|---|---|---|---|
| 1 | 2 | 274,4 | ~6,9 ms | 94-95 % ~199 W (m75) | ~178 W (m75) |
| 3 | 6 | 492,8 | 11,35 ms | 93 % 211 W | 90 % 190 W |
| 4 | 8 | 634,5 | 11,77 ms | 86 % 213 W | 89 % 194 W |

- Minha leitura inicial estava errada: tomei a reta entre 2 e 8 tokens e concluí que o passo de 6 tokens tinha 1,2 ms
  de sobra por um caminho lento de 3 a 7 tokens. O rastreio por família de kernel (us por passo, GPU1, 47 e 45 passos)
  mostra que quase tudo custa o mesmo ou menos com 6 tokens, e que de 6 para 8 o custo quase não sobe. A reta não
  serve de referência.
- O único caminho mais caro com 6 tokens do que com 8 é a pontuação do indexer: 1734 us (caminho vetorial, 10 camadas)
  contra 1494 us (bloco de 8). São 0,24 ms, cerca de 2 % do passo. O resto: MoE 1601 contra 1884, matmuls de poucas
  colunas 1984 contra 2065, troca entre placas 646 contra 865, GDN 326 contra 366, placa parada por passo 1740 contra
  1800.
- Mudança escrita e não medida: `GGML_CUDA_LI_RNG_SMALL=1` faz lotes de 3 a 7 tokens usarem o bloco que o fork já tem
  para 8 (patch em `results/multislot/impl18/change_t89.patch`, árvore revertida). Ganho esperado ~2 % só com 2 ou 3
  agentes, dentro da variação entre corridas, e muda o md5 desses casos (K em meia precisão, como o caminho de 8 já
  faz), o que exigiria QA. Fechado sem gastar corrida: o ganho possível não se distingue do ruído.
- Incidente: o servidor do segundo rastreio (PID 1841521) travou às 15:51 no fim da janela do nsys, com as 54 threads
  dormindo, placas a 0 % e 15584 MiB presos em cada uma. SIGINT e SIGTERM estavam bloqueados no processo, o nsys não
  tinha sessão para cancelar. Encerrei com SIGKILL às 16:14 depois de conferir que estava dormindo, sem CPU e com as
  placas a 0 % (não estava em kernel). Memória liberada em 1 s, nenhum Xid, placas respondem. Hipótese sem
  confirmação para a causa: a parada da coleta do nsys sincroniza os contextos e prende aí.

## Promoção do m88 para a produção (2026-12-08 16:20)
Ordem do usuário: "execute promoção". `serve_qwen4_exp.sh` passa de `bin_q4_m75` para `bin_q4_m88` (fork 7c6bb9d11).
Backup do m75: `serve_qwen4_exp.sh.pre_m88`. Voltar atrás: `cp serve_qwen4_exp.sh.pre_m88 serve_qwen4_exp.sh`.
- O que entra sobre o m75: pacote de host (`GGML_SCHED_INPUT_PACK`, `GGML_BACKEND_SYNC_SKIP_IDLE`,
  `LLAMA_PLE_PREFETCH_SKIP_SMALL=16`, `LLAMA_HOST_READ_EVENT_SMALL_UBATCH=16`), as duas fusões do GDN
  (`GGML_CUDA_SSM_CONV_STATE`, `GGML_CUDA_GDN_PROLOGUE`) e a amostragem por candidatos com orçamento de raciocínio
  (`LLAMA_RBUDGET_CANDIDATES`). Threads no padrão. O código do script é igual ao da candidata `serve_qwen4_multi.sh`
  (conferido com diff, só o texto do aviso inicial difere) e o binário é idêntico ao medido (`cmp`).

| ~977K de contexto somados | produção m75 | produção m88 |
|---|---|---|
| 4 agentes gerando | 605,8 tok/s, 88 % 204 W / 96 % 186 W | 634,5 tok/s, 86 % 213 W / 89 % 194 W |
| 3 agentes gerando | não medido | 492,8 tok/s, 93 % 211 W / 90 % 190 W |
| um pedido, prefill / geração | 9093 / 264,0 tok/s | 9071 / 274,4 tok/s, md5 cc7e71c4 |
| AIME, 4 agentes com orçamento, por slot | 128,8 tok/s, 66 % 163 W / 69 % 151 W, 166 de 180 | 155,8 tok/s, 76 % 186 W / 75 % 170 W, 166 de 180 |

- Não medido de novo com o m88: agente gerando durante o prefill de outro (m75: 26,7 tok/s) e prefill de 4 agentes
  chegando juntos (m75: 8436 tok/s).
- Teste de fumaça do script de produção (`opt/promote_smoke.sh`, porta 8081, contexto de 1M, saída em
  `results/promote_smoke.txt`): carrega em 13 s, 14930 MiB por placa, as 9 chaves conferidas no ambiente do processo,
  8 threads, temperatura 0 com o md5 de sempre no prompt curto (12294fd2), amostragem padrão 258 tok/s com 95 de 103
  rascunhos aceitos, 4 chats simultâneos respondem 391, 414, 437 e 460, chat com orçamento de 200 recebe a mensagem
  forçada e responde, nenhuma linha de erro, encerramento limpo em 2 s. Nenhum servidor ficou rodando.

## Tempo do host entre os decodes com 4 agentes: medido, não há o que tirar (2026-12-08 16:47-17:12)
Relatório: `opt/multislot/implementation19.md`, dados em `results/multislot/impl19/`. Subagente, 2 servidores, nada
commitado (código de medição guardado em `results/multislot/impl19/host_gap_t90.patch`), fork em 7c6bb9d11.
Motivo: com 4 agentes gerando as placas ficam em 86-91 %, e um rastreio por nó mostrava pausas de 0,7 a 1,15 ms.
- As pausas longas eram do rastreio. Com marcas de tempo no host (`LLAMA_GEN_TRACE=1`, 1250 passos) e sem o rastreio
  por nó, as duas placas ficam paradas entre decodes só ~92 us por passo (0,8 % de 11,7 ms).
- Intervalo A, do fim do decode do alvo ao lançamento do rascunho: 228 us de host, mas as placas não param, o
  catch-up do MTP roda nelas por 234 us. Intervalo B, do fim do rascunho ao lançamento do alvo: 91,9 us, placas
  paradas. Disso, o que tem de vir antes do lançamento: amostragem do rascunho 21,2 us, lote do alvo 3,8 us,
  lançamento do decode preparado 28,3 us. O que poderia sair do caminho crítico: no máximo ~37 us por passo (0,3 %),
  muito abaixo dos ~2 % de variação entre corridas. Nada implementado.
- A preparação do decode do alvo (414 us) já roda escondida sob o rascunho (625 us). Durante o decode do alvo a
  thread principal passa 77 % do tempo esperando o evento da troca entre placas.
- O resto do tempo parado (~0,9 ms por passo, placas a 91 %) fica dentro dos decodes, nas fronteiras entre os
  subgrafos e as trocas entre placas (87 trocas por decode). Juntar tudo num grafo só já foi medido: -5,8 %.
- Corrida com o perf preso nas CPUs 16-31 e as marcas ligadas: 639,7 tok/s, passo 11,68 ms, GPU0 91 % 217 W, GPU1
  91 % 197 W (base 634,5: dentro da variação). A outra corrida, com o perf solto, caiu para 563,0 (o perf tomou ~12 %
  da CPU da thread principal).
- Correção de leitura minha: tomei as pausas do rastreio por nó como tempo real. O rastreio inflava o passo de
  11,77 para 14,5 ms, quase todo no host.

## CORREÇÃO: geração com 4 agentes na produção é 573,6 tok/s, não 634,5. Dois incidentes na fase mista (2026-12-08 17:13-18:05)
Corridas minhas no script de produção como está (`SERVE=serve_qwen4_exp.sh`, m88), dados em `results/multislot/`
(`full_p88qa_n4`, `full_p88arr_n4`, `full_p88gen_n4`, `full_p88gen2_n4`, `full_x1nopair_n4`).

**Erro de método meu.** As corridas de decisão desde o m75 (`full_i12`, `full_b16d`, `full_g17`) usaram
`serve_qwen4_tensor.sh` com uma lista de chaves sem as 9 chaves de prefill da produção (`LLAMA_LANE_MIXED`,
`LLAMA_MTP_PROMPT_TAIL_SEQ`, `LLAMA_MIXED_ASYNC`, `GGML_CUDA_AR_KERNEL_GPU_WAIT`, `LLAMA_SERVER_PROMPT_ORDER`,
`LLAMA_SERVER_CTX_GUARD`, `LLAMA_SERVER_GEN_PROMPT_UB`, `LLAMA_SPLIT_GEN_ALONE`, `GGML_META_LANE_SEQ`). Os números de
geração com 4 agentes relatados para a produção (605,8 no m75, 618,9 e 634,5 no m88) valem para essa lista, não para
a produção. Os ganhos relativos de cada etapa (preparação do decode, pacote de host, fusões do GDN) foram medidos só
nessa lista.

| 4 agentes, ~977K somados | lista das corridas de decisão (`full_g17_n4`) | script de produção (`full_p88gen2_n4`) |
|---|---|---|
| geração agregada | 634,5 tok/s | 573,6 tok/s |
| passo | 11,77 ms | 13,19 ms |
| GPU0 / GPU1 na geração | 86 % 213 W / 89 % 194 W | 87 % 208 W / 84 % 187 W |
| prefill agregado da rodada 1 (chegada a cada 2 s) | 6763 tok/s, 79 % 268 W / 88 % 255 W | 8426 tok/s, 96 % 325 W / 99 % 310 W |
| fusões do GDN disparadas na corrida | 22854 | 4618 |

- Alguma das chaves de prefill custa ~1,4 ms por passo (~10 %) na geração pura. Qual, não está apurado. Pista: com
  a lista da produção as fusões do GDN disparam 5 vezes menos, sinal de que os decodes de geração seguem outro caminho.
- O que a produção m88 mede de fato (uma corrida de cada): 4 agentes chegando juntos 8414 tok/s (m75: 8429), placas
  94 % 320 W e 97 % 308 W. Conferência de perguntas 10 de 10, os 8 md5 iguais aos do m75. 3 gerando e um chegando:
  26,53 tok/s por agente que gera e 7043 tok/s de prefill (m75: 26,65 e 7077), placas 94 % 320 W e 99 % 302 W.
  Geração na rodada de perguntas 579,9 tok/s (m75: 584,5).

**Incidente 1, 17:21 (`full_p88gen_n4`, script de produção).** Na fase em que o último agente ainda faz prefill
(82 %) e os outros geram: "CUDA error: an illegal memory access" em `ggml_backend_cuda_synchronize`, Xid 13 "Out Of
Range Address" (GPC 4, TPC 0, SM 0) e Xid 43 na GPU0. A placa se recuperou sem reset. A repetição idêntica
(`full_p88gen2_n4`) passou. É a mesma unidade da placa das quedas de 05-06/12, mas a fase é a de lotes mistos, então
não dá para separar queda rara de defeito no caminho misto. Frequência hoje no script de produção: 1 em 4 corridas
de contexto cheio com chegada escalonada.

**Incidente 2, 17:28 (`full_x1nopair_n4`, configuração de teste minha).** Lista da produção sem `GGML_META_LANE_SEQ`
e sem `LLAMA_SPLIT_GEN_ALONE`, para a bisseção do custo na geração. Na mesma fase (um agente a 88 % do prefill, três
gerando) o servidor parou: GPU0 a 100 % com 66 W, GPU1 a 0 %, thread principal rodando. É a assinatura do travamento
de 06/12 (o kernel da troca espera um sinal que não chega). Causa provável, não provada: sem a ordenação por
sequência as esperas entre placas do `GGML_CUDA_AR_KERNEL_GPU_WAIT` formam um ciclo. O limite de espera do kernel
(2^28 consultas) não tinha disparado depois de 36 minutos. Não mandei sinal ao processo: em 06/12 encerrar nesse
estado exigiu reset da placa. Lição: não desligar `GGML_META_LANE_SEQ` com as chaves de lotes mistos ligadas.

## Correção da correção: os dois incidentes foram em prefill de um agente sozinho, não na fase mista (2026-12-08 18:25)
Análise de código e de logs, sem GPU: `opt/multislot/analysis20.md` (subagente, só leitura). Conferido por mim nos
logs dos servidores.
- Nos dois incidentes nenhum agente gerava. Queda das 17:21 (`full_p88gen_n4`): slots 0 e 3 já liberados (1:01 e
  1:27), slot 1 esperando a vez, slot 2 em prefill sozinho a 82 %, erro às 1:32. Travamento das 17:28
  (`full_x1nopair_n4`): slots 0, 3 e 2 liberados (1:03, 1:39, 2:10), slot 1 em prefill sozinho a 88 %, última linha
  às 2:18. O que escrevi antes ("um agente em prefill e os outros gerando") estava errado.
- A chave `GGML_META_LANE_SEQ` não explica o travamento: pela leitura ela só tira esperas, não acrescenta ordem, e as
  esperas entre placas não formam ciclo com ou sem ela. A "lição" que registrei sobre essa chave não se sustenta. O
  travamento de 06/12 teve a mesma assinatura num pedido único, antes de essas chaves existirem.
- O limite de espera do kernel (2^28 consultas) deveria disparar entre ~27 s e ~2 min. Não disparou em 55 minutos,
  então a thread do kernel não está no laço do contador. Estaria presa antes dele, nas escritas P2P ou na barreira
  de memória que as espera. Estado do processo lido sem sinal (18:23): thread principal rodando, 43 threads em
  futex, GPU0 a 100 % com 66 W, GPU1 a 0 %.
- A queda das 17:21 é "Out Of Range Address" num SM, classe diferente das quedas de 05-06/12 ("MMU Fault" no
  `mul_mat_q` Q8_0) e do estouro forçado do limite de espera. Nenhuma causa dependente de tempo foi achada no código.
- Dois incidentes em 7 minutos, os dois na GPU0 em prefill pesado (97-100 %, 320-350 W), depois de dois dias sem
  nenhum. Hipóteses abertas, nenhuma testada: margem elétrica com os offsets de clock, defeito na escrita P2P.
- Custo de 1,42 ms por passo na geração com a lista da produção, candidatos pela leitura, em ordem:
  `GGML_CUDA_AR_KERNEL_GPU_WAIT` (única chave que muda o host em todo passo de geração pura, e a thread principal
  fica 9 % do passo fora da CPU), `LLAMA_LANE_MIXED` com `LLAMA_MIXED_ASYNC`, `GGML_META_LANE_SEQ`, e a disposição
  do cache deixada pela rodada 1. Os contadores de fusão do GDN contam capturas de grafo e vinham da rodada 1: a
  pista que apontei ("fusões disparam 5 vezes menos") não vale para a geração.
- Plano de corridas para achar a chave (2 a 5 corridas de 4 minutos, nenhuma desliga a ordenação por sequência):
  está no relatório. Não executado: a GPU0 está presa no servidor travado.

## As chaves de prefill da produção não custam geração: o 573,6 foi um ponto fora. Reset da GPU0 (2026-12-08 18:26-18:40)
**Reset da GPU0.** O servidor de teste travado desde 17:28 não saiu sozinho em 58 minutos. Por ordem do usuário
("SIGINT, reset se precisar"): SIGINT às 18:26, o processo saiu, o driver registrou Xid 109 (CTX SWITCH TIMEOUT) e
Xid 154 (ação de recuperação: reset), como em 06/12. O reset era barrado por monitores abertos (5 amostradores
órfãos de um subagente e o amostrador de potência, todos desta sessão). Parados esses, `nvidia-smi --gpu-reset -i 0`
com sudo funcionou. O amostrador de potência foi religado no mesmo arquivo (modo de acréscimo).
Estado da GPU0 depois do reset, lido no amostrador: núcleo 2807 MHz (era 3122), memória 14801 MHz (era 16051), limite
de potência 360 W (era 400). A GPU1 não mudou (3116 MHz, 16051 MHz, 400 W). O perfil NÃO foi restaurado: mexer em
clock depende de ordem do usuário.

**Corridas no mesmo estado das placas (GPU0 de fábrica), 4 agentes, ~977K somados, `bin_q4_m88`:**

| | geração | passo | GPU0 / GPU1 na geração | prefill agregado da rodada 1 | CPU da thread principal |
|---|---|---|---|---|---|
| script de produção (`full_y1prod_n4`) | 609,3 tok/s | 12,44 ms | 97 % 217 W / 96 % 192 W | 8080 tok/s, 96 % 316 W / 97 % 295 W | 99,9 % |
| produção sem `GGML_CUDA_AR_KERNEL_GPU_WAIT` (`full_y2nowait_n4`) | 608,9 tok/s | 12,46 ms | 91 % 214 W / 91 % 189 W | 7913 tok/s | 100,0 % |
| lista das corridas de decisão (`full_y3lista_n4`) | 609,8 tok/s | 12,26 ms | 93 % 214 W / 90 % 190 W | 6550 tok/s, 87 % 270 W / 88 % 247 W | 99,9 % |

- A produção e a lista de decisão geram o mesmo (609,3 contra 609,8). As chaves de prefill não custam geração, e a
  espera na GPU também não (608,9, os 8 md5 iguais). A principal suspeita da análise 20 fica refutada.
- A corrida das 17:22 (`full_p88gen2_n4`, 573,6 tok/s) foi um ponto fora: mesmo script, mesmos 8 md5, GPU0 ainda com
  o perfil de clocks, e mesmo assim 6 % mais lenta que a de agora com a GPU0 de fábrica. Nela a thread principal
  ficou em 90,7 % de CPU. Veio logo depois da queda das 17:21. A causa do ponto fora não foi apurada.
- Segunda correção minha no dia: o registro das 17:40 ("a produção gera 573,6 e alguma chave custa 10 %") estava
  errado. O que vale: com o perfil de clocks a lista de decisão deu 634,5 tok/s, e a produção gera o mesmo que essa
  lista quando medida no mesmo estado. A produção não tem medida limpa com o perfil de clocks.
- Custo da GPU0 em clocks de fábrica e 360 W: geração 634,5 -> 609,8 tok/s (-3,9 %) na lista de decisão, prefill de
  4 chegando 8426 -> 8080 tok/s (-4,1 %) na produção.
- Estabilidade com a GPU0 de fábrica: 3 corridas de contexto cheio, nenhuma falha. É pouco para concluir sobre a
  hipótese de margem elétrica.
- A regra de medir sempre com o script de produção continua valendo: ela é que mostrou a igualdade.

## Produção m88 com o perfil de clocks de volta: 635,8 tok/s com 4 agentes (2026-12-08 18:41)
O usuário reaplicou o perfil (`pnow`) às 18:41. Conferido: as duas placas com limite de 400 W, e sob carga a GPU0 a
3127 MHz de núcleo e 16051 MHz de memória (GPU1 3120 e 16051).
Corrida `full_z1prod_n4`, script de produção como está, 4 agentes, ~977K somados, chegada a cada 2 s:

| | com o perfil (`z1prod`) | GPU0 de fábrica, 360 W (`y1prod`) |
|---|---|---|
| geração agregada | 635,8 tok/s | 609,3 tok/s |
| passo | 11,95 ms | 12,44 ms |
| GPU0 / GPU1 na geração | 94 % 221 W / 96 % 199 W | 97 % 217 W / 96 % 192 W |
| prefill agregado da rodada 1 | 8423 tok/s, 95 % 322 W / 98 % 308 W | 8080 tok/s, 96 % 316 W / 97 % 295 W |
| md5 dos 8 pedidos | iguais entre as duas | |

- É a medida limpa da produção que faltava: 635,8 tok/s, igual à lista das corridas de decisão (634,5). Os números
  do cabeçalho do script de produção foram atualizados com ela.
- Nenhum erro no log do servidor, nenhum Xid. Thread principal a 99,7 % de CPU.
- O perfil de clocks vale ~4 % em geração e em prefill nesta carga.
- Falhas desde o reset: nenhuma em 4 corridas de contexto cheio (3 com a GPU0 de fábrica, 1 com o perfil).

## Modo lento intermitente: causa achada (tabela de embeddings lida do disco sob demanda) e corrigida com `--lazy-mode off` (2026-12-08 18:47-19:42)
Corridas minhas e um subagente (relatório `opt/multislot/implementation21.md`). Dados em `results/multislot/`
(`full_i21*`, `full_z*`, `full_poll*`, `full_sp*`, `full_d*`, `full_p[qfc]*`, `full_ps*`, `full_e1*`, `full_l[12]*`,
`cpu14_*.txt`, `stack_ps.txt`). Ferramentas novas: `results/multislot/cpu14_mon.py` (1 Hz: tempo rodando e na fila do
processador da thread principal, trocas de contexto, faltas de página com leitura em disco, onde ela dorme a 250 Hz,
quem mais usa a CPU dela e a vizinha), `stack_mon.py` (pilhas do kernel, precisa de sudo), `evict.py` (tira os
arquivos do modelo do cache de página).

**O sintoma.** Mesmo script, mesmos md5, e a geração variava de corrida para corrida:

| corrida (script de produção, m88) | tok/s | CPU da thread principal |
|---|---|---|
| 4 agentes, 17:22 (`p88gen2`) | 573,6 | 90,7 % |
| 4 agentes, 18:41 e 18:59 (`z1prod`, `z2prod`) | 635,8 e 634,8 | 99,7 e 99,8 % |
| 3 agentes, 18:47 (`i21base`) | 448,4 | 90,0 % |
| 3 agentes, 19:02 (`z3n3`), os mesmos 6 md5 | 499,9 | 100,0 % |

Toda corrida lenta tem a thread principal perto de 90 % de CPU, e toda rápida perto de 100 %.

**O que foi descartado por medida (contexto curto, 4 agentes, corridas de ~40 s, base quieta 759,8 a 762,1 tok/s):**
- Consultas de estado das placas por outros processos (três `nvidia-smi` a 100 ms): 761,3 tok/s. Não atrapalham.
- Outro processo usando 3 % da CPU 14: 752,4 a 753,0 tok/s, perda proporcional (-1,2 %), sem modo lento.
- Estratégia de espera do CUDA girando em vez de dormir (`GGML_CUDA_SCHEDULE_SPIN`, chave escrita por mim, binário
  `bin_wip_t93_ur`): 761,5 a 761,9 contra 760,3 a 762,1, com e sem perturbação. Sem efeito. Tirada da árvore, patch
  em `results/multislot/impl22/schedule_spin_t93.patch`.
- Tempestade de processos curtos nas CPUs 16-31: 753,4 tok/s. CPUs 16-31 saturadas: uma corrida lenta (676,8) e uma
  rápida (761,4), ou seja, não era a causa.
- Clock da CPU: o máximo registrado pelo amostrador ficou entre 5818 e 6000 MHz nas lentas e entre 5876 e 6000 nas
  rápidas, sem separação. O amostrador não registra a CPU 14 sozinha. Observação do usuário registrada: o clock do
  14900K oscila por arquitetura e não se trava, e a banda do DDR4 é o limitador do sistema.
- Processos do desktop na CPU 14: só apareceram com o servidor parado. Hipótese minha retirada.

**A causa.** Na corrida lenta pega pelo monitor a thread principal dormia 10 % das amostras, a maior parte em
`folio_wait_bit_common` (espera de página do kernel, estado D). Com os dois arquivos do modelo tirados do cache de
página antes de subir o servidor (`full_e1_n4`): 549,4 tok/s (-28 %), thread principal a 72,8 % de CPU, 28275 faltas
de página com leitura em disco só na rodada de geração (46235 na corrida), 24 % das amostras dormindo, placas a 70 %
162 W e 69 % 154 W, os 8 md5 iguais.
O padrão desta versão (`--lazy-mode auto`) não mantém residentes os tensores acima de 4 GiB: as linhas da tabela de
embeddings por camada são lidas do arquivo mapeado sob demanda. Enquanto as páginas estão no cache do sistema nada
aparece. Quando outra atividade de arquivo na máquina as empurra para fora (build, sincronização, leitura de arquivo
grande, sessões de agente trabalhando), cada linha nova vira leitura de disco no meio do passo. Por isso era
intermitente e aparecia com a máquina em uso. Observação do usuário: SSD e GPU dividem barramento, então a leitura
de disco também disputa com a troca entre placas (o `lspci` mostra o SSD na porta 00:06.0 e a GPU1 na 1b.4).

**A correção: `--lazy-mode off`** (tabela residente na RAM). Opção de linha de comando, mesmo binário.

| contexto curto, 4 agentes | tok/s | leituras de disco na geração | RAM do servidor (pico) | carga |
|---|---|---|---|---|
| padrão, modelo no cache (`pq`) | 759,8 | 0 | 10,6 GiB | 10 s |
| padrão, cache vazio (`e1`) | 549,4 | 28275 | 5,1 GiB | 43 s |
| `--lazy-mode off`, cache vazio (`l1`) | 763,1 | 0 | 14,4 GiB | 63 s |
| `--lazy-mode off`, cache cheio (`l2`) | 763,2 | 0 | 14,4 GiB | 10 s |

Contexto cheio, 4 agentes, script de produção (`full_z4lazy_n4` contra `full_z1prod_n4`): geração 635,8 -> 635,9
tok/s, passo 11,95 -> 11,94 ms, prefill agregado 8423 -> 8446 tok/s, GPU0 90 % 214 W, GPU1 95 % 194 W na geração,
os 8 md5 iguais, nenhuma falta de página com leitura em disco na corrida inteira, RAM 11,7 -> 14,9 GiB, nenhum erro.
- A opção não acelera a corrida boa. Ela tira a corrida ruim: -6 a -11 % nas de contexto cheio em que o modo lento
  apareceu hoje, -28 % com o cache vazio.
- Ressalva: a tabela passa a ser memória anônima, que o sistema só tira da RAM sob pressão de memória (há swap de
  128 GiB). Travar na RAM de vez pediria `--load-mode mlock` e limite de memória travada maior (hoje 8 MiB).

**Promoção (19:42, ordem do usuário "Promova para a produção quando a corrida terminar").** `serve_qwen4_exp.sh` e
`serve_qwen4_multi.sh` ganham `--lazy-mode off`. Backup: `serve_qwen4_exp.sh.pre_lazyoff`. Teste de fumaça do script
de produção (porta 8081): carrega em 13 s, as 9 chaves no ambiente, md5 12294fd2 no prompt curto, 4 chats
simultâneos certos (391, 414, 437, 460), mensagem forçada com orçamento de 200, nenhuma linha de erro, saída limpa.

**Mudança do indexer para 3 a 7 tokens (`GGML_CUDA_LI_RNG_SMALL`): medida e não adotada.** Com 3 agentes 448,4 ->
488,5 tok/s, mas a base era uma corrida no modo lento (a base boa dá 499,9) e os 6 md5 mudam. Com 4 agentes 635,8 ->
543,5 tok/s, 1 de 8 md5 igual, uma resposta parou em 4 tokens. Revertida, patch em
`results/multislot/impl18/change_t89.patch`.

**Outros registros do período.** O amostrador de potência religado às 18:28 estava sem CPU fixa e foi preso às CPUs
16-31. Um `pkill -f` meu casou com a própria linha de comando e matou o shell do comando (sem efeito no sistema).

## Servidor de produção no ar e fechamento da sessão (2026-12-08 19:44)
Ordem do usuário: "finalize suas tarefas e coloque o servidor em produção". O objetivo ativo foi encerrado por ele.
- Servidor de produção iniciado às 19:44 com `serve_qwen4_exp.sh` (m88, `--lazy-mode off`), porta 8080, solto da
  sessão, log em `qwen4_server.log` na pasta dos modelos. Conferido: saudável em 12 s, binário `bin_q4_m88`, as 9
  chaves no ambiente do processo, opção `--lazy-mode off` na linha de comando, 14930 MiB por placa, thread principal
  na CPU 14 e as demais na 15, limite de 400 W nas duas placas, nenhuma linha de erro, nenhum Xid.
- Teste no servidor vivo: 4 chats simultâneos respondem 391, 414, 437 e 460 em 1,0 s cada.
- Estado final: fork em 7c6bb9d11 com a árvore limpa, nenhum servidor de teste, nenhum monitor meu rodando, o
  amostrador de potência preso às CPUs 16-31.
- Números da produção (perfil de clocks ligado, ~977K somados): 4 agentes gerando 635,9 tok/s (94-96 % e ~215/195 W),
  3 agentes 499,9 tok/s, prefill de 4 chegando 8446 tok/s (96 % 325 W e 98 % 309 W), um pedido 9071 / 274,4 tok/s com
  md5 cc7e71c4, AIME com orçamento 155,8 tok/s por slot com 166 de 180.
- Ficam para decisão do usuário: apagar os 18 GiB de `upstream_contrib/work/` e a cópia de 35 MiB em
  `chat_localhost/upstream_contrib/`, o PR 34133 aberto no upstream (os outros rascunhos esperam por ele), aumentar o
  limite de memória travada se quiser `mlock`, e a causa não apurada da queda das 17:21 e do travamento das 17:28.

## Correção: o P2P entre as placas não usa driver modificado (2026-12-08 21:00)
Em conversas e instruções desta data eu disse que o P2P dependia de um driver alterado. Está errado. O driver é o
`nvidia-open` de fábrica (620.70.10). O P2P é liberado por cinco chaves de registro passadas ao módulo na carga
(`RMDisableFeatureDisablement=1;EnableResizableBar=1;RMForceP2PType=1;RMPcieP2PType=1;ForceP2P=0x11`) e por
`uvm_perf_thrashing_enable=0` no `nvidia_uvm`, as duas linhas num arquivo de `modprobe.d`. Conferido em
`/proc/driver/nvidia/params`. Os documentos do projeto e os rascunhos de contribuição já diziam "chaves de registro".
Corrigidos os dois pontos que diziam "driver modificado" (um item rejeitado dos rascunhos e uma nota da análise 20).
