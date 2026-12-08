# Implementação, rodada 8 (etapa F4.2): limite das Q8_0 densas entre mmq_few e mmvq (2026-12-08 03:20 a 03:32)

Veredito: progresso não. 4 agentes quentes em contexto cheio (~977K), geração 592,2 -> 563,4 tok/s (-4,9 %), passo 12,58 -> 13,29 ms, aceitação 0,827 -> 0,826. GPU0 91 % 206 W -> 89 % 212 W, GPU1 91 % 187 W -> 88 % 193 W. Pico de VRAM 15556 -> 15556 MiB por placa. Descartado e revertido.

## O que foi testado

- Tipos das matrizes densas do GGUF (leitura com gguf-py): todas as densas das 40 camadas do alvo são Q8_0 (attn_q/k/v/output, attn_qkv_gate, ssm_out, ssm_beta_alpha, ffn_gate/up/down_shexp, hc_*). A camada do MTP é Q4_K, a cabeça de saída Q6_K, os experts IQ3_S, IQ4_XS e Q4_K (MUL_MAT_ID, outro caminho). O tipo que domina o tempo das densas é só o Q8_0.
- Código: `ggml_cuda_mmq_few_min_ncols` (`ggml/src/ggml-cuda/mmq-few.cu`) devolve 5 para Q8_0 (tabela ajustada numa RTX 5090). `ggml_cuda_should_use_mmvq` aceita Q8_0 até 8 colunas na Blackwell. Com 8 colunas as Q8_0 com ne00 >= 2048 iam para `mul_mat_q_few` com `quantize_mmq_few_q8_1` à parte. As de ne00 256 e 512 já ficavam no mmvq.
- Direção escolhida pela tabela por kernel e pelo código: Q8_0 com limite 9, ou seja de 5 a 8 colunas no mmvq. Motivo: o mmvq usa o q8_1 produzido pelo kernel anterior (`GGML_CUDA_Q8_PRODUCERS`, até 8 colunas) e eliminaria os 543 us por passo de `quantize_mmq_few_q8_1`. Q4_K e Q6_K não foram mexidos: com 8 colunas o mmvq recusa esses tipos e a troca levaria ao MMQ comum.
- Chave nova (não havia no fork): `GGML_CUDA_MMQ_FEW_MIN_NCOLS="q8_0=9"`, lista tipo=N que substitui a tabela por tipo só em MUL_MAT. Sem a variável, a tabela de sempre. Patch guardado em `results/multislot/impl8_mmq_few_min_ncols.patch`. Não commitado.
- Binário de teste `bin_wip_t69_ur` (fork f3517086a + o patch). A chave estava no ambiente do processo (`/proc/PID/environ`). O log do servidor não mostra mensagens de INFO do ggml, mas os 8 md5 mudaram em relação à base, o que confirma que outro kernel calculou os produtos.

## Corrida de decisão

`ms_full_run.sh i8q8 4`, o mesmo ambiente da base guardada `full_i7off_n4` (BIN, `LLAMA_MTP_MERGE_MAX_SEQS=1 LLAMA_KPOOL_RANGE_MASK_MULTI=1 LLAMA_KPOOL_DEVTAB=1 LLAMA_KPOOL_SLOT_DIAG=1`, mesmo FULL_ARGS com `--ids2`), mais a chave. Única diferença: o limite das Q8_0.

| | base t68 (guardada) | t69 com q8_0=9 |
|---|---|---|
| geração, 4 quentes (rodada 2) | 592,2 tok/s | 563,4 tok/s |
| passo | 12,58 ms | 13,29 ms |
| aceitação do rascunho | 0,827 | 0,826 |
| GPU0 / GPU1 na geração | 91 % 206 W / 91 % 187 W | 89 % 212 W / 88 % 193 W |
| prefill rodada 1 (ubatch 512, não afetado) | 6790 tok/s | 6782 tok/s |
| geração rodada 1, durante os prefills | 19,9 tok/s | 19,9 tok/s |
| pico de VRAM | 15556 MiB | 15556 MiB |
| CPU da thread principal na geração | 99,8 % | 98,9 % |

- md5 da rodada 2: 5ac26eeb, 4a7c930d, b9f128f3, fdfa9430 (base 97302e02, acb7900a, 8685b00d, f1cdbf2d). Os textos mudam por construção. Com a aceitação igual, o passo (+0,71 ms) é a medida que decide.
- Leitura: nestas RTX 5080, com 8 colunas, o `mul_mat_q_few` mais a quantização à parte é mais rápido que o mmvq Q8_0, mesmo com o q8_1 vindo pronto do produtor. A tabela da RTX 5090 vale aqui para Q8_0.
- Sem ganho, então sem validação (977K, QA, vazamento, KLD não rodados).

## Corridas de GPU

1 corrida (1 servidor). Compilações: t69 e a recompilação de `build/` depois da reversão.

## Estado final

- Fork `$MODELS_DIR/qwen4/llama-p2p`: HEAD f3517086a, árvore limpa, nada commitado nem enviado.
- `build/` recompilado depois da reversão: `libggml-cuda`, `libllama`, `libggml-cpu` iguais por cmp a `bin_wip_t68`. `libggml-base`, `libllama-common`, `libllama-server-impl` e `llama-server` diferem só no hash de commit embutido (f3517086a em `build/`, 2e03d910c em `bin_wip_t68`, que foi compilado antes do commit) e no build-id (29 bytes no `libggml-base`). Código igual.
- Binários novos: `$MODELS_DIR/qwen4/bin_wip_t69{,_ur}` (contêm a chave, código não commitado, não usar).
- Nenhum `llama-server` rodando. nvidia-smi às 03:32: GPU0 1 MiB, 0 %, 60 W. GPU1 1 MiB, 0 %, 55 W.
- Nenhuma linha "NVRM: Xid" desde 03:20. Swap 0. `pin_server.sh` (PID 8376) intacto. Produção, scripts de serviço, `bin_q4_*`, `$LLAMA_UPSTREAM_DIR` e as portas 8080/8082 não tocados.
- Anomalias: nenhuma queda, travamento ou falta de memória.
- Arquivos novos em `results/multislot/`: `full_i8q8_n4.*`, `full_server_i8q8_n4.log`, `impl8_build_t69.out`, `impl8_rebuild_t68.out`, `impl8_mmq_few_min_ncols.patch`. Log de build `results/build_t69.log`. `live_slot0..3.txt` receberam os textos (acrescentados).

## O que ainda pode subir o tok/s com vários agentes

Medido: com os 4 quentes a geração fica em 91 % / 91 % de uso a 206 W / 187 W, contra 98-100 % e 330-356 W no prefill sozinho, e a thread principal a ~99 % de CPU. Na rodada 1 (um gerando enquanto outro faz prefill) o uso foi 78-81 % / 86-89 %. No regime misto da rodada 7, 95-96 % / 99 %. O tempo ocioso que resta é o da geração pura, ~9 % por placa, com watts baixos, típico de passos feitos de kernels pequenos e esperas. Pela tabela por kernel do contexto curto (passo de ~11 ms na GPU0), as parcelas que crescem de 2 para 8 tokens são os experts do MoE (+1,2 ms, próprio do lote), o all-reduce (+0,8 ms, 84 por passo a 16 us) e as Q8_0 densas (+1,0 ms, das quais 0,54 ms são `quantize_mmq_few_q8_1`). Inferência, sem medida: (1) fazer o produtor q8_1 escrever direto no formato do `mul_mat_q_few` pode tirar parte desses 0,54 ms (até ~4 % do passo) sem trocar o kernel do produto, (2) o trabalho do host por passo (F5: ~500 sincronizações e ~340 lançamentos fora de grafo com a thread principal saturada) e a chave do cache de grafos com a forma (F2.4) atacam a ociosidade de ~9 %, (3) juntar all-reduces não tem fonte encontrada. Nenhuma delas muda a decisão desta etapa.
