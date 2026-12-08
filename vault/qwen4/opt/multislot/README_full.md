# Medidor de vários agentes com contexto cheio

Mede 1, 2 e 4 agentes simultâneos que juntos ocupam cerca de 977K tokens do contexto de 1M (`-np 4 --kv-unified`),
com temperatura 0. Um N por execução: cada N precisa de servidor novo porque o KV enche.

## Arquivos

- `ms_full.py`: cliente. Fatia `ctx1m/context.txt` em N partes sem sobreposição, corta cada uma em
  `total * chars_por_token / N` caracteres e acrescenta uma pergunta fixa curta. Envia os N pedidos juntos por
  `/completion` com `stream`, `cache_prompt` falso, `id_slot` 0..N-1, seed fixa. Amostra `nvidia-smi` a 1 Hz na corrida
  inteira (`OUT.gpu.csv`) e a CPU da thread principal do servidor a 4 Hz (com `--server-pid`).
- `ms_full_run.sh`: sobe o servidor de teste (PORT 8081, UB 512, LANES 4, CTX 1048576), confere processo, `/health` e log,
  roda o cliente sob `taskset -c 16-31`, para o servidor com SIGINT e imprime a memória das GPUs e os Xid do `journalctl -k`.
- `ms_full_watch.sh`: vigia por PID e arquivo marcador, sai só no fim ou em anomalia.

## Fases medidas

- A, prefill: por pedido `prompt_n`, `prompt_ms`, `prompt_per_second`. Taxa agregada = tokens de prompt somados dividido
  pelo tempo da liberação até o primeiro token gerado do último pedido. Uso e watts por GPU, pico de VRAM e CPU da thread
  principal nessa janela.
- B, geração: `--npredict` tokens por pedido. tok/s por pedido, tok/s agregado na janela em que todos geram (contado pelos
  trechos do fluxo), soma dos `predicted_per_second` do servidor, aceitação do rascunho, passo (`predicted_ms / draft_n`),
  uso e watts por GPU, md5 de cada conteúdo.
- C, `--round2`: mesmos prompts com outra pergunta no fim e `cache_prompt` verdadeiro, mesmos slots. Mede tempo até o
  primeiro token e geração com os N slots quentes. Confira `prompt_n` e `cache_n` do round 2: `prompt_n` grande quer dizer
  que o servidor reprocessou o prompt inteiro.

## Comandos

Em cada caso o servidor tem de estar parado (`pgrep -x llama-server` vazio). O rótulo precisa ser novo.

```
cd $MODELS_DIR/qwen4/opt/multislot
FULL_ARGS="--round2 --save-text" nohup ./ms_full_run.sh r1 1 -- > ../../results/multislot/full_r1_n1.out 2>&1 &
echo $!
```

O `echo $!` dá o RUN_PID. Vigia (SERVER_PID 0 lê o PID do arquivo `.spid`):

```
./ms_full_watch.sh r1 1 0 RUN_PID 90
```

N = 2 e N = 4, cada um depois do anterior terminar e o servidor parar:

```
FULL_ARGS="--round2 --save-text" nohup ./ms_full_run.sh r1 2 -- > ../../results/multislot/full_r1_n2.out 2>&1 &
FULL_ARGS="--round2 --save-text" nohup ./ms_full_run.sh r1 4 -- > ../../results/multislot/full_r1_n4.out 2>&1 &
```

Variáveis de ambiente do servidor entram antes do `--`, argumentos extras do servidor depois:
`./ms_full_run.sh r2 4 LLAMA_MTP_MERGE=0 -- --no-warmup`. `KEEP=1` deixa o servidor rodando.
`SERVE=caminho` troca o script de serviço.

## Opções do cliente (via FULL_ARGS)

`--total 977000` alvo de tokens de prompt somados. `--npredict 600`. `--ctx 1048576`. `--chars-per-token 3.36` (estimado
do prompt do `pp977.sh`: 3283477 caracteres deram 977307 tokens). Ajuste depois de ver o `prompt_n` real.
`--progress` pede `prompt_progress` no fluxo. Recusa se `total + npredict * N (* 2 com round2) + margem` passar de `--ctx`.
O arquivo de contexto só tem 3283477 caracteres, então o teto prático é cerca de 970K tokens com 3,36 caracteres por token.

## Saídas em `results/multislot/`

`full_RÓTULO_nN.jsonl` (cabeçalho, uma linha por pedido, uma linha de resumo por round), `.gpu.csv`, `.run.log`,
`full_server_RÓTULO_nN.log`, e os marcadores `.started`, `.bench_end`, `.spid`, `.done` (primeira palavra `OK` ou `FAILED`).

## Vigia: códigos de saída

0 fim bom, 2 corrida sumiu sem marcador, 3 prazo, 4 servidor morreu, 5 sem crescimento por 10 min, 6 GPU abaixo de 5 %
por ~2 min com o cliente ativo, 8 Xid, 9 swap cresceu, 10 RSS do servidor, 11 marcador diz FAILED, 12 argumentos.

## Mudanças depois da validação em servidor real (2026-12-07 21:50-22:30, ver fullctx.md)

- `ms_full_run.sh`: o script de serviço usa `bin_wip_t43_ur` por padrão, e o run passa `BIN=bin_wip_t45_ur` (outro `BIN=` no
  ENV prevalece). O filtro de erros da partida ignora duas linhas benignas do fork ("common_fit_params: failed to fit ...
  abort" e "backend offload failed for seq_id=N"), que antes faziam o run recusar o benchmark.
- `ms_full.py`: `--npredict2` (padrão 1500) para a rodada 2, que é a medida de geração com os N agentes no contexto cheio
  (na rodada 1 o prefill é um slot depois do outro e os primeiros terminam de gerar antes do último começar). Q2 pede uma
  resposta longa. `--stagger1/--stagger2 S`: o pedido k sai k*S s depois da liberação (ordem de chegada fixa: com a corrida
  livre o primeiro slot lançado muda de uma execução para outra e muda o texto com temperatura 0). Pico de RSS do
  servidor. `--chat-budget N`: `/v1/chat/completions` em fluxo com `reasoning_budget_tokens` N (0 = chat sem orçamento).
- Suposições conferidas: `timings` vem no último trecho do fluxo (completion e chat), um trecho por token com MTP,
  `id_slot` respeitado com `cache_prompt` falso, a rodada 2 reprocessa só 535 tokens por slot (`cache_n` = prompt - 535),
  3,04 a 3,61 caracteres por token conforme a fatia (com o arquivo inteiro dividido em N fatias o total fica ~977K).
