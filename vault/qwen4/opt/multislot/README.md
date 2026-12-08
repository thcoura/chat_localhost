# Medidor de geração com vários slots

Scripts deste trabalho (ver BRIEF.md). Resultados em `qwen4/results/multislot/`. Validados e usados em 2026-12-07 (ver `measurements.md`).

## Scripts

- `ms_bench.py OUT.jsonl --port 8081 --n 1,2,3,4 --npredict 600 --temp 0 [--prompt-file F] [--budget N] [--endpoint completion|chat] [--label TEXT] [--server-pid PID]`
  Para cada N envia N pedidos simultâneos (barreira), `id_slot` 0..N-1, `cache_prompt: false`, semente fixa, prompts diferentes
  (fatias de 6000 caracteres de `prompt_20k.txt` seguidas de "Resumo:"). Antes roda cada prompt sozinho uma vez e guarda o md5.
  Por N relata tok/s agregado (parede e só geração), tok/s médio por pedido, aceitação do rascunho, MATCH ou DIFFERENT por pedido,
  uso e potência médios por GPU na janela de geração e CPU da thread principal do servidor (com `--server-pid`).
  Opções extras: `--no-solo` (sem baseline), `--ignore-eos` (força n_predict exato), `--slice-chars`, `--seed`, `--marker FILE`.
  Cada linha do JSONL tem `type` igual a header, solo, request ou summary.
- `ms_run.sh LABEL [VAR=valor ...] -- [argumentos extras do servidor]`
  Recusa se houver `llama-server` ou se faltar `results/reason_eval/r2.done`. Sobe `PORT=8081 UB=512 LANES=4 serve_qwen4_tensor.sh`,
  espera `/health` (120 s), confere processo e linhas de erro, roda o `ms_bench.py` e para o servidor com SIGINT (espera 60 s por PID).
  Variáveis: `BENCH_ARGS` (argumentos do `ms_bench.py`) e `KEEP=1` (deixa o servidor rodando).
- `ms_prof.sh LABEL N SECONDS`
  Com o servidor já rodando na 8081, inicia N gerações longas e grava a thread principal com `perf record -F 3999 -g` por SECONDS.
  Escreve `results/multislot/prof_LABEL_N.txt` (por símbolo e por objeto compartilhado) e deixa o `.data` ao lado.
  Variável `CG` troca o modo de grafo de chamadas (padrão `-g`).

## Medições planejadas

Produção t18, temperatura 0, N de 1 a 4:

    ms_run.sh base_t0 -- 

O mesmo sem MTP (`--spec-type none` como argumento extra NAO desliga o MTP: a opção acumula na lista, o log mostra
`types = none,draft-mtp`; usar a cópia do script de serviço com `--spec-type none` no lugar):

    SERVE=$MODELS_DIR/qwen4/results/multislot/serve_tensor_nomtp.sh ms_run.sh nomtp_t0 --

Rascunho greedy (o `MTPMERGE` cai para 0 sozinho):

    ms_run.sh greedy_t0 SPECSAMPLING=greedy --

Endpoint de chat com orçamento de raciocínio:

    BENCH_ARGS="--endpoint chat --budget 28672" ms_run.sh chat_budget --

Perfil de 4 slots, com o servidor deixado ligado por outra execução (`KEEP=1`):

    KEEP=1 BENCH_ARGS="--n 1" ms_run.sh keep_t0 --
    ms_prof.sh base_t0 4 20

Depois do perfil parar o servidor com `kill -INT PID` e conferir a memória das GPUs.

## Notas

Mudanças de 2026-12-07 (validação): `ms_bench.py` relata `step_ms` (predicted_ms / draft_n, ou / tokens sem MTP), CPU do
processo inteiro, ocupação das CPUs 14 e 15 e trocas de contexto involuntárias da thread principal por segundo, e guarda o
texto com `--save-text`. `--ignore-eos` põe um logit bias e com isso desliga o caminho dos candidatos top-64 (amostra o
vocabulário inteiro na CPU): não usar em medida de velocidade. `ms_run.sh` aceita `SERVE=`. `ms_prof.sh` deixa os pedidos
terminarem sozinhos (relatam draft_n) e registra os tokens decodificados durante o perf (via /slots) para normalizar por passo.
Com temperatura 0 a saída de um slot depende das células que outros slots ociosos deixaram no KV unificado: comparar md5
só entre corridas com o mesmo histórico de pedidos desde o início do servidor.

Os rótulos não podem repetir: `ms_run.sh` recusa se `server_LABEL.log` já existir.
Com `--no-solo` todos os pedidos saem como NOBASE. Com temperatura diferente de 0 o md5 não precisa coincidir.
