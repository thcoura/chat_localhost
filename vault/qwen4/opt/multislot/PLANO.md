# Plano de otimização: vários agentes com contexto cheio no Qwen4 (split por tensor)

## O OBJETIVO, texto do usuário, sem paráfrase (reler antes de ordenar frentes, de fechar etapa e de escrever repasse)
> Máximo número de tokens/segundo com contexto cheio em prefill e geração. Explorar todas as alternativas em
> split-tensor sem perder qualidade e precisão do modelo. Não pare até não puder mais extrair trabalho das GPUs.
> Utilize as métricas de utilização e consumo de potência individual de cada GPU. Máx 400W/GPU. Esse novo goal é para
> execução de múltiplos agentes no modelo.

Esclarecimento do usuário (08/12): a meta é tok/s. Potência e utilização são só o sinal físico de que o trabalho está
sendo extraído. 400 W é teto, não alvo.

Conferência obrigatória, quatro perguntas, antes de ordenar, fechar ou delegar:
1. Regime: o número é de CONTEXTO CHEIO, com VÁRIOS AGENTES, em prefill ou em geração? Número de contexto curto, de um
   agente ou de teste de qualidade não ordena frentes.
2. Métrica: a decisão está em tok/s? Uso e watts por placa entram como leitura de ociosidade.
3. Qualidade: a mudança mantém a saída, ou passou nos portões (md5 com o mesmo histórico, QA, vazamento, AIME)?
4. Esgotamento: existe ociosidade MEDIDA nesse regime com causa conhecida? Se existe, a frente não está fechada e a
   alternativa não é "opcional". Os alvos numéricos deste plano (O1 a O8) são marcos, não o fim.
Quando a regra do custo das corridas e o "não pare" do objetivo apontarem para lados opostos, dizer isso ao usuário
em vez de escolher em silêncio.

## Contexto

Objetivo do usuário (goal ativo): máximo de tokens por segundo com contexto cheio, em prefill e em geração, para
vários agentes usando o modelo ao mesmo tempo. Só split por tensor. Sem perda de qualidade nem de precisão. Uso e
watts de cada GPU em toda medida, máximo 400 W por placa. Não parar enquanto houver trabalho a extrair das GPUs.
O usuário autorizou reescrever o fork no que for preciso.

Por que o plano existe: a otimização feita até o t18 mediu um pedido de cada vez. Com vários agentes o servidor
desperdiça capacidade em três pontos distintos, todos medidos em 07/12. O plano fixa objetivos com número e a ordem
das frentes, e proíbe hipótese sem fonte ou sem medida.

Sistema: 2 x RTX 5080 de 16 GB, fork `$MODELS_DIR/qwen4/llama-p2p` (HEAD e41dda02c), Qwen4-35B-A3B
UD-Q3_K_XL, `-sm tensor -ub 512 -np 4 --kv-unified`, 4 lanes, contexto de 1M, rascunho MTP de 1 token.

## Linha de base medida (07/12, `bin_wip_t45_ur`, temperatura 0, ~977K tokens somados)

| métrica | 1 agente | 2 agentes | 4 agentes |
|---|---|---|---|
| prefill agregado | 9112 tok/s | 7565 | 6741 |
| GPU0 / GPU1 no prefill | 96 % 339 W / 99 % 327 W | 85 % 299 W / 90 % 279 W | 79 % 270 W / 87 % 252 W |
| geração agregada, todos com contexto cheio | 229 tok/s | 248 | 395-405 (448-452 com `LLAMA_MTP_MERGE_MAX_SEQS=1`) |
| passo de geração | 7,7 ms | 14,9 ms | 18 ms (16 ms) |
| GPU0 / GPU1 na geração | 88 % 184 W / 88 % 162 W | 74 % 185 W / 79 % 169 W | 67-73 % 177 W / 67-75 % 161 W |
| geração de um agente enquanto outro faz prefill | não se aplica | 8 tok/s | 6 a 15 tok/s |
| pico de VRAM por placa | 15518 MiB | 15526 | 15534 |

Fontes dos números: `qwen4/opt/multislot/fullctx.md`, `measurements.md`, `implementation.md`, `RESULTADOS_QWEN4.md`.

## Objetivos (cada um com métrica, base e alvo)

| # | objetivo | métrica | base | alvo | natureza do alvo |
|---|---|---|---|---|---|
| O1 | Prefill com vários agentes não perde para o prefill de um | tok/s agregado com 4 agentes | 6741 | 9000 ou mais | teto medido: 9112 com 1 agente |
| O2 | Placas cheias em todo o prefill | uso e watts por placa | 79 % 270 W / 87 % 252 W | 95 % ou mais e ~330 W nas duas | referência medida com 1 agente |
| O3 | Agente gerando não para quando outro entra | tok/s do agente durante o prefill de outro, e maior pausa entre tokens | 6 a 15 tok/s | curva medida para cada valor do botão de prioridade, o usuário escolhe o ponto. Referência externa: 25 tok/s por usuário | MLPerf v5.0 interativo: 450 ms até o primeiro token e 40 ms por token |
| O4 | Geração cresce com o número de agentes | tok/s agregado com 4 agentes quentes | 395-405 (499 com as duas chaves já escritas) | etapa 1: 600. Teto estimado 700 a 800 | etapa 1: referência externa, no vLLM cada um de 4 pedidos mantém 65 % da velocidade de 1 (336 de 514 tok/s), o que aqui daria ~600. Teto: conta sobre os 36 % de pausa medidos, a confirmar |
| O5 | Placas ocupadas na geração | ocupação real (rastreio) e watts | ~60 % ocupadas, ~170 W | 90 % ou mais ocupadas. Watts reportados, sem alvo de 400 W | a geração não usa o orçamento de potência: Splitwise ("the token phase does not"), RTX 4090 a ~300 de 450 W, e o teste sintético local dá ~180 W a 100 % em carga limitada por memória. Os 400 W só são alcançáveis no prefill |
| O6 | Um agente sozinho não piora | medição padrão de 977K | prefill 9102, geração 261,5, md5 cc7e71c4 | igual, mesmo md5 | regra do usuário |
| O7 | Qualidade e precisão intactas | md5 com o mesmo histórico, QA de 977K, teste de vazamento, AIME com 4 agentes | QA 81/83, vazamento nulo em contexto curto, AIME 91,7 % (high) | iguais, e vazamento nulo também em contexto cheio e com temperatura acima de 0 | regra do usuário |
| O8 | Robustez | Xid, quedas, VRAM, estado salvo e restaurado | nenhum Xid em 07/12, pico 15534 MiB | nenhum, pico até 15,9 GiB | regra do usuário |

## Frentes de trabalho

### F0. Inventário do que já existe (antes de escrever código em qualquer frente)
- Motivo: os mesmos problemas já foram atacados no llama.cpp e em forks. Reescrever o que existe é desperdício.
- Item: conferir no fork (`git log`, código) se estão presentes, e avaliar portar os que faltam:
  - PR 32519 (merged 21/11): o indexer só monta os grupos das sequências do lote.
  - PR 32520 (merged 01/12): slot ocioso de 34k deixava o ativo em 7,97 ms por token, depois 3,02.
  - PR 29510 (merged 02/11): `kv_rows` para o cache unificado.
  - PR 31391: pausa na troca de slot de 824 para 85 ms.
  - PR 33007 (rascunho): seleção como listas de linhas por token, 4 x 31K de ~78 para ~139 tok/s agregados.
  - PR 33993 (aberto): kernel do indexer em blocos para 2 a 6 tokens, 3,49x com 4 tokens.
  - PR 33873 (rascunho): pula o indexer quando há poucos grupos.
  - PR 31004 (rascunho): cache de grafos CUDA por forma.
- Aceite: tabela "presente, equivalente próprio, ausente" para cada um, com a decisão de portar ou não.
- RESULTADO (07/12 23:35, `inventory.md`): o fork já tem os PRs 32519, 32520, 29510, 31391 e 32065, e equivalente
  próprio do 33007 (com ordem determinística), do 31156 e do 25919. Faltam e interessam: a forma na chave do cache de
  grafos CUDA (PR 31004, para F2.4) e o orçamento de prompt por passo dos forks de servidor (F1.2, F1.3). O PR 33993
  só interessa com lotes de 3 a 7 tokens, que não ocorrem com 4 agentes e MTP. O PR 33873 não se aplica. Para F8 o
  fork já tem `--kv-unified-per-slot`, desligado.

Cada frente traz a evidência (medida aqui ou fonte externa), a ação, o critério de aceite e o risco para a saída.
Nada entra em execução sem evidência. Ideia sem medida nem fonte vai ao usuário antes de gastar GPU.

### F1. Escalonamento entre prefill e geração (serve O1, O2, O3)
- Evidência medida: o lote de 2048 tokens é enchido com o prompt de um slot (`tools/server/server-context.cpp:4465`)
  e cada agente gerando recebe um passo por lote. Com lote misto as lanes param de se sobrepor (41 % do tempo sem
  nenhuma lane com trabalho), 711 instanciações de grafo em 2 s, ocupação de 95 % para 62 %.
- Evidência externa:
  - Todos os motores maiores dão a vez primeiro a quem gera e limitam os tokens de prompt por passo (vLLM "batches
    all pending decode requests before scheduling any prefill", TensorRT-LLM, SGLang, TGI, LMDeploy).
  - O limite deve ser múltiplo inteiro do pedaço: no Sarathi-Serve um pedaço de 257 custa +32 % de prefill contra 256,
    e com 2048 o custo de fatiar é quase nulo. Lá o orçamento sai de um limite de tempo entre tokens (512 no estrito,
    2048 no relaxado).
  - No llama.cpp o upstream recusou a ideia duas vezes (PR 10718 em rascunho, PR 14343 fechado, issue 29175 fechada
    como "not planned"). Forks a implementaram com medida: Piggidragon PR 24 (`--prefill-budget`), prompt de 19,7k:
    sem limite 1,7 tok/s de geração e 841 de prompt, limite 64 dá 11,1 e 393. Piggidragon PR 25
    (`--concurrent-prefill`, segundo contexto na mesma memória, um pedaço por vez): 21,9 de geração e 516 de prompt.
  - Ordem entre prompts pendentes: menos tokens restantes primeiro, com envelhecimento após 8 voltas (Piggidragon
    PR 25). O PR 69 da CambrianTech só gira o ponteiro de percurso (um prefill de 1,5k atrás de um de 18k caiu de 23,4
    para 8,2 s sem atrasar o grande). Prioridade estrita para a geração sem
    válvula deixa o prefill sem vez (discussion 26022).
- Itens:
  - F1.1 Tirar as perdas fixas do lote misto, cada uma atrás de chave: pedaço pequeno de geração fora das lanes do
    prompt, busca dos logits só quando a lane vai ser reusada, atalho do rascunho MTP no prompt por sequência
    (`qwen4/opt/multislot/scheduling.md`, itens F1 a F3). Aceite: prefill com outros agentes gerando sobe de ~6000 para
    perto de 9000 tok/s, md5 com o mesmo histórico idêntico.
  - F1.2 Botão de prioridade: limite de pedaços de prompt por volta quando há agente gerando. O valor sai da conta
    e das fontes (pedaços inteiros, como no Sarathi-Serve), não de varredura. Aceite: dois pontos medidos, o padrão
    proposto e o comportamento de hoje.
  - F1.3 Ordem entre slots com prompt pendente: hoje vence o menor índice a cada volta e interrompe um prefill em
    curso. Aceite: tempo até o primeiro token de cada agente medido antes e depois.
  - F1.4 Cenário de medição novo: 3 agentes quentes gerando e o 4º entra com 240K tokens.
  - F1.5 Só se F1.1 e F1.2 não bastarem: prefill em contexto próprio sobre a mesma memória, como no Piggidragon PR 25.
    A leitura do nosso código diz que uma lane a mais não cabe na VRAM e que as lanes se ordenam por camada, então
    isto pede projeto antes de qualquer código.
- Risco para a saída: muda a ordem dos lotes, então o md5 só se compara com o mesmo histórico. Um pedido sozinho não
  passa por nenhuma das chaves.

### F2. Geração com vários agentes em contexto cheio (serve O4, O5). Em execução por subagente desde 22:38.
- Evidência medida: com 4 agentes as placas ficam 60 % ocupadas e 36 % do tempo é pausa da CPU. A lista de grupos do
  cache é remontada e reenviada a cada passo (~1,4 ms, contra 0,03 a 0,05 ms com 1 agente). 55 % dos passos remontam o
  grafo. O indexer pontua cada token contra os grupos de todos os slots (1,89 contra 0,30 ms por passo).
- Evidência externa:
  - O mesmo custo foi medido no upstream: o indexer "gathered, scored and ranked the k-pools of every sequence in a
    unified cache, and only then masked" (PR 32519). Os mantenedores dizem que ainda falta um kernel próprio.
  - PR 33007 (rascunho): seleção por listas de linhas, Qwen4 com 4 slots: 4 x 31K de ~78 para ~139 tok/s. Aviso de
    lá: o top-k devolve os grupos sem ordem fixa e a geração só ficou reprodutível ordenando pela célula.
  - vLLM: a lista do indexer era refeita na CPU entre passos e "the GPU idled". Passou a ser atualizada na GPU
    (PR 58449 do vLLM). É o mesmo caso de F2.2.
  - SGLang e vLLM guardam as chaves do indexer por sequência, em páginas ou anel por pedido. Sustenta F2.5.
  - Grafos com forma variável: PR 31004 (cache por forma, até 8 por contexto). TensorRT-LLM captura grafos separados
    por tamanho. Sustenta F2.4.
- Itens:
  - F2.1 Chaves que já existem (`LLAMA_KPOOL_RESERVE_SEQS`, `LLAMA_KPOOL_NEW_CHUNK`, `LLAMA_KPOOL_RANGE_MASK`): medir
    antes de escrever código.
  - F2.2 Listas e máscaras de grupos mantidas entre passos, ou descrição por faixa para cada sequência.
  - F2.3 Indexer pontuando só os grupos do slot do token.
  - F2.4 Forma estável do grafo de geração.
  - F2.5 Células de cada slot contíguas no cache compartilhado (mudança estrutural, causa de fundo de F2.2 e de parte
    de F1). Só se F2.2 a F2.4 não bastarem para o alvo.
- Aceite: O4 etapa 1 e O5, com O6 e O7.
- Risco para a saída: F2.3 muda o que o kernel calcula nas entradas mascaradas. Exige a QA de 977K e fica atrás de
  chave.
- Estado em 07/12 23:05 (o subagente parou ao entrar o modo de plano, nada commitado, árvore do fork com as mudanças
  F2.2 e F2.3 misturadas, uma fila de medição dele ainda termina sozinha):
  - F2.1 medido: nenhuma chave existente mantém as células de cada agente contíguas (a célula nova é sempre a primeira
    livre). `LLAMA_KPOOL_AFFINE=0` com 1 agente a 977K: 261,5 -> 236,7 tok/s (-9,5 %), mesmo md5. É o custo das listas
    de grupos que vários agentes pagam hoje.
  - F2.3 escrito e medido (`bin_wip_t47_ur`, `LLAMA_KPOOL_RANGE_MASK_MULTI=1`, desligado por padrão): 4 agentes
    463,8 -> 499,0 tok/s (+7,6 %, passo 16,4 -> 15,4 ms, GPU0 81 % 183 W, GPU1 84 % 167 W), 1 agente igual. md5 da
    rodada 1 idêntico (4 de 4). A rodada 2 difere por ordem de chegada dos pedidos e a prova de identidade ainda
    falta (rodada com ids já tokenizados).
  - F2.2 escrito, não compilado (`LLAMA_KPOOL_DEVTAB=1`: tabelas de grupos persistentes nas placas).
  - Validação de F2.3 feita pela fila do subagente depois disso: 2 agentes 252,7 -> 279,5 tok/s (+10,6 %). md5 dos 9
    pedidos de contexto curto iguais aos da base. Medição padrão de 977K: prefill 9067,5, geração 261,8, md5 cc7e71c4.
    Falta o teste de estado e a prova da rodada 2.
  - Ao retomar: fechar a prova de F2.3, commitar F2.3 sozinho, compilar e validar F2.2, depois F2.4.

### F3. Rascunho MTP sob concorrência (serve O4)
- Evidência medida: `LLAMA_MTP_MERGE_MAX_SEQS=1` rende +12 a +13 % com 4 agentes em contexto cheio e muda o texto de
  1 pedido em 4. MTP desligado é pior (415 contra 643 tok/s com 4 pedidos em contexto curto).
- Evidência externa: upstream declara o MTP paralelo "highly suboptimal" (PR 23269). Em outros motores o rascunho
  vira custo com muitos fluxos: vLLM com MTP de 5 tokens dá 2,16x com 1 fluxo e 0,92x com 32 (arXiv 2611.12737),
  Qwen3.6-27B no llama.cpp perde 28 % com 4 pedidos, e o vLLM tem `disable_by_batch_size`. Aqui, com rascunho de 1
  token, o MTP ainda ganha com 4 pedidos. torad-labs PR 128 iguala o tamanho dos rascunhos entre slots.
- Itens: F3.1 decidir o padrão de `LLAMA_MTP_MERGE_MAX_SEQS` depois de O7. F3.2 forma estável do contexto do MTP
  (96 % dos passos remontados com 4 slots em contexto curto). F3.3 repetir MTP ligado contra desligado com 4 agentes
  em contexto cheio (só foi medido em contexto curto), usando a cópia do script que desliga o MTP de fato.

### F4. Trabalho de GPU por passo (serve O4, O5)
- Evidência medida (contexto curto, 1 para 4 pedidos, por passo): especialistas do MoE +1,2 ms, matmuls densas Q8_0
  +1,0 ms (saem do caminho rápido a partir de 5 colunas, limite ajustado numa RTX 5090), troca entre placas +0,8 ms.
- Evidência externa:
  - "MoE latency is governed by the number of activated experts" (arXiv 2511.02237). Com 256 especialistas e 8 por
    token, 2 tokens ativam ~16 distintos e 8 tokens ~57 (conta do pesquisador). O método do artigo muda o
    roteamento, logo muda a saída: fora do plano.
  - PR 32065 do llama.cpp: kernel de poucas linhas para o MoE, 1,07x com 8 tokens numa RTX 5090. O limite do caminho
    rápido é 9 tokens em Ada e Blackwell.
  - Troca entre placas: no decode o limite é o número de idas e voltas, não a banda (medição em 2 x 2080 Ti). A troca
    interna ganha do NCCL com lote até 16 (PR 32851). Juntar trocas: nenhuma fonte encontrada.
- Itens: F4.1 repetir o perfil por kernel em contexto cheio depois de F2. F4.2 limite do caminho rápido das Q8_0 até
  8 colunas, coerente com o limite de 9 do upstream. F4.3 só medir quanto do crescimento é dos especialistas
  distintos, que é próprio do modelo e não se elimina sem mudar a saída.
- Risco para a saída: muda a numérica. Cada item exige a QA de 977K.

### F5. Trabalho do host por passo (serve O5)
- Evidência medida: 503 sincronizações e 342 lançamentos fora de grafo por passo com 4 pedidos (0,2 a 0,5 ms).
  Amostrador com orçamento de raciocínio corrigido por `LLAMA_RBUDGET_CANDIDATES=1` (passo 20,9 para 17,7 ms).
- Evidência externa: PR 25919 do llama.cpp (aberto) faz o mesmo que `LLAMA_RBUDGET_CANDIDATES` para a amostragem na
  GPU, com ~5 %. Amostragem na GPU com split por tensor: nenhuma fonte encontrada.
- Itens: F5.1 sincronizações sem nada pendente. F5.2 pinagem das threads (todas no mesmo núcleo físico hoje). Não
  pôde ser medida porque o vigia de pinagem repina a cada 3 s. F5.3 decidir o padrão de `LLAMA_RBUDGET_CANDIDATES`.

### F6. Troca de pedido num slot (serve O3, O4)
- Evidência medida: parada de 0,6 s na mediana e até 4,5 s a cada troca, ~8 % do tempo na fila do AIME.
- Evidência externa: issue 30252 do llama.cpp (travas de até 5,4 s com `--cache-idle-slots` e cache unificado). O
  PR 31391 baixou a pausa de 824 para 85 ms.
- Itens: F6.1 conferir se o fork tem o PR 31391. F6.2 medir no perfil o que a parada faz antes de propor mudança.

### F8. Um agente não derruba os outros (serve O8)
- Evidência medida: em 07/12 três pedidos grandes estouraram o contexto compartilhado de 1M e o pedido que já rodava
  terminou com HTTP 500.
- Evidência externa: relato de 4 agentes num `llama-server` com cache unificado em que o estouro abortou as 4
  requisições, corrigido com limite por slot (`--kv-unified-per-slot`, blog de Tobias Liauw).
- Itens: F8.1 feito no inventário: hoje o estouro derruba TODOS os agentes com HTTP 500 e apaga o cache de todos.
  O fork tem `--kv-unified-per-slot`, desligado. Com 262144 por slot a soma não estoura, mas nenhum agente passa de
  262K: é decisão do usuário. F8.2 recusar o pedido que não cabe em vez de derrubar os que rodam (código próprio). Aceite: o cenário do estouro repetido sem erro para os outros agentes.

### F7. Qualidade e precisão (serve O7). Corre junto com todas as frentes.
- F7.1 Teste de vazamento entre conversas em contexto cheio e com temperatura acima de 0 (o de 07/12 foi em contexto
  curto e temperatura 0).
- F7.2 md5 só com o mesmo histórico de pedidos em servidor novo, base rodada duas vezes.
- F7.3 QA de 977K para toda mudança de numérica.
- F7.4 Medição padrão de 977K de um pedido para toda mudança.
- F7.5 AIME com 4 agentes como controle de qualidade em tarefa, ao fim de cada etapa que mude a numérica.

## Ordem e portões

0. Etapa 0: F0, só leitura. Portão: a tabela de inventário. Pode mudar a ordem dos itens de F2 e F6.
1. Etapa A (em curso, parada no modo de plano): F2.1 a F2.4. Portão: tabela de O4, O5, O6, O7.
2. Etapa B: F1.1 a F1.4. Portão: tabela de O1, O2, O3 e a curva do botão de prioridade.
3. Etapa C: F3, F5, F6, F8 e as decisões de padrão. Portão: as mesmas tabelas.
4. Etapa D: F4 em contexto cheio. Portão: QA de 977K.
5. Etapa E: F2.5, só se os alvos não tiverem sido atingidos.
6. Fim: F7.1 e F7.5 completos. Promoção para a produção só com ordem do usuário.
Ao fim de cada etapa: registro em `RESULTADOS_QWEN4.md`, commit e push com auditoria, e relato com veredito e
base -> novo.

## Método de medição (igual em todas as etapas)
- ORÇAMENTO DE CORRIDAS (ordem do usuário de 07/12 23:35: cada corrida custa energia e dinheiro, nada de preencher
  gráfico). Por mudança: uma corrida da candidata com 4 agentes em contexto cheio contra a base já guardada. Medição
  padrão de 977K e teste de estado uma vez por binário final da etapa. QA de 977K só quando a numérica muda. Sem
  corridas com 2 agentes, sem repetição em contexto curto, sem varredura. Sem ganho claro (~2 %) na primeira corrida,
  abandonar e registrar. Antes de rodar, perguntar se o resultado pode mudar a decisão.
- `qwen4/opt/multislot/ms_full.py` e `ms_full_run.sh` com 1, 2 e 4 agentes somando ~977K, ordem de chegada fixa.
- Uso e watts por placa a 1 Hz, pico de VRAM, memória do servidor, CPU da thread principal.
- Servidor novo a cada corrida. Duas bases diferem ~2 %: diferença dentro disso não é ganho.
- Candidata contra a base direta. Sem varredura.
- O texto de cada agente sai em `results/multislot/live_slot0..3.txt` para acompanhar com `tail -f`.

## Regras fixas
- Só `-sm tensor`. Não mexer nos clocks. Reset de GPU só com ordem.
- Pesquisar na internet antes de cada frente e citar a fonte. Ideia própria sem fonte vai ao usuário antes da GPU.
- Comportamento novo atrás de chave, com o antigo como padrão, até passar em O6 e O7.
- Nada vai para a produção sem ordem. A produção (`serve_qwen4_exp.sh`, `bin_q4_t18`) não é tocada.
- Execução por subagentes Opus e Sonnet. O Fable só coordena, confere e relata.

## Decisões que são do usuário
- O ponto do botão de prioridade entre prefill e geração (O3), depois de ver a curva.
- Ligar por padrão as opções que mudam o texto de parte dos pedidos (`LLAMA_MTP_MERGE_MAX_SEQS`,
  `LLAMA_RBUDGET_CANDIDATES`).
- Parar o vigia de pinagem para medir F5.2.
- Ligar ou não `--kv-unified-per-slot` (protege os agentes do estouro, limita cada um a uma fração do contexto).
- Promover para a produção.

## Fontes externas
Pesquisas de 07/12, lidas por ferramenta que resume a página. Conferir na origem antes de citar em outro lugar.
Relatórios locais: `qwen4/opt/multislot/research.md`, `scheduling.md`.
- Escalonamento: vLLM https://docs.vllm.ai/en/latest/configuration/optimization.html , Sarathi-Serve
  https://arxiv.org/html/2403.02310 , DistServe https://arxiv.org/abs/2401.09670 , TensorRT-LLM
  https://nvidia.github.io/TensorRT-LLM/1.3.0/features/paged-attention-ifb-scheduler.html , SGLang
  https://docs.sglang.io/advanced_features/server_arguments.html
- llama.cpp upstream: PR https://github.com/ggml-org/llama.cpp/pull/10718 , PR
  https://github.com/ggml-org/llama.cpp/pull/14343 , issue https://github.com/ggml-org/llama.cpp/issues/29175 ,
  discussion https://github.com/ggml-org/llama.cpp/discussions/26022 , issue
  https://github.com/ggml-org/llama.cpp/issues/30252 , PR https://github.com/ggml-org/llama.cpp/pull/23269
- Forks: https://github.com/Piggidragon/llama.cpp/pull/24 , https://github.com/Piggidragon/llama.cpp/pull/25 ,
  https://github.com/tultr/llama.cpp/pull/4 , https://github.com/CambrianTech/llama.cpp/pull/69 ,
  https://github.com/torad-labs/llama.cpp/pull/128 , https://github.com/wguerlich/llama-server-slot-patches
- Rascunho sob concorrência: https://arxiv.org/html/2611.12737v2 , https://arxiv.org/html/2406.14066v1 ,
  https://docs.vllm.ai/en/v0.16.0/api/vllm/config/speculative/
- Vários agentes num servidor: https://www.tobiasliauw.de/four-agents-one-cache-why-my-llm-server-killed-every-session-at-once/
- Sem fonte encontrada: limite de tempo entre tokens específico para agentes de código, e qualquer medição com 1M de
  contexto e 4 agentes.
- Atenção esparsa e cache com vários fluxos: https://github.com/ggml-org/llama.cpp/pull/32519 ,
  https://github.com/ggml-org/llama.cpp/pull/33007 , https://github.com/ggml-org/llama.cpp/pull/33993 ,
  https://github.com/ggml-org/llama.cpp/pull/33873 , https://github.com/ggml-org/llama.cpp/pull/29510 ,
  https://github.com/ggml-org/llama.cpp/pull/32520 , https://github.com/ggml-org/llama.cpp/issues/32181 ,
  https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b , https://www.lmsys.org/blog/2026-08-26-qwen-flash-next ,
  https://developer.nvidia.com/blog/co-designing-sparse-attention-for-efficient-long-context-inference/
- MoE em lote pequeno: https://github.com/ggml-org/llama.cpp/pull/32065 , https://arxiv.org/abs/2511.02237
- Grafos CUDA com forma variável: https://github.com/ggml-org/llama.cpp/pull/31004 ,
  https://github.com/ggml-org/llama.cpp/pull/31156 ,
  https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog20_Tuning_CUDA_Graph_Batch_Sizes_for_Higher_Output_Throughput.html
- Troca entre placas: https://github.com/ggml-org/llama.cpp/pull/22299 ,
  https://github.com/ggml-org/llama.cpp/pull/32851 , https://ai-muninn.com/en/blog/pcie-allreduce-dual-2080ti
- Potência na geração: https://arxiv.org/html/2311.18677v2 ,
  https://zolotukhin.ai/blog/2026-06-13-tensor-core-prefill-cuda-graphs-rtx-5090-zinc-nvidia-decode/
- Um dado externo contra o split por tensor, registrado e não seguido porque o usuário fixou o modo: em 2 x RTX 5090
  o MoE A3B fez 175,75 tok/s em tensor e 191,69 em camadas (PR 22299).
- Sem fonte encontrada: watts na geração numa RTX 5080, amostragem na GPU com split por tensor, juntar trocas entre
  placas, tabela de tok/s por número de sequências para modelos A3B no llama.cpp.

## Verificação de ponta a ponta (ao fim de cada etapa)
1. `qwen4/opt/multislot/ms_full_run.sh` com 1, 2 e 4 agentes, base e candidata, em servidores novos: tabela de O1 a
   O5 com uso e watts por placa e pico de VRAM.
2. Cenário F1.4 (3 agentes gerando e o 4º entrando) para O3.
3. md5 de cada pedido com o mesmo histórico, base rodada duas vezes.
4. `qwen4/opt/pp977.sh`: md5 cc7e71c4, prefill ~9100, geração ~261 tok/s (O6).
5. QA de 977K (`qwen4/opt/qa_t43.sh` como modelo) quando a numérica mudar: 81/83 com a agulha de H2.
6. `qwen4/opt/state_func.sh` para cada chave nova.
7. `journalctl -k` sem Xid, nenhum servidor sobrando, VRAM livre ao fim.

## Estado ao apresentar este plano (07/12 23:20)
- Feito e commitado no fork: `LLAMA_MTP_MERGE_MAX_SEQS` (9e588ecef), `LLAMA_RBUDGET_CANDIDATES` (e41dda02c).
- Escrito, medido e não commitado: F2.3 (`bin_wip_t47_ur`). Escrito e não compilado: F2.2.
- A árvore do fork está com F2.2 e F2.3 misturados. A primeira ação ao sair do modo de plano é separar e commitar
  F2.3 depois da prova que falta.
- Produção intacta (`serve_qwen4_exp.sh`, `bin_q4_t18`).

## Delegação do usuário (08/12 00:00)
"Eu não posso ficar babysitting. Eu vou dormir. Tome decisões sensatas alinhadas com o objetivo."
Como aplico, por decisão minha:
- Sigo o plano sozinho, etapa por etapa, sem parar para perguntar. As escolhas de desenho e os padrões das chaves no
  script de TESTE (`serve_qwen4_tensor.sh`) eu decido e registro com o motivo.
- A produção (`serve_qwen4_exp.sh`, `bin_q4_t18`) continua intocada: a promoção ficou com o usuário no plano que ele
  aprovou, e ela muda o que os agentes dele usam. Deixo pronto um candidato a produção com o que mudou e como promover.
- Sem ação destrutiva, sem reset de GPU, sem mexer em clocks, sem reescrever histórico público.
- Em anomalia (Xid, queda, travamento): parar a linha de trabalho, diagnosticar com evidência, registrar e seguir pelas
  frentes que não dependem dela.
- Subagentes esperam em primeiro plano em vez de encerrar o turno, para não gastar o Fable com paradas intermediárias.

## Estado de execução em 08/12 04:00
Etapas 0, A, B, B2, C e E feitas. F4.2 e F5.1 testados e descartados (sem ganho). Fork em f3517086a, binário
`bin_wip_t68_ur`, candidata `serve_qwen4_multi.sh` com `bin_q4_m68`, não promovida. Tabela de objetivos e o que ficou
em aberto: seção "Fechamento do plano para vários agentes" em `RESULTADOS_QWEN4.md`. Relatórios de cada rodada:
`implementation.md` a `implementation9.md` nesta pasta.

## Correção de rumo (08/12 06:55, depois de o usuário mandar reler o objetivo)
Desvio: fechei a frente de geração ao chegar perto dos alvos O4 e O5, chamei de opcional a única alternativa com
ociosidade medida no regime do objetivo, e ordenei o trabalho seguinte por um número de contexto curto (AIME com
orçamento de raciocínio). Mecanismo: eu trabalhava pelos alvos deste plano e pelo último número medido, não pelo texto
do objetivo, que nem constava deste arquivo nem dos repasses aos subagentes.
Ordem corrigida, toda em contexto cheio com vários agentes:
1. Geração com 4 agentes: adiantar a preparação dos decodes no host (0,6 ms por passo de placas paradas, medido no
   rastreio, causa conhecida). Não é opcional.
2. Prefill com vários agentes: 8436 contra 9081 tok/s. A análise diz que a diferença é trabalho contabilizado.
   Reabrir se aparecer medida nova.
3. Caminho com orçamento de raciocínio em contexto cheio (passo de 20,9 para 17,7 ms com 4 agentes), se os agentes
   usarem orçamento.
