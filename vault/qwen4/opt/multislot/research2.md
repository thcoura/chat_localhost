# O que resta no passo de geração com 4 agentes em contexto cheio: pesquisa e orçamento (2026-12-08 09:30)

Pesquisa por subagente, só leitura (internet, código em 1aee4af60 e o rastreio `results/multislot/full_nsys_t75g_G.sqlite`,
159 passos de 12,92 ms sob rastreio, 12,33 ms sem ele). Fatos da web lidos por ferramenta que resume a página.

## Candidatas que saíram com evidência
| # | candidata | evidência | ganho esperado | saída | custo |
|---|---|---|---|---|---|
| A | `-t 1 -tb 1` (threads de CPU do grafo) | a parte de CPU do grafo (get_rows do embedding e da tabela por camada) roda com OpenMP de 8 threads, e o vigia de pinagem põe 7 delas numa CPU lógica. libgomp gira em espera quando há mais threads que CPUs. Discussão 3210 do llama.cpp recomenda 1 thread com tudo na GPU | desconhecido, até ~0,1 a 0,2 ms por passo | idêntica | 1 corrida, sem compilar |
| B | pacote de host: entradas num pacote só (+0,83 % medido), busca antecipada da tabela por camada desligada em lote pequeno (`madvise` por página, 128 linhas por decode: 0,046 ms pelo microteste, upstream tem "off by default"), sincronizações ociosas puladas (+0,8 % medido) | rastreio e medidas anteriores | ~2,2 % somados | idêntica | 1 corrida de decisão, validação e AIME uma vez |
| C | troca entre placas como nó do grafo CUDA, um grafo por decode e placa | vLLM tem all-reduce próprio seguro para grafo CUDA em 2 GPUs só com PCIe (contador na placa, sem estado de host por chamada). Aqui a folga entre kernels dentro de um grafo tem média 1,2 us e na fronteira grafo/troca 2,4 a 2,8 us, em ~174 fronteiras por passo | 0,12 a 0,29 ms por passo (1,0 a 2,3 %), inferência | idêntica | mudança estrutural, risco de travamento por espera ativa dentro do grafo |

## Fechados pela pesquisa
- Número de trocas por passo: 87 (alvo 80 = 40 camadas x 2, catch-up 2, rascunho 2 e os do top-k). O fork já junta as
  trocas de ramos independentes. Não sobra par sem dependência. Técnicas publicadas que reduzem rodadas (Ladder
  Residual, Kraken, TokenWeave) exigem retreino ou outro hardware, e mudam a saída.
- Custo de uma troca: mediana 11,5 us com 8 linhas, dos quais ~5,4 us são fio no slot Gen4 x4 (~6 GB/s). Fixo pela
  topologia.
- Amostragem: os candidatos das 8 linhas já vêm numa busca só por placa (~4 us de cópia). Nada a juntar. Amostragem na
  placa com split por tensor: sem fonte.
- Desequilíbrio entre as placas: o estável é ~26 us por passo (0,2 %). O resto do que a GPU1 espera veio de duas
  paradas de ~7,4 ms da GPU0 dentro de um lançamento de grafo, na janela do rastreio, de causa desconhecida e
  possivelmente do próprio rastreio.
- MoE com 8 tokens: 2 lançamentos por camada, um especialista pesa ~0,7 MB e cabe no cache da placa. Agrupar por
  especialista sem mudar a ordem da soma não tem fonte e ficaria abaixo de 1 %. O que o upstream faz para lotes
  maiores muda a saída.

## Orçamento do passo (sob rastreio, 12,92 ms, GPU0 / GPU1)
| linha | ms | classe |
|---|---|---|
| alvo, 30 camadas Gated DeltaNet | 2,66 / 2,65 | próprio do modelo |
| alvo, 40 subgrafos FFN/MoE | 3,11 / 3,13 | próprio do modelo |
| alvo, 10 camadas de atenção esparsa com indexador | 3,26 / 3,25 | próprio do modelo em contexto cheio |
| alvo, cabeça de saída e top-k | 0,30 / 0,30 | próprio do modelo |
| catch-up e rascunho do MTP | 0,77 | próprio do modelo |
| troca entre placas, parte fixa (~6 us x 87) | ~0,52 | só sai com a troca dentro do grafo (C), valor desconhecido |
| troca entre placas, fio | ~0,45 | próprio da topologia (slot x4) |
| troca, espera pela outra placa | 0,10 / 0,12 | quase tudo as duas paradas do rastreio |
| transições grafo/troca (~174 por passo) | 0,32 | removível com C, 0,12 a 0,29 |
| pausa antes do alvo: cópia de entradas | ~0,10 | removível, medido (B) |
| pausa antes do alvo: sincronizações ociosas | ~0,04 | removível, medido (B) |
| pausa antes do alvo: madvise da tabela por camada | ~0,05 | removível, microteste (B) |
| pausa antes do alvo: CPU do grafo com OpenMP | ~0,11 | desconhecido, A decide |
| pausa antes do alvo: amostragem do rascunho e lançamento | resto de 0,47 / 0,54 | depende do token |
| pausa antes do rascunho | 0,30 / 0,35 | cópias removíveis (B), amostragem depende do token |
| pausa antes do catch-up | 0,07 / 0,10 | removível, até esse teto |

Leitura: ~10,1 ms do passo (78 %) são grafos do próprio modelo e ~0,45 ms o fio entre as placas. O que é removível
com técnica conhecida soma de 0,5 a 0,75 ms (4 a 6 %), nas candidatas A, B e C.

## Fontes
llama.cpp PR 19378, 22299, 32851, 28999, 22522, 17004, 25532, 23287, 30196, 33586, 32065 e discussion 3210
(https://github.com/ggml-org/llama.cpp). vLLM `csrc/custom_all_reduce.cuh` e `custom_all_reduce.py`. FlashInfer PR
9736 e 6532. Ladder Residual https://arxiv.org/abs/2501.06589 . libgomp (GOMP_SPINCOUNT).
