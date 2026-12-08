# Itens em aberto depois do fechamento: o que a evidência fecha e o que pede corrida (2026-12-08 04:15)

Análise por subagente, só leitura, com os arquivos da última versão (`bin_wip_t68_ur`) e o código em f3517086a.
Resultado: dos cinco itens, quatro ficam fechados pela evidência e um pede uma corrida (rastreio da geração).

## 1. Prefill com 4 agentes ~7 % abaixo do de um: FECHADO, é trabalho contabilizado
- Referência certa: o pedido sozinho de 977K (9081 tok/s), porque a taxa do prefill depende das células ocupadas no
  cache e não da posição no próprio prompt. O slot 0 a 160-200K faz 9643 tok/s e o pedido sozinho no mesmo ponto 9644.
- Conta no tempo do servidor (`results/multislot/full_server_i7qaon_n4.log` contra
  `results/server_pp977_s977_l3_s1x_i3_i7on.log`): a janela de 4 agentes leva 115,80 s, o pedido sozinho na mesma
  ocupação 107,62 s. Diferença 8,18 s. Nos trechos com agente gerando: 7,13 s a mais. Nesses trechos houve 950 passos
  de geração, e um passo sozinho medido na mesma corrida custa 7,53 ms: 950 x 7,53 = 7,15 s. O passo de geração custa
  exatamente o passo sozinho.
- O resto (1,05 s, 1,9 %) bate com o MTP refazendo os últimos 16384 tokens de cada um dos 3 prompts a mais
  (inferência).
- Tirando o tempo da geração: 977392 / (115,80 - 7,13) = 8994 tok/s, 1,0 % abaixo de 9081, dentro do ruído.
- Divisão dos 7 %: ~87 % são os 1800 tokens gerados pelos agentes que já terminaram o prompt (trabalho útil) e ~13 %
  o MTP por conversa. Sobreposição perdida: ~0.
- GPU1 a 99-100 % com menos watts: a diferença de ~19 W aparece em todos os regimes e até ociosa (59,7 contra 54,6 W),
  é da placa. O uso de 100 % nos trechos com geração vem de kernels curtos e do kernel de troca em espera ativa, que o
  nvidia-smi conta como ocupado. A GPU1 está em PCIe 4.0 x4 e a GPU0 em Gen5 x16. No rastreio antigo a espera pela
  outra placa era 1,1 % (GPU0) e 0,4 % (GPU1) da janela, e a GPU1 chegava primeiro em 61 % das trocas.

## 2. Pausa na troca de pedido num slot (F6): FECHADO para o regime otimizado
- Mecanismo confirmado: `update_prompt_cache` (`tools/server/server-context.cpp:1903-1945`) roda na thread principal
  e salva de forma síncrona o estado da conversa que sai. Todos os slots param.
- Quando dispara: slot escolhido por LRU e não vazio, ou escolha por prefixo comum com menos da metade aproveitada.
  `cache_prompt=false` não evita o salvamento.
- Custo pelo log do AIME de 07/12: 630 trocas com salvamento, 937,8 s em 12962 s (7,2 %). Linear no tamanho do slot
  que sai, ~0,13 ms por token.
- Com um agente por slot em conversa longa a pausa NÃO acontece: o pedido seguinte estende a própria conversa. Medido
  com 227-268K em cache por slot: 0,2 ms entre a seleção e o lançamento.
- Só ocorre com mais conversas que slots, ou histórico reescrito. Opções para esse caso: `--cache-ram 0` (sem pausa,
  a conversa despejada refaz o prefill), salvamento assíncrono (exige código, risco de corrida).

## 3. Pinagem das threads (F5.2): FECHADO, teto de 1,4 %
- Thread principal com 4 pedidos: 74 % em espera ativa da troca entre placas, 1,8 ms por passo de trabalho próprio.
- Teto sem nenhuma suposição: se a CPU 15, ocupada 10 % do tempo, parasse a principal por completo nesse tempo e todo
  o 1,8 ms estivesse no caminho crítico: 0,18 ms em 12,58 ms, 1,4 %. Realista: 0,3 a 0,5 % (inferência). Abaixo do
  ruído entre corridas, uma corrida não separaria.

## 4. Células contíguas por agente (F2.5): FECHADO, menos de 1 %
- Os 9,5 % medidos com um agente eram a montagem e o envio das listas pelo host a cada passo. As tabelas nas placas
  (`LLAMA_KPOOL_DEVTAB`) tiraram exatamente isso: 497,5 -> 591,9 tok/s.
- O que sobra é a consulta às tabelas na placa, ~10 MB por passo por placa: 0,1 a 0,5 % do passo (inferência pelo
  código). No prefill, 0,3 a 1,1 %, e existe também com um agente.
- A corrida de decisão que eu tinha proposto não mede isso: com um agente as tabelas nas placas nunca são usadas.

## 5. Prova do limite na geração com 4 agentes: UMA corrida
- A leitura de uso de 91-93 % conta como ocupado o kernel que só espera a outra placa. Um rastreio leve de 2 s
  (`results/multislot/full_nsys.sh` com GTRACE=graph) mais `opt/multislot/nsys_gen_split.py` separa, por placa e por
  passo: grafos, troca entre placas (espera pela outra placa e resto) e pausas acima de 200 us com o que o host fazia.
- Critério. O rastreio infla o passo: X = passo sob o rastreio menos 12,58 ms. Prova o limite: grafos mais o resto da
  troca dão 88 % ou mais do passo nas duas placas, pausas menos X até ~0,3 ms, espera pela outra placa até 0,3 ms.
  Refuta: pausas menos X de 0,5 ms ou mais com trabalho do host dominando.

## Resultado do item 5: o rastreio NÃO prova o limite, sobra ~0,6 a 0,7 ms por passo (2026-12-08 05:06)
Corrida única, `bin_wip_t68_ur` com o conjunto recomendado, 4 agentes quentes em contexto cheio, janela de 2 s
(`results/multislot/full_nsys_t68g_G.sqlite`, `full_nsys_t68g_G.txt`, `opt/multislot/nsys_gen_split.py`).
Passo sob o rastreio 13,08 ms (sem rastreio 12,58: o rastreio infla 0,50 ms). 157 passos na janela.

| por passo | GPU0 | GPU1 |
|---|---|---|
| ocupada (união) | 11,61 ms (88,7 %) | 11,43 ms (87,4 %) |
| grafos | 10,44 ms | 10,36 ms |
| troca entre placas | 1,17 ms (espera pela outra placa 0,09) | 1,07 ms (espera 0,12) |
| pausas acima de 200 us | 1,06 ms | 1,22 ms |
| nas pausas: host sem chamada CUDA | 0,68 ms | 0,69 ms |
| nas pausas: cudaStreamSynchronize | 0,19 ms | 0,20 ms |
| nas pausas: cudaMemcpyAsync | 0,16 ms | 0,16 ms |
| nas pausas: cudaGraphLaunch | 0,01 ms | 0,13 ms |

- A espera pela outra placa é desprezível (0,09 e 0,12 ms): as placas não se atrasam uma à outra.
- Pelo critério combinado antes da corrida (pausas menos a inflação do rastreio até 0,3 ms prova o limite, 0,5 ms ou
  mais refuta): 1,06 - 0,50 = 0,56 ms e 1,22 - 0,50 = 0,72 ms. REFUTA. Ainda há ~0,6 a 0,7 ms por passo (~5 % de
  12,58 ms) com as placas paradas enquanto o host trabalha, e 0,68 ms disso é CPU do host sem nenhuma chamada CUDA
  (amostragem e pós-processamento por slot entre o fim de um passo e o lançamento do seguinte).
- O resto do passo é trabalho de GPU: grafos 10,4 ms e troca 1,1 ms, sem espera entre placas.
- Candidato que isso sustenta: lançar o passo seguinte antes do pós-processamento por slot (texto do token, checagens
  de parada por texto, envio), que hoje roda com as placas paradas. Teto: ~0,68 ms por passo, ~5 %. A parte que tem
  de vir antes do lançamento (amostragem e aceitação do rascunho) não se desloca, então o ganho real é menor que o
  teto e só a medida diz quanto.
