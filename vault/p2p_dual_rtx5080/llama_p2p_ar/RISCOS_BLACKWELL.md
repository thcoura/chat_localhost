# Riscos conhecidos de Blackwell (sm_120) que tocam este patch

Fonte: catálogo externo de bugs da arquitetura (catálogo do usuário, rev. 10).
Lido em 2026-12-03. Só os itens que se aplicam ao all-reduce P2P e ao servidor llama.cpp desta pasta.

| Bug | O que é | Onde toca o patch | Estado aqui |
|---|---|---|---|
| B77 / B16 / B39 | Deadlock do driver com uma GPU dirigida por dois threads e dois streams (repro público em Linux, RTX 5090) | allreduce.cu usa, por GPU, o stream de cálculo + `streams[i]` (cópias) + `streams2[i]` (H2D do modo híbrido) | Tudo a partir de UMA thread do host (o repro precisa de duas). Horas de prefill/decode sem travar nesta máquina (driver 620.x). Risco residual para o servidor de longa duração: se travar, o sintoma é processo vivo com `nvidia-smi` lento ou em D-state. Mitigação disponível: `GGML_CUDA_AR_P2P` sem o bit 4 (sem `streams2`). |
| B82 | All-reduce custom do vLLM trava na inicialização em Blackwell só-PCIe | Mesmo tipo de componente (all-reduce próprio entre duas GPUs PCIe) | O caminho padrão do llama.cpp (`GGML_CUDA_ALLREDUCE=internal`) e o nosso não fazem handshake de inicialização entre processos; nenhuma trava observada. |
| B78 | Deadlock P2P via `nvidia_peermem` | Não usado: as cópias peer vão por `cudaMemcpyPeerAsync` com o módulo rtx-p2p, sem GPUDirect/peermem | Não se aplica. |
| B43 | NCCL < 2.27 sem P2P de Blackwell | O build tem NCCL (`GGML_CUDA_NCCL=ON`), mas os modos medidos usam `GGML_CUDA_ALLREDUCE=internal` | Não usado nos números publicados. |
| B52 | Kernel órfão após SIGKILL deixa a GPU a 100 % | Os scripts param o servidor com SIGTERM e esperam; SIGKILL só depois de 30 s | Driver atual recupera sozinho (catálogo: ~2-7 s). |
| B63 / B24 | Travamento total ou Xid 79 sob carga sustentada | Prefill longo deixa as duas GPUs a ~300 W por minutos | Kernel log desde 2026-12-01: só dois Xid 31 (MMU fault, `FAULT_PDE ACCESS_TYPE_VIRT_READ`) às 20:10 de 01/12, do processo `probe` que testava leitura peer (a leitura P2P é a parte quebrada desta plataforma). Nenhum Xid do llama-server. O patch só usa escrita peer e cópia de engine. |
