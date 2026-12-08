# Brief recebido do usuário (2026-12-03), "apenas para informação"

Resumo do que foi passado e do que já está medido ou confirmado nesta máquina.

Confirmado localmente (não depende da brief):
- GPU1: PCIe 4.0 x4 pelo chipset (nvidia-smi: gen max 4, width current 4; README da pasta). Resolve o conflito x4/x8.
- Build 6d8a888 tem --spec-type com draft-mtp, draft-dflash e draft-dflash2; --spec-draft-n-max, --spec-draft-p-min, -md.
- GGUF UD-Q3_K_XL traz a camada MTP (qwen35.nextn_predict_layers = 1; blk.64.nextn.* carregados como "unused").
- -sm tensor aceita KV q4_0 neste build, ao contrário do multi-gpu.md. KL contra o layer: 0,0026 (32K) / 0,0033 (128K).
- NCCL presente (modo T_nccl rodou em llama_ab).
- Display no iGPU, NVIDIA só para cálculo (memória nvidia_blackwell_gpu_config).

Pontos da brief para o plano:
- MTP: varrer n-max 2 a 4, medir em parallel 1. MTP não é bit-exato com o greedy serial (relato hackmd).
- DFlash2: draft próprio z-lab/Qwen3.8-27B-DFlash2 (1,92B). Exige baixar o modelo de rascunho.
- vLLM NVFP4 + MTP em 2x 5070 Ti (sm_120): 54 tok/s ctx 0, 64 a 64K. NVFP4 pode custar qualidade (PPL 6,12 para 6,49 num relato).
- ExLlamaV3/TabbyAPI tem TP de consumidor e EXL3 com MTP. Sem benchmark em 2 GPUs.
- Regra da brief: o agente não aplica o perfil pnow. Observação: config/reload.sh desta pasta reaplica power.py gpu --apply
  após recarregar o driver, por pedido anterior do usuário (2026-12-01).
- Lacuna: nenhum benchmark público em 2x RTX 5080 com uma pelo chipset.

Fontes: as listadas na brief original (recipes.vllm.ai, sudoingX/qwen38-mtp, PR #22673, hackmd thc1006, HF discussions,
forums.developer.nvidia.com, ai-muninn, level1techs).
