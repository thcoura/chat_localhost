#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Perfil multi-agente do Qwen3.8-27B: 4 slots com pool de KV unificado.
# Cada agente (slot) mantém seu próprio cache; os slots dividem o mesmo pool.
# Um agente sozinho ainda pode usar o contexto inteiro.
# Base: serve_qwen38.sh (mesmo split, KV q4_0, YaRN).
#
# Medido (2026-11-27) a 640K: 1 agente 60 tok/s; 4 juntos 182 tok/s agregado (45,5 cada);
#   cache por agente retido (23K tokens: 8,2 s frio, 1,4 s ao voltar); 1 slot com 200K > ctx/4 OK.
#   Teto (busca binária + stress): 675840 PASS, 679936 OOM no decode em lote (margem ~36 MiB).
#   Pool cheio a 660K: 4 agentes x 164K concorrentes, 4/4 agulhas OK, 377 s total (~1740 tok/s).
#
# Uso:  bash serve_qwen38_np4.sh               (porta 8080)
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
export NP=${NP:-4}
export CTX=${CTX:-675840}   # 660K: teto medido (679936 = OOM no decode em lote)
exec $MODELS_DIR/serve_qwen38.sh --kv-unified "$@"
