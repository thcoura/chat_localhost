#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Sanitização + inicialização do servidor Qwen3.8-27B (llama.cpp, porta 8080).
#
# Uso:  start_qwen38_server.sh [np4|np1] [--restart]
#   np4 (padrão): 4 slots, KV unificado, 660K  -> serve_qwen38_np4.sh
#   np1         : 1 slot, 682K                  -> serve_qwen38.sh
#   exp         : EXPERIMENTAL v7 (tensor+MTP3+máscara posicional+lanes), 4 slots, 675840 -> serve_qwen38_exp.sh
#   --restart   : derruba o servidor atual mesmo se estiver saudável
#
# Sanitização: confere binário/modelo/template, derruba llama-server órfão ou
# travado, recusa subir se outro processo ocupa a porta ou a VRAM, espera /health.
# Saída 0 = servidor pronto. Log: $MODELS_DIR/qwen38_server.log
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail

DIR=$MODELS_DIR
PORT=8080
LOG=$DIR/qwen38_server.log
STATE=$DIR/.qwen38_server.profile
LLAMA=$LLAMA_UPSTREAM_DIR/build/bin/llama-server
TEMPLATE=$DIR/qwen38_template.jinja
MIN_FREE_MIB=15500        # por GPU; o perfil usa ~15.9 GB de 16.3 GB
LOAD_TIMEOUT=300

PROFILE=np4; RESTART=0
for a in "$@"; do
  case $a in
    np4|np1|exp) PROFILE=$a ;;
    --restart) RESTART=1 ;;
    *) echo "uso: $0 [np4|np1|exp] [--restart]" >&2; exit 2 ;;
  esac
done
case $PROFILE in
  np4) SERVE=$DIR/serve_qwen38_np4.sh ;;
  np1) SERVE=$DIR/serve_qwen38.sh ;;
  exp) SERVE=$DIR/serve_qwen38_exp.sh ;;
esac

log() { echo "[qwen38] $*" >&2; }
healthy() { curl -sf -m 3 "http://localhost:$PORT/health" >/dev/null; }
our_model() { curl -sf -m 3 "http://localhost:$PORT/v1/models" | grep -q '"qwen3.8-27b"'; }

# 1) artefatos
for f in "$LLAMA" "$SERVE" "$TEMPLATE"; do
  [[ -e $f ]] || { log "faltando: $f"; exit 1; }
done
ls $DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf >/dev/null 2>&1 || { log "modelo GGUF não encontrado"; exit 1; }

# 2) servidor já no ar?
if (( ! RESTART )) && healthy && our_model; then
  running=$(cat "$STATE" 2>/dev/null || echo "?")
  if [[ $running == "$PROFILE" ]]; then
    log "servidor já pronto (perfil $running)"; exit 0
  fi
  log "servidor no ar com perfil '$running', pedido '$PROFILE': reiniciando"
fi

# 3) porta ocupada por outro programa?
owner=$(ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -oE '"[^"]+"' | head -1 | tr -d '"')
if [[ -n $owner && $owner != llama-server ]]; then
  log "porta $PORT ocupada por '$owner'; não vou matar processo alheio"; exit 1
fi

# 4) derruba llama-server existente (travado, carregando, perfil errado ou --restart)
if pgrep -x llama-server >/dev/null; then
  log "parando llama-server existente (pids: $(pgrep -x llama-server | tr '\n' ' '))"
  pkill -TERM -x llama-server
  for _ in $(seq 1 20); do pgrep -x llama-server >/dev/null || break; sleep 0.5; done
  pgrep -x llama-server >/dev/null && { log "não saiu com TERM; usando KILL"; pkill -KILL -x llama-server; sleep 1; }
fi

# 5) VRAM livre (outro processo usando GPU derruba o orçamento de contexto)
for _ in $(seq 1 10); do
  ok=1
  while IFS=, read -r idx free; do
    (( free < MIN_FREE_MIB )) && ok=0
  done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
  (( ok )) && break; sleep 1
done
if (( ! ok )); then
  log "VRAM insuficiente (mínimo ${MIN_FREE_MIB} MiB livres por GPU):"
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader >&2
  exit 1
fi

# 6) sobe e espera ficar saudável
log "subindo perfil $PROFILE (log: $LOG)"
rm -f "$STATE"
nohup "$SERVE" > "$LOG" 2>&1 < /dev/null &
PID=$!; disown $PID   # serve_*.sh faz exec: PID = llama-server
for i in $(seq 1 $LOAD_TIMEOUT); do
  if healthy; then
    echo "$PROFILE" > "$STATE"
    log "pronto em ${i}s; VRAM: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ')"
    exit 0
  fi
  if ! kill -0 $PID 2>/dev/null; then
    log "llama-server morreu durante a carga:"; grep -E ' E |error' "$LOG" | tail -5 >&2; exit 1
  fi
  sleep 1
done
log "timeout de ${LOAD_TIMEOUT}s esperando /health"; exit 1
