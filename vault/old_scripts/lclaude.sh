#!/usr/bin/env bash
# Abre o Claude Code no Qwen3.8-27B local. Sobe o servidor antes, se preciso.
# Perfil do servidor: QWEN38_PROFILE=exp (padrão desde 2026-12-03, EXPERIMENTAL v7), np4 (estável) ou np1.
# Argumentos repassados ao claude (ex.: lclaude --dangerously-skip-permissions).
set -uo pipefail
$MODELS_DIR/start_qwen38_server.sh "${QWEN38_PROFILE:-exp}" || exit 1
unset ANTHROPIC_API_KEY      # chave real tem precedência sobre o token local
exec claude --settings $CLAUDE_CONFIG "$@"
