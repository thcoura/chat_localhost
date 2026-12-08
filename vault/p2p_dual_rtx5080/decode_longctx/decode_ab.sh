#!/usr/bin/env bash
# decode_ab.sh: single-stream generation speed at long context with the REAL server (llama-server, same flags as
# serve_qwen38_np4.sh: ctx 675840, YaRN, q4_0 KV, layer split, -ts/-ot), A/B of the flash-attention path.
#   prefa_kvu       : library before the kv_rows/vec fix, -np 4 --kv-unified (what the user's server runs today)
#   fix_kvu         : library with the port of upstream PR #32520, -np 4 --kv-unified
#   fix_np1         : fix library, -np 1 without unified KV (regular vec path)
#   fix_kvu_rowsoff : fix library, -np 4 --kv-unified, LLAMA_KV_ROWS_DISABLE=1
# One request per run: prompt (128K or 300K tokens) + 128 generated tokens, temp 0. Server timings are recorded.
set -u
D=$(cd "$(dirname "$0")" && pwd); B=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/src/build/bin
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
CTX=675840; SCALE=$(python3 -c "print(round($CTX/262144, 4))")
FLAGS=(-m "$M" --alias qwen3.8-27b --jinja --chat-template-file $MODELS_DIR/qwen38_template.jinja -c $CTX -ngl 999
       --split-mode layer -ts 33,31 -ot 'blk\.34\.=CUDA0,blk\.(35|37)\.ffn_.*=CUDA0' -fa on -ctk q4_0 -ctv q4_0
       --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
       --host 127.0.0.1 --port 8080)
log() { echo "[$(date '+%F %T')] $*" >> $D/results/decode_ab.txt; }
health() { curl -sf -m 3 http://127.0.0.1:8080/health >/dev/null; }
pgrep -x llama-server && { log "ABORT: llama-server already running"; exit 1; }
bash $MODELS_DIR/p2p_dual_rtx5080/llama_ab/snapshot_state.sh $D/results/state_before.txt
for cfg in prefa_kvu fix_kvu fix_np1 fix_kvu_rowsoff; do
  E=(X=1); NP=(-np 4 --kv-unified)
  case $cfg in prefa_kvu) E=(LD_LIBRARY_PATH=$D/libs_prefa);; fix_np1) NP=(-np 1 --no-kv-unified);; fix_kvu_rowsoff) E=(LLAMA_KV_ROWS_DISABLE=1);; esac
  env "${E[@]}" $B/llama-server "${FLAGS[@]}" "${NP[@]}" > $D/results/server_$cfg.log 2>&1 &
  SPID=$!; ok=0
  for i in $(seq 1 600); do health && { ok=1; break; }; kill -0 $SPID 2>/dev/null || break; sleep 1; done
  log "$cfg load ok=$ok after ${i}s"
  if [ $ok = 1 ]; then
    for P in p128k p300k; do
      python3 - "$D/prompts/$P.txt" > $D/results/resp_${cfg}_$P.json <<'PY'
import json, sys, urllib.request
p = open(sys.argv[1], encoding="utf-8").read()
body = {"prompt": p, "n_predict": 128, "temperature": 0, "seed": 1, "id_slot": 0, "cache_prompt": False}
r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/completion", data=json.dumps(body).encode(),
                           headers={"content-type": "application/json"}), timeout=7200)
print(r.read().decode())
PY
      log "$cfg $P $(python3 -c "
import json,sys,hashlib; d=json.load(open('$D/results/resp_${cfg}_$P.json')); t=d['timings']
print(f\"prompt_n={t['prompt_n']} pp={t['prompt_per_second']:.1f} gen_n={t['predicted_n']} tg={t['predicted_per_second']:.2f} md5={hashlib.md5(d['content'].encode()).hexdigest()[:8]}\")" 2>&1)"
    done
  fi
  kill -TERM $SPID 2>/dev/null; for i in $(seq 1 30); do kill -0 $SPID 2>/dev/null || break; sleep 1; done; kill -0 $SPID 2>/dev/null && kill -KILL $SPID
done
log "DECODE AB DONE"
