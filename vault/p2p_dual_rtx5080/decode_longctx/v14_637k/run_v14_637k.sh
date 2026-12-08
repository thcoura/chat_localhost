#!/usr/bin/env bash
# run_v14_637k.sh (2026-12-04): items 1 and 5. v14 at ~637K: the 25-question stress QA (streamed to live/live.log),
# energy from the power sampler, slot saved; then the server again under nsys, slot restored, 512 tokens generated
# (decode profile at 637K).
V=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/v14_637k; S=$MODELS_DIR/p2p_dual_rtx5080/longctx/stress
L=$V/progress.txt; SL=$V/slots; mkdir -p $SL; export TMPDIR=$V/.tmp; mkdir -p $TMPDIR
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
pgrep -x llama-server && { log "ABORT server running"; exit 1; }
up(){ ok=0; for i in $(seq 1 600); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done; log "$1 load ok=$ok"; }
down(){ SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 90); do pgrep -x llama-server >/dev/null || break; sleep 1; done; }
PORT=8081 bash $MODELS_DIR/serve_qwen38_exp.sh --slot-save-path $SL > $V/server_qa.log 2>&1 &
up qa
python3 $S/run_stress_live.py $V/qa_v14.jsonl 8081 >> $V/qa.out 2>&1; log "qa exit=$?"
curl -s -X POST "http://127.0.0.1:8081/slots/0?action=save" -H 'content-type: application/json' -d '{"filename":"p637k.bin"}' | head -c 300 >> $L; echo >> $L
down; log "qa server stopped"
# decode profile: restore the 637K slot under nsys, generate 512 tokens
PORT=8081 nsys profile -f true -o $V/v14_gen_p637k --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  bash $MODELS_DIR/serve_qwen38_exp.sh --slot-save-path $SL > $V/server_nsys.log 2>&1 &
up nsys
python3 - <<'PY' 2>&1 | tee -a $L
import json, sys, time, urllib.request
sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/live"); import live
S = "$MODELS_DIR/p2p_dual_rtx5080/longctx/stress"
def post(path, b):
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081" + path, data=json.dumps(b).encode(),
        headers={"content-type": "application/json"}), timeout=7200))
t = time.time(); r = post("/slots/0?action=restore", {"filename": "p637k.bin"}); print("restore", r.get("n_restored"), f"{time.time()-t:.1f}s")
ctx = open(S + "/context.txt", encoding="utf-8").read()
live.header("perfil da geração a 637K (nsys)")
time.sleep(2)
d = live.chat("http://127.0.0.1:8081/v1/chat/completions", {"model": "qwen3.8-27b", "max_tokens": 512, "seed": 7, "id_slot": 0, "cache_prompt": True,
    "messages": [{"role": "system", "content": ctx}, {"role": "user", "content": "Resuma em 5 tópicos a contribuição principal do documento A."}]}, "geração 512 tokens a 637K")
tm = d["timings"]; print("gen", tm.get("prompt_n"), tm.get("predicted_n"), round(tm.get("predicted_per_second", 0), 1), tm.get("draft_n_accepted"), tm.get("draft_n"))
PY
down; log "nsys server stopped"
nsys export -t sqlite -f true -o $V/v14_gen_p637k.sqlite $V/v14_gen_p637k.nsys-rep > /dev/null 2>&1; rm -rf $TMPDIR
log "V14 637K DONE"
