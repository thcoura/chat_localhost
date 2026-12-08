#!/usr/bin/env bash
# mtp_sweep.sh (2026-12-04): generation speed and draft acceptance vs --spec-draft-n-max on exp v11, 121K and 307K.
# Context filled once (first cfg) and saved with the slot API; the other cfgs restore it (no prefill repeated).
# Two chat questions per context, 512 tokens each, production sampling (temp 1.0, top-p 0.95, top-k 20), seed 1.
W=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/mtp_sweep; L=$W/sweep.txt; SL0=$W/slots
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
pgrep -x llama-server && { log "ABORT server running"; exit 1; }
for N in ${NMAX:-3 2 4}; do SL=$SL0/n$N; mkdir -p $SL; rm -f $SL/*.bin
  PORT=8081 bash $MODELS_DIR/serve_qwen38_exp.sh --spec-draft-n-max $N --slot-save-path $SL > $W/server_n$N.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done
  log "nmax=$N load ok=$ok"
  [ $ok = 1 ] && python3 - "$N" "$SL" 2>&1 <<'PY' | while IFS= read -r l; do log "$l"; done
import json, sys, os, time, urllib.request
N, SL = sys.argv[1], sys.argv[2]
def post(path, body, timeout=7200):
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081" + path,
        data=json.dumps(body).encode(), headers={"content-type": "application/json"}), timeout=timeout))
Q = ["Resuma o documento acima em 10 tópicos detalhados.",
     "Liste as 15 informações numéricas mais importantes do documento acima, cada uma com o seu contexto."]
for P in ("p128k", "p300k"):
    base = open(f"$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/{P}.txt", encoding="utf-8").read()
    f = f"{P}.bin"
    if os.path.exists(os.path.join(SL, f)):
        t = time.time(); r = post("/slots/0?action=restore", {"filename": f}); print(f"nmax={N} {P} restore n={r.get('n_restored')} {time.time()-t:.1f}s")
    for k, q in enumerate(Q):
        prompt = post("/apply-template", {"messages": [{"role": "user", "content": base + "\n\n" + q}]})["prompt"]
        t = time.time()
        d = post("/completion", {"prompt": prompt, "n_predict": 512, "seed": 1, "id_slot": 0, "cache_prompt": True})
        tm = d["timings"]; dn, da = tm.get("draft_n", 0), tm.get("draft_n_accepted", 0)
        print(f"nmax={N} {P} q{k+1} cache_n={tm.get('cache_n')} prompt_n={tm['prompt_n']} gen_n={tm['predicted_n']} tg={tm['predicted_per_second']:.1f} "
              f"draft={dn} accepted={da} acc={da/max(dn,1):.3f} wall={time.time()-t:.1f}s")
        if k == 0 and not os.path.exists(os.path.join(SL, f)):
            t = time.time(); r = post("/slots/0?action=save", {"filename": f}); print(f"nmax={N} {P} save n={r.get('n_saved')} {time.time()-t:.1f}s")
PY
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "SWEEP DONE"
