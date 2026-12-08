#!/usr/bin/env bash
# run_getn.sh (2026-12-04): batched meta get_tensor_n for context checkpoints. Same binary, 3 loads: off / check / on.
# p16k cold, then one ~5K turn (same as nsys_turn). Reports turn prompt_ms and md5 of the 64 generated tokens.
R=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/results; L=$R/getn.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
for mode in ${MODES:-off check on}; do
  case $mode in off) E="";; check) E="GGML_META_GET_N_CHECK=1";; on) E="GGML_META_GET_N=1";; scheck) E="GGML_META_GET_N=1 GGML_META_SET_N_CHECK=1";; son) E="GGML_META_GET_N=1 GGML_META_SET_N=1";; esac
  env $E PORT=8081 bash $R/getn_serve.sh > $R/getn_$mode.log 2>&1 &
  for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && break; sleep 1; done
  python3 - "$mode" <<'PY' | while read l; do log "$l"; done
import json, sys, hashlib, urllib.request
base = open("$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/p16k.txt", encoding="utf-8").read()
code = open("$MODELS_DIR/p2p_dual_rtx5080/mtp/code_src.txt", encoding="utf-8").read()
def req(p, n):
    b = {"prompt": p, "n_predict": n, "temperature": 0, "seed": 1, "id_slot": 0, "cache_prompt": True}
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/completion",
        data=json.dumps(b).encode(), headers={"content-type": "application/json"}), timeout=3600))
d = req(base, 1); t = d["timings"]; print(sys.argv[1], "cold", t["prompt_n"], round(t["prompt_ms"]))
for k in (1, 2):
    p = base + "\n\n<tool_output>\n" + code[:17000*k] + "\n</tool_output>\n"
    d = req(p, 64); t = d["timings"]
    print(sys.argv[1], f"turn{k} cache_n", t.get("cache_n"), "prompt_n", t["prompt_n"], "prompt_ms", round(t["prompt_ms"], 1), "md5", hashlib.md5(d["content"].encode()).hexdigest()[:8])
PY
  SP=$(ps -eo pid,args | awk '$2 ~ /src\/build\/bin\/llama-server$/ {print $1}'); [ -n "$SP" ] && kill -INT $SP; wait
  grep -hE "check .* (reads|writes)" $R/getn_$mode.log | tail -3 | while read l; do log "$mode $l"; done
done
log "GETN DONE"
