#!/usr/bin/env bash
# slot_ab.sh (2026-12-04): slot save/restore time at 121K, batched meta get/set off vs on. Same binary (build/bin).
R=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/results; L=$R/slot_ab.txt; SL=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/slots
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
for mode in ${MODES:-off son}; do
  case $mode in off) E="";; son) E="GGML_META_GET_N=1 GGML_META_SET_N=1";; esac
  env $E PORT=8081 bash $R/getn_serve.sh --slot-save-path $SL > $R/slot_$mode.log 2>&1 &
  for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && break; sleep 1; done
  python3 - "$mode" <<'PY' | while read l; do log "$l"; done
import json, sys, time, hashlib, urllib.request
m = sys.argv[1]
def post(path, b):
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081" + path,
        data=json.dumps(b).encode(), headers={"content-type": "application/json"}), timeout=7200))
base = open("$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/p128k.txt", encoding="utf-8").read()
code = open("$MODELS_DIR/p2p_dual_rtx5080/mtp/code_src.txt", encoding="utf-8").read()
turn = base + "\n\n<tool_output>\n" + code[:17000] + "\n</tool_output>\nResumo do arquivo acima:"
d = post("/completion", {"prompt": base, "n_predict": 1, "id_slot": 0, "cache_prompt": True, "temperature": 0})
print(m, "cold", d["timings"]["prompt_n"])
t = time.time(); r = post("/slots/0?action=save", {"filename": f"ab_{m}.bin"}); print(m, "save", r["n_saved"], f"{time.time()-t:.2f}s", r["timings"])
t = time.time(); r = post("/slots/0?action=restore", {"filename": f"ab_{m}.bin"}); print(m, "restore", r["n_restored"], f"{time.time()-t:.2f}s", r["timings"])
d = post("/completion", {"prompt": turn, "n_predict": 64, "id_slot": 0, "cache_prompt": True, "temperature": 0})
print(m, "turn cache_n", d["timings"].get("cache_n"), "prompt_n", d["timings"]["prompt_n"], "md5", hashlib.md5(d["content"].encode()).hexdigest()[:8])
PY
  SP=$(ps -eo pid,args | awk '$2 ~ /src\/build\/bin\/llama-server$/ {print $1}'); [ -n "$SP" ] && kill -INT $SP; wait
  rm -f $SL/ab_$mode.bin
done
log "SLOT AB DONE"
