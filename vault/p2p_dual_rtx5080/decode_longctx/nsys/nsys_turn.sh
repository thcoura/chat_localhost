#!/usr/bin/env bash
# nsys_turn.sh (2026-12-04): where the time of an agent turn goes on exp v10: cold p300k (cached), then one turn of ~5K tokens
# appended + 128 generated. Only the turn is analysed (kernels after the last host idle gap, turn_split.py).
N=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/nsys; export TMPDIR=$N/.tmp; mkdir -p $TMPDIR
pgrep -x llama-server && exit 1
PORT=8081 nsys profile -f true -o $N/v10_turn_p300k --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  bash $MODELS_DIR/serve_qwen38_exp.sh > $N/v10_turn_p300k.log 2>&1 &
NP=$!
for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && break; sleep 1; done
python3 - <<'PY'
import json, time, urllib.request
base = open("$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/p300k.txt", encoding="utf-8").read()
code = open("$MODELS_DIR/p2p_dual_rtx5080/mtp/code_src.txt", encoding="utf-8").read()
def req(p, n):
    b = {"prompt": p, "n_predict": n, "temperature": 0, "seed": 1, "id_slot": 0, "cache_prompt": True}
    d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/completion",
        data=json.dumps(b).encode(), headers={"content-type": "application/json"}), timeout=7200)); return d["timings"]
t = req(base, 1); print("cold", t["prompt_n"], round(t["prompt_per_second"]))
time.sleep(3)
t = req(base + "\n\n<tool_output>\n" + code[:17000] + "\n</tool_output>\n", 128)
print("turn prompt_n", t["prompt_n"], "pp", round(t["prompt_per_second"]), "prompt_ms", round(t["prompt_ms"]), "gen", t["predicted_n"], "tg", round(t["predicted_per_second"], 1), "gen_ms", round(t["predicted_ms"]))
PY
SP=$(ps -eo pid,args | awk '$2 ~ /bin_v10\/llama-server$/ {print $1}'); [ -n "$SP" ] && kill -INT $SP; wait $NP
nsys export -t sqlite -f true -o $N/v10_turn_p300k.sqlite $N/v10_turn_p300k.nsys-rep > /dev/null 2>&1
rm -rf $TMPDIR; echo done
