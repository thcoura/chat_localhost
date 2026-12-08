#!/usr/bin/env bash
# slot save/restore test on exp v10 (2026-12-04): cold 307K prefill, save slot 0, restart, restore, then same follow-up turn.
# Compare follow-up output md5 and time with/without restore (reference = same server without restart).
D=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx; SL=$D/slots; L=$D/results/slotsave.txt; U=http://127.0.0.1:8081
log() { echo "[$(date '+%F %T')] $*" >> $L; }
start() { PORT=8081 bash $MODELS_DIR/serve_qwen38_exp.sh --slot-save-path $SL/ > $D/results/server_slotsave_$1.log 2>&1 & SP=$!
  for i in $(seq 1 300); do curl -sf -m 2 $U/health >/dev/null && break; sleep 1; done; log "start $1 after ${i}s"; }
stop() { kill -INT $(ps -eo pid,args | awk '$2 ~ /bin_v10\/llama-server$/ {print $1}'); wait $SP; }
req() { P=$1 N=$2 python3 - <<'PY'
import json, os, time, hashlib, urllib.request
base = open("$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/p300k.txt", encoding="utf-8").read()
code = open("$MODELS_DIR/p2p_dual_rtx5080/mtp/code_src.txt", encoding="utf-8").read()
p = base if os.environ["P"] == "base" else base + "\n\n<tool_output>\n" + code[:17000] + "\n</tool_output>\n"
b = {"prompt": p, "n_predict": int(os.environ["N"]), "temperature": 0, "seed": 1, "id_slot": 0, "cache_prompt": True}
t = time.time(); d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/completion",
    data=json.dumps(b).encode(), headers={"content-type": "application/json"}), timeout=7200)); w = time.time() - t
tm = d["timings"]; print(f"{os.environ['P']} cache_n={tm.get('cache_n')} prompt_n={tm['prompt_n']} pp={tm['prompt_per_second']:.0f} wall={w:.1f}s md5={hashlib.md5(d['content'].encode()).hexdigest()[:8]}")
PY
}
act() { python3 -c "
import json,time,urllib.request;t=time.time()
d=json.load(urllib.request.urlopen(urllib.request.Request('$U/slots/0?action=$1',data=json.dumps({'filename':'p300k.bin'}).encode(),headers={'content-type':'application/json'}),timeout=3600))
print('$1',{k:v for k,v in d.items() if k!='id_slot'},'wall=%.1fs'%(time.time()-t))"; }
pgrep -x llama-server && { log "ABORT server running"; exit 1; }
log "=== slot save/restore test"
start a; log "$(req base 1)"; log "$(act save 2>&1)"; log "ref $(req turn 128)"; stop
log "file $(ls -la $SL/p300k.bin | awk '{print $5}') bytes"
start b; log "$(act restore 2>&1)"; log "restored $(req turn 128)"; stop
start c; log "cold-nocache $(req turn 128)"; stop
rm -f $SL/p300k.bin; log "SLOTSAVE DONE"
