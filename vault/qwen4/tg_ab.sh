#!/usr/bin/env bash
# tg_ab.sh (2026-12-04): decode A/B at 1M context, layer q4 v2 flags, backend sampling: 32K-token code prompt prefilled once,
# then 5 x 256 tokens (BINS entries: name=path[@ENV=v,ENV2=v]) at temp 0 from the cached prompt; median tok/s, md5 of the output. Usage: BINS="name=path ..." tg_ab.sh
Q=$MODELS_DIR/qwen4; L=$Q/results/tg_ab.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
for nb in $BINS; do
  name=${nb%%=*}; rest=${nb#*=}; B=${rest%%@*}; XE=(); [ "$rest" != "$B" ] && IFS=, read -ra XE <<< "${rest#*@}"
  env LLAMA_KPOOL_RESERVE_SEQS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512 \
    BIN=$B NMAX=1 CTX=1048576 "${XE[@]}" $Q/serve_qwen4.sh -ngl 999 ${TGARGS:--ub 256 -ts 54,46 --backend-sampling} > $Q/results/server_tg_$name.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; pgrep -x llama-server >/dev/null || break; sleep 1; done
  log "$name load ok=$ok"
  [ $ok = 1 ] && python3 - "$name" 2>&1 <<'PY' | while IFS= read -r l; do log "$l"; done
import sys, json, hashlib, statistics, urllib.request
name = sys.argv[1]; U = "http://127.0.0.1:8081/completion"
import os
t = open(os.environ.get("TGP", "$MODELS_DIR/qwen4/prompts/code_121k.txt"), encoding="utf-8").read()[:int(os.environ.get("TGC", "110000"))]
def req(n):
    b = {"prompt": t, "n_predict": n, "temperature": 0, "id_slot": 0, "cache_prompt": True}
    return json.load(urllib.request.urlopen(urllib.request.Request(U, data=json.dumps(b).encode(), headers={"content-type": "application/json"}), timeout=3600))
req(1)
tg = []; md = set(); acc = []
for i in range(5):
    d = req(256); tg.append(d["timings"]["predicted_per_second"]); md.add(hashlib.md5(d["content"].encode()).hexdigest()[:8]); acc.append(f"{d['timings'].get('draft_n_accepted')}/{d['timings'].get('draft_n')}")
print(f"{name} tg_median={statistics.median(tg):.1f} all={[round(x,1) for x in tg]} md5={sorted(md)} acc={acc[0]}")
PY
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "TG AB DONE"
