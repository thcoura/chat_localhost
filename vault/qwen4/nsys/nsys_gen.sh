#!/usr/bin/env bash
# nsys_gen.sh (2026-12-04): decode profile of Qwen4 config B at ~307K: cold p300k (1 token), then 128 tokens answering a
# question about the document (coherent output). Kernels of the generation window show where decode time goes.
N=$MODELS_DIR/qwen4/nsys; export TMPDIR=$N/.tmp; mkdir -p $TMPDIR
CTX=655360 nsys profile -f true -o $N/q4_gen_p300k --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  $MODELS_DIR/qwen4/serve_qwen4.sh -ub 256 -ts 57,43 > $N/server.log 2>&1 &
NP=$!
for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && break; sleep 1; done
python3 - <<'PY'
import sys; sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/live"); import live
base = open("$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/p300k.txt", encoding="utf-8").read()
live.header("perfil nsys da geração do Qwen4 B a ~307K")
d = live.complete("http://127.0.0.1:8081/completion", {"prompt": base, "n_predict": 1, "temperature": 0, "id_slot": 0, "cache_prompt": True}, "p300k frio")
q = base + "\n\nPergunta: em três frases, qual é o tema do DOCUMENTO A?\nResposta:"
d = live.complete("http://127.0.0.1:8081/completion", {"prompt": q, "n_predict": 128, "temperature": 0, "id_slot": 0, "cache_prompt": True}, "geração 128")
t = d["timings"]; print("gen", t.get("predicted_n"), round(t.get("predicted_per_second", 0), 1), t.get("draft_n_accepted"), t.get("draft_n"))
PY
SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
wait $NP
nsys export -t sqlite -f true -o $N/q4_gen_p300k.sqlite $N/q4_gen_p300k.nsys-rep > /dev/null 2>&1
rm -rf $TMPDIR; echo NSYS DONE
