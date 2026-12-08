#!/usr/bin/env bash
# nsys_prod_gen.sh (2026-12-04): decode profile of production q4 v2 (layer, backend sampling) at 1M, 32K-token prefill.
# a 32K-token prefill of code (prompt head of code_121k), 256 generated tokens at temp 0.
N=$MODELS_DIR/qwen4/nsys; export TMPDIR=$N/.tmp; mkdir -p $TMPDIR; L=$N/prod_gen.txt
env LLAMA_KPOOL_RESERVE_SEQS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 \
  GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512 \
  BIN=${PBIN:-$MODELS_DIR/qwen4/bin_q4_v2} NMAX=1 CTX=1048576 \
  nsys profile -f true ${NSYS_EXTRA:-} -o $N/${PNAME:-prod_gen_32k} --trace=cuda,osrt --cuda-graph-trace=node --sample=cpu --cpuctxsw=none \
  $MODELS_DIR/qwen4/serve_qwen4.sh ${PARGS:--ub 256 -ts 54,46 --backend-sampling} > $N/server_prod_gen.log 2>&1 &
NP=$!
for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && break; sleep 1; done
echo "[$(date +%T)] up" >> $L
python3 - <<'PY' >> $L 2>&1
import sys; sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/live"); import live
import os; t = open(os.environ.get("TGP", "$MODELS_DIR/qwen4/prompts/code_121k.txt"), encoding="utf-8").read()[:int(os.environ.get("TGC", "110000"))]
live.header("perfil nsys da geração da produção (layer) a 1M")
live.complete("http://127.0.0.1:8081/completion", {"prompt": t, "n_predict": 1, "temperature": 0, "id_slot": 0, "cache_prompt": True}, "prefill")
import time; time.sleep(2)
d = live.complete("http://127.0.0.1:8081/completion", {"prompt": t, "n_predict": 256, "temperature": 0, "id_slot": 0, "cache_prompt": True}, "geração 256")
print("gen", d["timings"]["predicted_n"], round(d["timings"]["predicted_per_second"], 1), d["timings"].get("draft_n_accepted"), d["timings"].get("draft_n"))
PY
SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
wait $NP
nsys export -t sqlite -f true -o $N/${PNAME:-prod_gen_32k}.sqlite $N/${PNAME:-prod_gen_32k}.nsys-rep > /dev/null 2>&1
rm -rf $TMPDIR; echo "[$(date +%T)] NSYS PROD DONE" >> $L
