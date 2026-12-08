#!/usr/bin/env bash
# nsys_fork_gen.sh (2026-12-04): decode profile of the fork (layer, KV q4_0, fused FA, MTP n1) at 121K of code.
N=$MODELS_DIR/qwen4/nsys; export TMPDIR=$N/.tmp; mkdir -p $TMPDIR; L=$N/fork_gen.txt
env GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512 \
  BIN=$MODELS_DIR/qwen4/llama-p2p/build/bin NMAX=1 CTX=655360 \
  nsys profile -f true -o $N/fork_gen_121k --trace=cuda,osrt --cuda-graph-trace=node --sample=cpu --cpuctxsw=none \
  $MODELS_DIR/qwen4/serve_qwen4.sh -ub 256 -ts 57,43 > $N/server_fork_gen.log 2>&1 &
NP=$!
for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && break; sleep 1; done
echo "[$(date +%T)] up" >> $L
python3 - <<'PY' >> $L 2>&1
import sys; sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/live"); import live
t = open("$MODELS_DIR/qwen4/prompts/code_121k.txt", encoding="utf-8").read()
live.header("perfil nsys da geração do fork a 121K")
live.complete("http://127.0.0.1:8081/completion", {"prompt": t, "n_predict": 1, "temperature": 0, "id_slot": 0, "cache_prompt": True}, "prefill")
import time; time.sleep(2)
d = live.complete("http://127.0.0.1:8081/completion", {"prompt": t, "n_predict": 256, "temperature": 0, "id_slot": 0, "cache_prompt": True}, "geração 256")
print("gen", d["timings"]["predicted_n"], round(d["timings"]["predicted_per_second"], 1))
PY
SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
wait $NP
nsys export -t sqlite -f true -o $N/fork_gen_121k.sqlite $N/fork_gen_121k.nsys-rep > /dev/null 2>&1
rm -rf $TMPDIR; echo "[$(date +%T)] NSYS FORK DONE" >> $L
