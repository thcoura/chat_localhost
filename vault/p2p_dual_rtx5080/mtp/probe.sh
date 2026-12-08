#!/usr/bin/env bash
# probe.sh <name> <split: layer|tensor> <extra server args...>: load at the real ctx, one short chat request, report VRAM + timings
B=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/src/build/bin; D=$MODELS_DIR/p2p_dual_rtx5080/mtp
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1); CTX=${CTX:-675840}; SCALE=$(python3 -c "print(round($CTX/262144, 4))")
name=$1; split=$2; shift 2
E=(X=1); SPLIT=(--split-mode layer -ts 33,31 -ot 'blk\.34\.=CUDA0,blk\.(35|37)\.ffn_.*=CUDA0')
[ $split = tensor ] && { E=(GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1); SPLIT=(-sm tensor); }
env "${E[@]}" ${PENV:-} $B/llama-server -m "$M" --alias qwen3.8-27b --jinja --chat-template-file $MODELS_DIR/qwen38_template.jinja -c $CTX -ngl 999 -fa on -ctk q4_0 -ctv q4_0 --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 127.0.0.1 --port 8080 -np 4 --kv-unified "${SPLIT[@]}" "$@" > $D/server_probe_$name.log 2>&1 &
SPID=$!; ok=0
for i in $(seq 1 180); do curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null && { ok=1; break; }; kill -0 $SPID 2>/dev/null || break; sleep 1; done
echo "$name load ok=$ok vram=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
if [ $ok = 1 ]; then python3 - <<'PY'
import json,urllib.request
b={"model":"x","max_tokens":256,"temperature":0,"seed":1,"messages":[{"role":"user","content":"Escreva uma função Python que implementa um cache LRU com capacidade fixa, com docstring e testes."}]}
try:
  d=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",data=json.dumps(b).encode(),headers={"content-type":"application/json"}),timeout=600))
  print("req ok", {k:v for k,v in d["timings"].items() if "draft" in k or k in("predicted_n","predicted_per_second")})
except Exception as e: print("req fail", e)
PY
fi
echo "vram_after=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
kill -TERM $SPID 2>/dev/null; wait $SPID 2>/dev/null
grep -iE "out of memory|error|mtp|draft" $D/server_probe_$name.log | grep -v unused | head -8
