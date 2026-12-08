#!/usr/bin/env bash
# nsys_mtp.sh: prefill profile (p128k, n_predict 1) of tensor fused-all with and without MTP3, real server flags.
N=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/nsys; B=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/src/build/bin
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1); CTX=675840; SCALE=$(python3 -c "print(round($CTX/262144, 4))")
TENV=(GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000)
for cfg in ${CFGS:-fa fa_mtp3}; do OUT=${TAG:-}$cfg
  X=(); [ $cfg = fa_mtp3 ] && X=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0)
  env "${TENV[@]}" nsys profile -f true -o $N/mtp_$OUT --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    $B/llama-server -m "$M" --alias qwen3.8-27b --jinja --chat-template-file $MODELS_DIR/qwen38_template.jinja -c $CTX -ngl 999 -fa on \
    -ctk q4_0 -ctv q4_0 --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144 --host 127.0.0.1 --port 8080 -np 4 --kv-unified -sm tensor "${X[@]}" \
    > $N/mtp_$OUT.log 2>&1 &
  NP=$!
  for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null && break; sleep 1; done
  PROMPT=${PROMPT:-p128k} python3 - <<'PY'
import json, urllib.request
p = open("$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/" + __import__("os").environ.get("PROMPT","p128k") + ".txt", encoding="utf-8").read()
b = {"prompt": p, "n_predict": 1, "temperature": 0, "id_slot": 0, "cache_prompt": False}
d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/completion", data=json.dumps(b).encode(), headers={"content-type": "application/json"}), timeout=3600))
print("pp", d["timings"]["prompt_per_second"])
PY
  pkill -INT -f "^$B/llama-server" ; wait $NP
  nsys export -t sqlite -f true -o $N/mtp_$OUT.sqlite $N/mtp_$OUT.nsys-rep > /dev/null 2>&1
  echo "$cfg done"
done
