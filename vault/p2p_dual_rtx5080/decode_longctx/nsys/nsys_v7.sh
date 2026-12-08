#!/usr/bin/env bash
# nsys_v7.sh: cold-prefill profile of the frozen v7 binaries (bin_v7), exp server flags, port 8081.
# CFGS: exp (tensor+MTP3+posmask+lanes), tensor (same without MTP), layer (layer + posmask). PROMPTS: p128k p300k.
# CUDA graphs traced per node so every kernel is counted.
N=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/nsys; B=${BIN:-$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/bin_v7}
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1); CTX=675840; SCALE=$(python3 -c "print(round($CTX/262144, 4))")
export TMPDIR=$N/.tmp; mkdir -p $TMPDIR
export LD_LIBRARY_PATH=$B LLAMA_FA_POS_MASK_MIN=32
TENV=(GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32
      GGML_CUDA_AR_Q8_OUTLIERS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_SPLIT_OVERLAP=1)
for cfg in ${CFGS:-exp}; do for pr in ${PROMPTS:-p128k p300k}; do OUT=${TAG:-v7}_${cfg}_$pr
  case $cfg in
    exp)    E=("${TENV[@]}"); X=(-sm tensor --spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0) ;;
    tensor) E=("${TENV[@]}"); X=(-sm tensor) ;;
    layer)  E=(GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=32); X=(-sm layer -ts 33,31) ;;
  esac
  env "${E[@]}" ${XENV:-} nsys profile ${NSYSX:-} -f true -o $N/$OUT --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
    $B/llama-server -m "$M" --alias qwen3.8-27b --jinja --chat-template-file $MODELS_DIR/qwen38_template.jinja -c $CTX -ngl 999 -fa on \
    -ctk q4_0 -ctv q4_0 --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144 --host 127.0.0.1 --port 8081 -np 4 --kv-unified "${X[@]}" ${XARGS:-} \
    > $N/$OUT.log 2>&1 &
  NP=$!
  for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && break; sleep 1; done
  PROMPT=$pr python3 - <<'PY'
import json, os, urllib.request
p = open("$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/" + os.environ["PROMPT"] + ".txt", encoding="utf-8").read()
b = {"prompt": p, "n_predict": 1, "temperature": 0, "id_slot": 0, "cache_prompt": False}
d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/completion", data=json.dumps(b).encode(), headers={"content-type": "application/json"}), timeout=7200))
print(os.environ["PROMPT"], "prompt_n", d["timings"]["prompt_n"], "pp", round(d["timings"]["prompt_per_second"], 1))
PY
  SP=$(ps -eo pid,args | awk -v b="$B/llama-server" '$2==b {print $1}'); [ -n "$SP" ] && kill -INT $SP; wait $NP
  nsys export -t sqlite -f true -o $N/$OUT.sqlite $N/$OUT.nsys-rep > /dev/null 2>&1
  echo "$OUT done"
done; done
rm -rf $TMPDIR
