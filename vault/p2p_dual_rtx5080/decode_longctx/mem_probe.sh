#!/usr/bin/env bash
# mem_probe.sh <name> <env...>: tensor server at the real ctx, logs VRAM after load and peak during one p128k request
D=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx; B=$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/src/build/bin
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1); CTX=675840; SCALE=$(python3 -c "print(round($CTX/262144, 4))")
name=$1; shift
env "$@" $B/llama-server -m "$M" --alias qwen3.8-27b --jinja --chat-template-file $MODELS_DIR/qwen38_template.jinja -c $CTX -ngl 999 -fa on -ctk q4_0 -ctv q4_0 --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144 --host 127.0.0.1 --port 8080 -sm tensor -np 4 --kv-unified > $D/results/server_mem_$name.log 2>&1 &
SPID=$!
for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null && break; sleep 1; done
echo "$name after_load $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 200 > $D/results/mem_$name.csv & NPID=$!
python3 -c "
import json,urllib.request
p=open('$D/prompts/p128k.txt').read()
b={'prompt':p,'n_predict':16,'temperature':0,'id_slot':0,'cache_prompt':False}
try: urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8080/completion',data=json.dumps(b).encode(),headers={'content-type':'application/json'}),timeout=3600).read(); print('req ok')
except Exception as e: print('req fail',e)"
kill $NPID
echo "$name peak $(awk -F', ' '{if($2>m[$1])m[$1]=$2} END{print m[0], m[1]}' $D/results/mem_$name.csv)"
kill -TERM $SPID; wait $SPID 2>/dev/null
