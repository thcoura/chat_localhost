#!/usr/bin/env bash
# does --spec-draft-sampling probabilistic keep the output distribution? NS seeds x 4 tokens on a short open-ended
# prompt at temperature 1, with greedy and with probabilistic drafts; the histograms of the tokens at positions 2 to 4
# (the ones a draft can supply) are compared (total variation distance, against the distance between two halves of
# the greedy sample as the noise floor). Small context, tensor t16 settings.
Q=$MODELS_DIR/qwen4; D=$Q/results; B=${SBIN:-$Q/bin_wip_t42_ur}; O=$D/spec_dist.txt
C="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
T16="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1 LLAMA_KPOOL_COMPACT=1"
. <(sed -n '/^T5=(/p; /^F=(/p' $Q/opt/pp977.sh)
echo "--- draft sampling and the output distribution $(date '+%F %T') $(basename $B)" >> $O
for m in greedy probabilistic; do
  pgrep -x llama-server >/dev/null && { echo "a server is already running, stopped" >> $O; exit 1; }
  env "${F[@]}" "${T5[@]}" $C $U $T16 LLAMA_SPLIT_LANES=4 LLAMA_QSA_SPLIT_INDEXER=2 BIN=$B NMAX=1 CTX=65536 $Q/serve_qwen4.sh -ub 512 --backend-sampling --spec-draft-sampling $m > $D/server_spec_dist_$m.log 2>&1 &
  ok=0; for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; pgrep -x llama-server >/dev/null || [ $i -lt 5 ] || break; sleep 1; done
  [ $ok = 1 ] || { echo "$m LOAD FAILED" >> $O; exit 1; }
  M=$m NS=${NS:-400} NTOK=${NTOK:-4} python3 - >> $O 2>> $Q/prompts/spec_dist_err.txt <<'PY'
import json, urllib.request, os, collections
U="http://127.0.0.1:8081/completion"; P="Continue a lista com nomes de frutas, animais e cidades, sem repetir: maçã, tigre, Lisboa, banana,"
out=[]
for seed in range(int(os.environ["NS"])):
    b={"prompt":P,"id_slot":0,"cache_prompt":True,"temperature":1.0,"seed":seed,"n_predict":int(os.environ.get("NTOK","4")),"return_tokens":True}
    d=json.load(urllib.request.urlopen(urllib.request.Request(U, data=json.dumps(b).encode(), headers={"content-type":"application/json"}), timeout=120))
    out.append(d.get("tokens") or d["content"])
json.dump(out, open(f"$MODELS_DIR/qwen4/prompts/spec_dist_{os.environ['M']}.json","w"))
print(os.environ["M"], "samples", len(out), "distinct continuations", len(set(map(str,out))), "example", repr(out[0])[:60])
PY
  grep -E "draft acceptance" $D/server_spec_dist_$m.log | tail -1 | sed 's/.*task [0-9]* | */   last request: /' | cut -c1-110 >> $O
  SP=$(pgrep -x llama-server | head -1); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
NTOK=${NTOK:-4} python3 - >> $O 2>> $Q/prompts/spec_dist_err.txt <<'PY'
import json, collections
g=json.load(open("$MODELS_DIR/qwen4/prompts/spec_dist_greedy.json")); p=json.load(open("$MODELS_DIR/qwen4/prompts/spec_dist_probabilistic.json"))
def tv(a, b):
    ca, cb = collections.Counter(a), collections.Counter(b); keys=set(ca)|set(cb)
    return 0.5*sum(abs(ca[k]/len(a) - cb[k]/len(b)) for k in keys)
same=sum(1 for a,b in zip(g,p) if a==b); n=max(len(x) for x in g)
print(f"seeds with the same continuation in both modes: {same} of {len(g)}; tokens per sample {n}")
for pos in sorted(set([0, 1, 2, 3, n//4, n//2, 3*n//4, n-1])):
    col=lambda xs: [str(x[pos]) if isinstance(x, list) and len(x) > pos else str(x) for x in xs]
    G, Pp = col(g), col(p); h=len(G)//2
    print(f"token {pos+1}: distinct greedy {len(set(G))} / probabilistic {len(set(Pp))}; TV(greedy, probabilistic) = {tv(G, Pp):.3f}; noise floor TV(greedy half 1, half 2) = {tv(G[:h], G[h:]):.3f}, TV(prob half 1, half 2) = {tv(Pp[:h], Pp[h:]):.3f}")
PY
echo "SPEC DIST DONE $(date +%T)" >> $O
