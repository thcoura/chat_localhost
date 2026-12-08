#!/usr/bin/env bash
# functional check of LLAMA_TNS_LAZY_LOGITS: requests whose sampler or reply reads the whole-vocabulary logits (token
# probabilities, no top-k) next to the plain greedy one, with the option on and off; the replies must be identical.
# Short prompt (prompts/prompt_20k.txt), context 131072, tensor t12 settings with 3 lanes.
# Any other on/off option: FVAR=<variable> FVALS="<on> <off>" [XF="extra env"], e.g. FVAR=GGML_CUDA_GRAPH_ADOPT_MS FVALS="50 0".
Q=$MODELS_DIR/qwen4; D=$Q/results; B=${SBIN:-$Q/bin_wip_t37_ur}; O=$D/lazy_func.txt
C="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
. <(sed -n '/^T5=(/p; /^F=(/p' $Q/opt/pp977.sh)
FVAR=${FVAR:-LLAMA_TNS_LAZY_LOGITS}
echo "--- functional check of $FVAR $(date '+%F %T') $(basename $B) ${XF:-}" >> $O
for z in ${FVALS:-1 0}; do
  pgrep -x llama-server >/dev/null && { echo "a server is already running, stopped" >> $O; exit 1; }
  SL=$D/server_lazy_func_$z.log
  env "${F[@]}" "${T5[@]}" $C $U LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 ${XF:-} $FVAR=$z BIN=$B NMAX=1 CTX=131072 $Q/serve_qwen4.sh -ub 512 --backend-sampling ${XARGS:-} > $SL 2>&1 &
  ok=0; for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; pgrep -x llama-server >/dev/null || [ $i -lt 5 ] || break; sleep 1; done
  [ $ok = 1 ] || { echo "$FVAR=$z LOAD FAILED" >> $O; exit 1; }
  Z=$z python3 - >> $O 2>> $Q/prompts/lazy_func_err.txt <<'PY'
import json, urllib.request, hashlib, os
U="http://127.0.0.1:8081/completion"; t=open("$MODELS_DIR/qwen4/prompts/prompt_20k.txt", encoding="utf-8").read()
def req(name, **kw):
    b={"prompt":t,"id_slot":0,"cache_prompt":False}; b.update(kw)
    d=json.load(urllib.request.urlopen(urllib.request.Request(U, data=json.dumps(b).encode(), headers={"content-type":"application/json"}), timeout=600))
    h=lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
    pr=d.get("completion_probabilities")
    print(f"v={os.environ['Z']:3s} {name:22s} tokens {d['timings']['predicted_n']:3d} content {h(d['content'])} probs {h(json.dumps(pr, sort_keys=True)) if pr else '-':8s} tg {d['timings']['predicted_per_second']:.0f}")
req("greedy", temperature=0, n_predict=48)
req("greedy n_probs=5", temperature=0, n_predict=48, n_probs=5)
req("temp .8 top_k 0", temperature=0.8, seed=42, top_k=0, top_p=0.95, n_predict=64)
req("temp .8 top_k 40", temperature=0.8, seed=42, top_k=40, top_p=0.95, n_predict=64)
req("temp .8 top_k 0 rep", temperature=0.8, seed=42, top_k=0, top_p=0.95, n_predict=64)
PY
  [ "$(tail -5 $O | grep -c "^v=$z ")" -ge 5 ] || echo "$FVAR=$z INCOMPLETE: the server died or a request failed (server alive: $(pgrep -x llama-server | wc -l))" >> $O
  SP=$(pgrep -x llama-server | head -1); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
echo "FUNC DONE $FVAR $(date +%T)" >> $O
