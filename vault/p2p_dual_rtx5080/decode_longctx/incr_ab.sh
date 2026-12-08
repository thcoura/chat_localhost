#!/usr/bin/env bash
# incr_ab.sh: incremental prefill with a full cache (agent-like turns). Per cfg and base context (121K/307K/637K):
#   1) cold: base prompt, cache_prompt, slot 0, 1 token (fills the cache)
#   2) three turns: base + 5K-token chunk(s) appended, cache_prompt, slot 0, 256 tokens, temp 0
# Reports per turn: prompt_n (new tokens actually processed), cache_n, pp, tg.
D=$(cd "$(dirname "$0")" && pwd); B=${BIN:-$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/src/build/bin}
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1); CTX=675840; SCALE=$(python3 -c "print(round($CTX/262144, 4))")
FLAGS=(-m "$M" --alias qwen3.8-27b --jinja --chat-template-file $MODELS_DIR/qwen38_template.jinja -c $CTX -ngl 999 -fa on
       -ctk q4_0 -ctv q4_0 --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
       --host 127.0.0.1 --port 8080 -np 4 --kv-unified)
TENV=(GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1)
log() { echo "[$(date '+%F %T')] $*" >> $D/results/incr_ab.txt; }
pgrep -x llama-server && { log "ABORT: llama-server already running"; exit 1; }
for cfg in ${CFGS:-layer tensor tensor_mtp3}; do
  case $cfg in
    layer) E=(X=1); S=(--split-mode layer -ts 33,31 -ot 'blk\.34\.=CUDA0,blk\.(35|37)\.ffn_.*=CUDA0'); X=();;
    tensor) E=("${TENV[@]}"); S=(-sm tensor); X=();;
    tensor_fa) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000); S=(-sm tensor); X=();;
    tensor_mtp3) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000); S=(-sm tensor); X=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0);;
    layer_pm) E=(LLAMA_FA_POS_MASK_MIN=32); S=(--split-mode layer -ts 33,31 -ot 'blk\.34\.=CUDA0,blk\.(35|37)\.ffn_.*=CUDA0'); X=();;
    tensor_pm_so) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1); S=(-sm tensor); X=();;
    tensor_mtp3_pm_so) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1); S=(-sm tensor); X=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0);;
    tensor_mtp3_v10) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1 GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1); S=(-sm tensor); X=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0 -b 8192);;
    tensor_v12_nomtp) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1 GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 GGML_META_GET_N=1 GGML_META_SET_N=1); S=(-sm tensor); X=(-b 8192);;
    tensor_mtp3_v12) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1 GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 GGML_META_GET_N=1 GGML_META_SET_N=1); S=(-sm tensor); X=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0 -b 8192);;
    tensor_mtp3_v12_w512) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1 GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512); S=(-sm tensor); X=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0 -b 8192);;
    tensor_mtp3_v10_getn) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1 GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 GGML_META_GET_N=1); S=(-sm tensor); X=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0 -b 8192);;
    tensor_mtp3_v10_strict) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1 GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 GGML_META_LANE_STRICT=1); S=(-sm tensor); X=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0 -b 8192);;
    tensor_mtp3_v10_gs) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1 GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 GGML_META_GET_N=1 GGML_META_LANE_STRICT=1); S=(-sm tensor); X=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0 -b 8192);;
    tensor_mtp3_v10_prio) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1 GGML_CUDA_FATTN_GQA_NCOLS2=2 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 GGML_META_LANE_PRIO=1); S=(-sm tensor); X=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0 -b 8192);;
  esac
  env "${E[@]}" $B/llama-server "${FLAGS[@]}" "${S[@]}" "${X[@]}" > $D/results/server_incr_$cfg.log 2>&1 &
  SPID=$!; ok=0
  for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null && { ok=1; break; }; kill -0 $SPID 2>/dev/null || break; sleep 1; done
  log "$cfg load ok=$ok"
  [ $ok = 1 ] && for P in ${PROMPTS:-p128k p300k p637k}; do
    python3 - "$D/prompts/$P.txt" "$cfg" "$P" >> $D/results/incr_ab.txt 2>&1 <<'PY'
import json, sys, time, urllib.request
base = open(sys.argv[1], encoding="utf-8").read(); cfg, P = sys.argv[2], sys.argv[3]
code = open("$MODELS_DIR/p2p_dual_rtx5080/mtp/code_src.txt", encoding="utf-8").read()
# three ~5K-token turns: tool-output-like text appended to the conversation
chunks = [code[:17000], code[17000:26000] + code[:8000], code[8000:25000]]
def req(prompt, n):
    b = {"prompt": prompt, "n_predict": n, "temperature": 0, "seed": 1, "id_slot": 0, "cache_prompt": True}
    t = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/completion",
        data=json.dumps(b).encode(), headers={"content-type": "application/json"}), timeout=7200))
    return d, time.time() - t
d, w = req(base, 1); t = d["timings"]
print(f"[{time.strftime('%F %T')}] {cfg} {P} cold prompt_n={t['prompt_n']} pp={t['prompt_per_second']:.1f} wall={w:.1f}s", flush=True)
prompt = base
for k, ch in enumerate(chunks):
    prompt = prompt + "\n\n<tool_output>\n" + ch + "\n</tool_output>\n"
    d, w = req(prompt, 256); t = d["timings"]
    print(f"[{time.strftime('%F %T')}] {cfg} {P} turn{k+1} cache_n={t.get('cache_n')} prompt_n={t['prompt_n']} pp={t['prompt_per_second']:.1f} "
          f"gen_n={t['predicted_n']} tg={t['predicted_per_second']:.2f} wall={w:.1f}s md5={__import__('hashlib').md5(d['content'].encode()).hexdigest()[:8]}", flush=True)
    prompt = prompt + d["content"]
PY
  done
  kill -TERM $SPID 2>/dev/null; for i in $(seq 1 60); do kill -0 $SPID 2>/dev/null || break; sleep 1; done; kill -0 $SPID 2>/dev/null && kill -KILL $SPID
done
log "INCR AB DONE"
