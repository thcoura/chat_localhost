#!/usr/bin/env bash
# decode_ab6.sh = decode_ab5.sh + _gr (GGML_CUDA_GDN_MMA_RELAX=1) + _c32 (GGML_CUDA_FATTN_MAX_NCOLS=32), 2026-12-04
# decode_ab2.sh: same protocol as decode_ab.sh (real server, layer, -np 4 --kv-unified, 1 request, 128 tokens, temp 0).
#   fused_kvu : PR #32520 port + PR #31802 port (fused q4_0 dequant in the MMA kernel, GQA heads share K/V tiles)
#   tensor_fused: -sm tensor + all P2P patches (P2P=7, overlap 4, Q8/32 + 1 BF16 outlier) + fused FA
#   vec_kvu   : same build with GGML_CUDA_FATTN_MMA_FUSED=0, i.e. the PR #32520 vec route (= fix_kvu of decode_ab)
D=$(cd "$(dirname "$0")" && pwd); B=${BIN:-$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/src/build/bin}
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1)
CTX=675840; SCALE=$(python3 -c "print(round($CTX/262144, 4))")
FLAGS=(-m "$M" --alias qwen3.8-27b --jinja --chat-template-file $MODELS_DIR/qwen38_template.jinja -c $CTX -ngl 999
       -fa on -ctk q4_0 -ctv q4_0
       --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
       --host 127.0.0.1 --port 8080)
log() { echo "[$(date '+%F %T')] $*" >> $D/results/decode_ab2.txt; }
health() { curl -sf -m 3 http://127.0.0.1:8080/health >/dev/null; }
pgrep -x llama-server && { log "ABORT: llama-server already running"; exit 1; }
bash $MODELS_DIR/p2p_dual_rtx5080/llama_ab/snapshot_state.sh $D/results/state_before.txt
for cfg in ${CFGS:-fused_kvu vec_kvu}; do
  E=(X=1); XA=(); NP=(-np 4 --kv-unified); SPLIT=(--split-mode layer -ts 33,31 -ot 'blk\.34\.=CUDA0,blk\.(35|37)\.ffn_.*=CUDA0')
  TENV=(GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1)
  PM=(); c2=$cfg; [[ $c2 == *_pm* ]] && { PM+=(LLAMA_FA_POS_MASK_MIN=32); c2=${c2/_pm/}; }
  [[ $c2 == *_so* ]] && { PM+=(LLAMA_SPLIT_OVERLAP=1); c2=${c2/_so/}; }
  [[ $c2 == *_g2* ]] && { PM+=(GGML_CUDA_FATTN_GQA_NCOLS2=2); c2=${c2/_g2/}; }
  [[ $c2 == *_g4* ]] && { PM+=(GGML_CUDA_FATTN_GQA_NCOLS2=4); c2=${c2/_g4/}; }
  [[ $c2 == *_ev* ]] && { PM+=(GGML_META_EVENTS=1); c2=${c2/_ev/}; }
  [[ $c2 == *_dw* ]] && { PM+=(LLAMA_MTP_DEVICE_WAIT=1); c2=${c2/_dw/}; }
  [[ $c2 == *_gr* ]] && { PM+=(GGML_CUDA_GDN_MMA_RELAX=1); c2=${c2/_gr/}; }
  [[ $c2 == *_c32* ]] && { PM+=(GGML_CUDA_FATTN_MAX_NCOLS=32); c2=${c2/_c32/}; }
  [[ $c2 == *_fh* ]] && { PM+=(GGML_META_FAST_HOST_INPUT=1); c2=${c2/_fh/}; }
  NB=""; if [[ $c2 =~ _b([0-9]+) ]]; then NB=${BASH_REMATCH[1]}; c2=${c2/_b$NB/}; fi
  base=${c2%%_ub*}; UB=(); [[ $c2 == *_ub* ]] && { n=${c2##*_ub}; UB=(-ub $n -b $(( n > 2048 ? n : 2048 ))); }
  [ -n "$NB" ] && UB+=(-b $NB)
  case $base in layer) ;; prefa_kvu) E=(LD_LIBRARY_PATH=$D/libs_prefa);; fix_np1) NP=(-np 1 --no-kv-unified);; fix_kvu_rowsoff) E=(LLAMA_KV_ROWS_DISABLE=1);; vec_kvu) E=(GGML_CUDA_FATTN_MMA_FUSED=0);; fusedall_kvu) E=(GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000);;
    tensor_fused) E=("${TENV[@]}"); SPLIT=(-sm tensor);; tensor_vec) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED=0); SPLIT=(-sm tensor);;
    tensor_fa) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000); SPLIT=(-sm tensor);;
    tensor_fa_mtp3) E=("${TENV[@]}" GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000); SPLIT=(-sm tensor); XA=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0);;
    layer_fa_mtp3) E=(GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000); XA=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0);;
    layer_hostmask) E=(LLAMA_KQ_MASK_POS_MIN=0);;
    tensor_noov) E=("${TENV[@]}" GGML_META_AR_OVERLAP=0); SPLIT=(-sm tensor);;
    tensor_plain) E=(GGML_CUDA_ALLREDUCE=internal); SPLIT=(-sm tensor);;
    tensor_custom*) cv=CE_${base#tensor_custom}; read -ra E <<< "GGML_CUDA_ALLREDUCE=internal GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 ${!cv:-}"; SPLIT=(-sm tensor);;
    tensor_plain_vec) E=(GGML_CUDA_ALLREDUCE=internal GGML_CUDA_FATTN_MMA_FUSED=0); SPLIT=(-sm tensor);; esac
  env "${E[@]}" "${PM[@]}" $B/llama-server "${FLAGS[@]}" "${SPLIT[@]}" "${NP[@]}" "${XA[@]}" "${UB[@]}" > $D/results/server_$cfg.log 2>&1 &
  SPID=$!; ok=0
  for i in $(seq 1 600); do health && { ok=1; break; }; kill -0 $SPID 2>/dev/null || break; sleep 1; done
  log "$cfg load ok=$ok after ${i}s"
  if [ $ok = 1 ]; then
    for P in ${PROMPTS:-p128k p300k}; do
      python3 - "$D/prompts/$P.txt" > $D/results/resp_${cfg}_$P.json <<'PY'
import json, sys, urllib.request
p = open(sys.argv[1], encoding="utf-8").read()
body = {"prompt": p, "n_predict": 128, "temperature": 0, "seed": 1, "id_slot": 0, "cache_prompt": False}
r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/completion", data=json.dumps(body).encode(),
                           headers={"content-type": "application/json"}), timeout=7200)
print(r.read().decode())
PY
      log "$cfg $P $(python3 -c "
import json,sys,hashlib; d=json.load(open('$D/results/resp_${cfg}_$P.json')); t=d['timings']
print(f\"prompt_n={t['prompt_n']} pp={t['prompt_per_second']:.1f} gen_n={t['predicted_n']} tg={t['predicted_per_second']:.2f} md5={hashlib.md5(d['content'].encode()).hexdigest()[:8]}\")" 2>&1)"
    done
  fi
  kill -TERM $SPID 2>/dev/null; for i in $(seq 1 30); do kill -0 $SPID 2>/dev/null || break; sleep 1; done; kill -0 $SPID 2>/dev/null && kill -KILL $SPID
done
log "DECODE AB DONE"
