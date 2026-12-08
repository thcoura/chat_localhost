#!/usr/bin/env bash
# power_bench.sh: phases with exact wall-clock markers for the energy analysis (sampler.py must be running).
# Per cfg: idle with the server loaded (60 s), cold prefill p128k (cache_prompt, slot 0), then REP x decode of NGEN
# tokens on top of the cached 121K context (ignore_eos, temp 0, cache reused so only the decode is timed).
# Markers: power/markers.csv  cfg,phase,rep,t0,t1,n_tokens,tok_s
D=$MODELS_DIR/p2p_dual_rtx5080/decode_longctx; B=${BIN:-$MODELS_DIR/p2p_dual_rtx5080/llama_p2p_ar/src/build/bin}
M=$(ls $MODELS_DIR/Qwen3.8-27B-GGUF/*UD-Q3_K_XL*.gguf | head -1); CTX=675840; SCALE=$(python3 -c "print(round($CTX/262144, 4))")
FLAGS=(-m "$M" --alias qwen3.8-27b --jinja --chat-template-file $MODELS_DIR/qwen38_template.jinja -c $CTX -ngl 999 -fa on
       -ctk q4_0 -ctv q4_0 --rope-scaling yarn --rope-scale $SCALE --yarn-orig-ctx 262144 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
       --host 127.0.0.1 --port 8080 -np 4 --kv-unified)
TENV=(GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000)
MK=$D/power/markers.csv; [ -f $MK ] || echo "cfg,phase,rep,t0,t1,n_tokens,tok_s" > $MK
pgrep -x llama-server && { echo "ABORT: llama-server running"; exit 1; }
# machine idle, no server
t0=$(date +%s.%N); sleep 60; echo "none,idle_noserver,0,$t0,$(date +%s.%N),0,0" >> $MK
for cfg in ${CFGS:-layer tensor_pm_so tensor_mtp3_pm_so}; do
  case $cfg in
    layer) E=(X=1); S=(--split-mode layer -ts 33,31 -ot 'blk\.34\.=CUDA0,blk\.(35|37)\.ffn_.*=CUDA0'); X=();;
    tensor_pm_so) E=("${TENV[@]}" LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1); S=(-sm tensor); X=();;
    tensor_mtp3_pm_so) E=("${TENV[@]}" LLAMA_FA_POS_MASK_MIN=32 LLAMA_SPLIT_OVERLAP=1); S=(-sm tensor); X=(--spec-type draft-mtp --spec-draft-n-max 3 -ctkd q4_0 -ctvd q4_0);;
  esac
  env "${E[@]}" $B/llama-server "${FLAGS[@]}" "${S[@]}" "${X[@]}" > $D/power/server_$cfg.log 2>&1 &
  SPID=$!; ok=0
  for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null && { ok=1; break; }; kill -0 $SPID 2>/dev/null || break; sleep 1; done
  [ $ok = 1 ] && python3 - "$cfg" "$MK" "${REP:-3}" "${NGEN:-2048}" <<'PY'
import json, sys, time, urllib.request
cfg, MK, REP, NGEN = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
base = open("$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/p128k.txt", encoding="utf-8").read()
def mark(phase, rep, t0, t1, n, ts):
    with open(MK, "a") as f: f.write(f"{cfg},{phase},{rep},{t0:.3f},{t1:.3f},{n},{ts:.3f}\n")
def req(prompt, n, **kw):
    b = {"prompt": prompt, "n_predict": n, "temperature": 0, "seed": 1, "id_slot": 0, "cache_prompt": True, **kw}
    t0 = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080/completion",
        data=json.dumps(b).encode(), headers={"content-type": "application/json"}), timeout=7200))
    return d, t0, time.time()
t0 = time.time(); time.sleep(60); mark("idle_server", 0, t0, time.time(), 0, 0)
d, t0, t1 = req(base, 1); t = d["timings"]
mark("prefill_121k", 0, t1 - t["prompt_ms"]/1000 - t["predicted_ms"]/1000, t1 - t["predicted_ms"]/1000, t["prompt_n"], t["prompt_per_second"])
for r in range(REP):
    d, t0, t1 = req(base, NGEN, ignore_eos=True); t = d["timings"]
    pe = t1 - t["predicted_ms"]/1000
    mark("decode_121k", r, pe, t1, t["predicted_n"], t["predicted_per_second"])
    print(cfg, r, "cache_n", t.get("cache_n"), "prompt_n", t["prompt_n"], "gen", t["predicted_n"], f'{t["predicted_per_second"]:.2f}', flush=True)
PY
  kill -TERM $SPID 2>/dev/null; for i in $(seq 1 60); do kill -0 $SPID 2>/dev/null || break; sleep 1; done; kill -0 $SPID 2>/dev/null && kill -KILL $SPID
  sleep 5
done
echo "POWER BENCH DONE"
