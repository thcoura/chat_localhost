#!/usr/bin/env bash
# perf_1m.sh (2026-12-04): GPU utilization levers at 1M native context on q4 v2 (bin_q4_v2, KV q4_0, MTP 1, fused FA,
# backend sampling, -ts 54,46). Sources: opt/research_moe_util.md, opt/profile_idle_analysis.md, opt/ple_design.md.
#  base     = q4 v2 as served (-ot PLE=CPU: redundant, it only disables pipeline parallelism)
#  noot     = without -ot: pipeline parallelism (async GPU0->GPU1 handoff with events, sched copies)
#  noot_b8k = noot + -b 8192 (fewer batch-boundary drains; PR #6017 used n_batch 8192 / ub 256)
#  noot_ub512 = noot + -b 8192 -ub 512 (experts see 2x tokens per ubatch)
# Prompts code_121k / code_300k, 256 tokens temp 0, md5 compared; GPU util/power sampled during each request.
Q=$MODELS_DIR/qwen4; L=$Q/results/perf_1m.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
F=(LLAMA_KPOOL_RESERVE_SEQS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512)
for cfg in ${CFGS:-base noot noot_b8k noot_ub512}; do
  case $cfg in
    base) E=(NOOT=0); A=(-ub 256 -ts 54,46);;
    noot) E=(NOOT=1); A=(-ub 256 -ts ${TS:-54,46});;
    tnsx) E=(LLAMA_KPOOL_NEW_CHUNK=4096 NOOT=1 SM=tensor LLAMA_MTP_N_CTX=65536 LLAMA_MTP_KV_WINDOW=16384 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=0 LLAMA_SPLIT_OVERLAP=1 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 LLAMA_KV_PAD_GEOM=16 ${XENV:-}); A=(-ub 256 ${XARGS:-});;
    noot_i8) E=(NOOT=1 GGML_CUDA_LI_I8MMA=1); A=(-ub 256 -ts ${TS:-54,46});;
    noot_i8d) E=(NOOT=1 GGML_CUDA_LI_I8MMA=1 LLAMA_QSA_INDEXER_DIRECT_PROMPT=1); A=(-ub 256 -ts ${TS:-54,46});;
    noot_d) E=(NOOT=1 LLAMA_QSA_INDEXER_DIRECT_PROMPT=1); A=(-ub 256 -ts ${TS:-54,46});;
    noot_rm0) E=(NOOT=1 LLAMA_KPOOL_RANGE_MASK_PROMPT=0); A=(-ub 256 -ts ${TS:-54,46});;
    noot_i8s) E=(NOOT=1 GGML_CUDA_LI_I8MMA=2 LLAMA_QSA_INDEXER_DIRECT_PROMPT=1); A=(-ub 256 -ts ${TS:-54,46});;
    tns) E=(NOOT=1 SM=tensor CUBLAS_WORKSPACE_CONFIG=:4096:8 LLAMA_MTP_N_CTX=131072 LLAMA_MTP_KV_WINDOW=32768 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 LLAMA_SPLIT_OVERLAP=0 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 GGML_CUDA_AR_KERNEL_NO_WAIT=1 LLAMA_KV_PAD_GEOM=16); A=(-ub 256);;
    tns_cpt) E=(GGML_CUDA_TOP_K_COMPACT=1 NOOT=1 SM=tensor CUBLAS_WORKSPACE_CONFIG=:4096:8 LLAMA_MTP_N_CTX=131072 LLAMA_MTP_KV_WINDOW=32768 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 LLAMA_SPLIT_OVERLAP=0 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 GGML_CUDA_AR_KERNEL_NO_WAIT=1 LLAMA_KV_PAD_GEOM=16); A=(-ub 256);;
    tns_lanes_chunk) E=(LLAMA_KPOOL_NEW_CHUNK=${KNC:-4096} GGML_CUDA_TOP_K_COMPACT=${CPT:-1} NOOT=1 SM=tensor LLAMA_MTP_N_CTX=65536 LLAMA_MTP_KV_WINDOW=16384 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 LLAMA_SPLIT_OVERLAP=1 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 LLAMA_KV_PAD_GEOM=16); A=(-ub 256);;
    tns_chunk) E=(LLAMA_KPOOL_NEW_CHUNK=4096 GGML_CUDA_TOP_K_COMPACT=1 NOOT=1 SM=tensor CUBLAS_WORKSPACE_CONFIG=:4096:8 LLAMA_MTP_N_CTX=131072 LLAMA_MTP_KV_WINDOW=32768 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 LLAMA_SPLIT_OVERLAP=0 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 LLAMA_KV_PAD_GEOM=16); A=(-ub 256);;
    tns512) E=(NOOT=1 SM=tensor CUBLAS_WORKSPACE_CONFIG=:4096:8 LLAMA_MTP_N_CTX=131072 LLAMA_MTP_KV_WINDOW=32768 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=0 LLAMA_SPLIT_OVERLAP=0 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 LLAMA_KV_PAD_GEOM=16 LLAMA_KPOOL_NEW_CHUNK=4096); A=(-ub ${UB:-512} -b 2048);;
    tns_tile) E=(NOOT=1 SM=tensor CUBLAS_WORKSPACE_CONFIG=:4096:8 LLAMA_MTP_N_CTX=131072 LLAMA_MTP_KV_WINDOW=32768 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 LLAMA_SPLIT_OVERLAP=0 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 GGML_CUDA_AR_KERNEL_NO_WAIT=1 LLAMA_KV_PAD_GEOM=16 GGML_CUDA_MMQ_FORCE_TILING=1); A=(-ub 256);;
    noot_b8k) E=(NOOT=1); A=(-ub 256 -b 8192 -ts ${TS:-54,46});;
    tensor1m) E=(NOOT=1 SM=tensor LLAMA_MTP_N_CTX=65536 LLAMA_MTP_KV_WINDOW=16384 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 LLAMA_SPLIT_OVERLAP=1 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1); A=(-ub ${UB:-128});;
    tensor1m_nl) E=(NOOT=1 SM=tensor CUBLAS_WORKSPACE_CONFIG=${CWS:-:4096:8} LLAMA_MTP_N_CTX=${MTPN:-131072} LLAMA_MTP_KV_WINDOW=${MTPW:-32768} GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 LLAMA_SPLIT_OVERLAP=0 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1); A=(-ub ${UB:-256});;
    tensor|tensor256) E=(NOOT=1 SM=tensor GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=32 GGML_CUDA_AR_Q8_OUTLIERS=1 LLAMA_SPLIT_OVERLAP=1 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1); A=(-ub 512); [ $cfg = tensor256 ] && A=(-ub 256);;
    noot_ub512) E=(NOOT=1); A=(-ub 512 -b 8192 -ts ${TS:-54,46});;
    noot_ub128) E=(NOOT=1); A=(-ub 128 -b ${NB:-4096} -ts ${TS:-54,46});;
  esac
  env "${F[@]}" "${E[@]}" BIN=${PBIN:-$Q/bin_q4_v2} NMAX=${NMAX:-1} CTX=${CTX:-1048576} $Q/serve_qwen4.sh -ngl 999 --backend-sampling "${A[@]}" > $Q/results/server_perf_$cfg.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; pgrep -x llama-server >/dev/null || break; sleep 1; done
  log "$cfg ${A[*]} load ok=$ok mem $(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' ') pp_fallback=$(grep -c 'retrying without pipeline' $Q/results/server_perf_$cfg.log) lanes=$(grep -ci 'lane' $Q/results/server_perf_$cfg.log) oom=$(grep -ci 'out of memory' $Q/results/server_perf_$cfg.log)"
  [ $ok = 1 ] && python3 - "$cfg" 2>&1 <<'PY' | while IFS= read -r l; do log "$l"; done
import sys, hashlib, subprocess, threading, time; sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/live"); import live
cfg = sys.argv[1]; U = "http://127.0.0.1:8081/completion"
def sampler(stop, out):
    while not stop.is_set():
        s = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split("\n")
        out.append([tuple(float(x) for x in l.split(",")) for l in s if l.strip()]); time.sleep(0.5)
for P in ("code_121k", "code_300k"):
    text = open(f"$MODELS_DIR/qwen4/prompts/{P}.txt", encoding="utf-8").read()
    live.header(f"{cfg} {P}")
    stop = threading.Event(); smp = []; th = threading.Thread(target=sampler, args=(stop, smp)); th.start()
    try:
        d = live.complete(U, {"prompt": text, "n_predict": 256, "temperature": 0, "id_slot": 0, "cache_prompt": False}, f"{cfg} {P}")
    except Exception as e:
        stop.set(); th.join(); print(f"{cfg} {P} FAILED {e!r}"); break
    stop.set(); th.join(); t = d["timings"]
    n = max(1, len(smp)); u = [sum(s[g][0] for s in smp)/n for g in range(2)]; w = sum(sum(x[1] for x in s) for s in smp)/n; wg = [sum(s[g][1] for s in smp)/n for g in range(2)]
    print(f"{cfg} {P} prompt_n={t['prompt_n']} pp={t['prompt_per_second']:.1f} gen_n={t['predicted_n']} tg={t['predicted_per_second']:.1f} acc={t.get('draft_n_accepted')}/{t.get('draft_n')} md5={hashlib.md5(d['content'].encode()).hexdigest()[:8]} util={u[0]:.0f}/{u[1]:.0f}% W={w:.0f} ({wg[0]:.0f}/{wg[1]:.0f})")
PY
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "PERF 1M DONE"
