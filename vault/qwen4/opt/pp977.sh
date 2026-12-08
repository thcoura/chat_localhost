#!/usr/bin/env bash
# pp977.sh (2026-12-05): standard measurement of the goal "tokens/s at the largest prefill": one cold ~977K prompt
# (ctx1m/context.txt, n_predict NPRED) on the tensor t5 config plus XENV, with 1 Hz utilization and power PER GPU.
# Result line in results/pp977.txt: prefill tok/s, and for three context ranges the average use and watts of each GPU.
# Usage: PNAME=<label> PBIN=<bin dir> [XENV="A=1 B=2"] [NPRED=1] [PROMPT=file] [TEMP=0] [SEED=42] opt/pp977.sh
Q=$MODELS_DIR/qwen4; L=$Q/results/pp977.txt; SL=$Q/results/server_pp977_$PNAME.log; G=$Q/results/gpu_mon_pp977_$PNAME.log
T5=(LLAMA_KPOOL_NEW_CHUNK=4096 NOOT=1 SM=tensor LLAMA_MTP_N_CTX=65536 LLAMA_MTP_KV_WINDOW=16384 GGML_CUDA_ALLREDUCE=internal GGML_CUDA_AR_P2P=7 GGML_META_AR_OVERLAP=4 GGML_CUDA_AR_COPY_CHUNK_BYTES=16777216 GGML_CUDA_AR_Q8_BLOCK=0 GGML_CUDA_AR_BF16_ASYNC=1 LLAMA_SPLIT_OVERLAP=1 GGML_META_EVENTS=1 LLAMA_MTP_DEVICE_WAIT=1 GGML_CUDA_GDN_MMA_RELAX=1 LLAMA_KV_PAD_GEOM=16 LLAMA_TNS_TOPK=64 GGML_CUDA_Q8_DEDUP=1 GGML_CUDA_Q8_PRODUCERS=1 GGML_META_FAST_HOST_INPUT=1 GGML_CUDA_SCALE_SILU=1 LLAMA_LANE_REUSE=1)
F=(LLAMA_KPOOL_RESERVE_SEQS=1 GGML_CUDA_FATTN_MMA_FUSED_MAX_BATCH=100000 LLAMA_FA_POS_MASK_MIN=32 GGML_META_GET_N=1 GGML_META_SET_N=1 LLAMA_MTP_PROMPT_WINDOW=512)
pgrep -x llama-server >/dev/null && { echo "[$(date +%T)] $PNAME: a llama-server is already running, not started" >> $L; exit 1; }
env "${F[@]}" "${T5[@]}" $XENV BIN=$PBIN NMAX=${NMAX:-1} CTX=${CTX:-1048576} $Q/serve_qwen4.sh ${PARGS:--ub 256 --backend-sampling} > $SL 2>&1 &
ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; pgrep -x llama-server >/dev/null || [ $i -lt 5 ] || break; sleep 1; done
[ $ok = 1 ] || { echo "[$(date +%T)] $PNAME LOAD FAILED: $(grep -iE 'error|failed' $SL | grep -v 'gdb' | tail -1 | sed -E 's#/[^ :]*/##g' | cut -c1-160)" >> $L; exit 1; }
( : > $G; while pgrep -x llama-server >/dev/null; do
    echo "$(date +%T) $(grep -E 'progress =' $SL | tail -1 | sed 's/.*n_tokens = *\([0-9]*\).*/\1/') $(nvidia-smi --query-gpu=utilization.gpu,power.draw,memory.used --format=csv,noheader,nounits | tr -d ' ' | tr '\n' ' ')" >> $G; sleep 1; done ) &
PROMPT=${PROMPT:-$Q/ctx1m/context.txt} NPRED=${NPRED:-1} PNAME=$PNAME G=$G python3 - <<'PY' >> $L 2>&1
import json, urllib.request, time, os, hashlib
U="http://127.0.0.1:8081/completion"; name=os.environ["PNAME"]
t=open(os.environ["PROMPT"], encoding="utf-8").read()
try:
    d=json.load(urllib.request.urlopen(urllib.request.Request(U, data=json.dumps({"prompt":t,"n_predict":int(os.environ["NPRED"]),"temperature":float(os.environ.get("TEMP","0")),"seed":int(os.environ.get("SEED","42")),"id_slot":0,"cache_prompt":False}).encode(), headers={"content-type":"application/json"}), timeout=3600))
except Exception as e:
    print(time.strftime("[%H:%M:%S]"), name, "FAILED", repr(e)[:80]); raise SystemExit
if "timings" not in d:
    print(time.strftime("[%H:%M:%S]"), name, "FAILED", json.dumps(d)[:160]); raise SystemExit
tm=d["timings"]
def rng(lo,hi):
    a=[]
    for l in open(os.environ["G"]):
        p=l.split()
        if len(p)<4 or not p[1].isdigit() or not lo<=int(p[1])<hi: continue
        a.append([float(x) for x in p[2].split(",")]+[float(x) for x in p[3].split(",")])
    if not a: return "-"
    m=[sum(x[i] for x in a)/len(a) for i in range(6)]
    return f"GPU0 {m[0]:.0f}% {m[1]:.0f}W GPU1 {m[3]:.0f}% {m[4]:.0f}W"
def vram():
    v=[0,0]
    for l in open(os.environ["G"]):
        p=l.split()
        if len(p)>=4 and p[1].isdigit(): v=[max(v[0],float(p[2].split(",")[2])), max(v[1],float(p[3].split(",")[2]))]
    return f"{v[0]:.0f}/{v[1]:.0f} MiB"
print(time.strftime("[%H:%M:%S]"), name, f"prompt_n={tm['prompt_n']} pp={tm['prompt_per_second']:.1f} tg={tm.get('predicted_per_second',0):.1f} md5={hashlib.md5(d['content'].encode()).hexdigest()[:8]} | 50-300K: {rng(50000,300000)} | 300-700K: {rng(300000,700000)} | 700-977K: {rng(700000,10**9)} | VRAM max {vram()}")
PY
SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
echo "[$(date +%T)] PP977 $PNAME DONE" >> $L
