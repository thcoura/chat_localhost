#!/usr/bin/env bash
# state round trip with the compact pooled keys (LLAMA_KPOOL_COMPACT): prompt A, then an unrelated prompt B on the same
# slot (A's slot goes to the RAM prompt cache), then A again (restored from the cache: the pooled keys must be rebuilt),
# then two requests at once on two slots (pools of cells that are not consecutive), two fresh prompts at once, and a
# slot saved to a file and restored from it. Option on and off: every answer
# must match between the two, and A's third answer must match its first.
# Variant (opt/multislot/state_func_set.sh, 2026-12-08): a SET of switches, FON="A=1 B=2" for the on run (v=1) and FOFF="A=0 B=0" for the off run (v=0).
# Not covered here (short prompts, draft context never full): run opt/multislot/mtp_room_test.sh as well, the four-agent
# draft-room and draft-restore test at the real sizes (~1.5 min, one server, implementation10.md).
Q=$MODELS_DIR/qwen4; D=$Q/results; B=${SBIN:-$Q/bin_wip_t40_ur}; O=$D/state_func.txt
C="GGML_CUDA_CUBLAS_SHARED=1 LLAMA_MTP_N_UBATCH=64 GGML_CUDA_TOP_K_SAMPLE=1 LLAMA_GRAPH_CAPTURE_ON_CHANGE=64 GGML_CUDA_GRAPH_EVICT_MS=1000 GGML_CUDA_MMQ_ID_J_SCALE=200"
U="GGML_META_AR_OVERLAP=1 LLAMA_QSA_SEL_CHUNK=128 LLAMA_MTP_PROMPT_TAIL=16384"
T15="LLAMA_TNS_LAZY_LOGITS=1 GGML_CUDA_GRAPH_ADOPT_MS=50 GGML_SCHED_REALLOC_LAZY_SYNC=1"
. <(sed -n '/^T5=(/p; /^F=(/p' $Q/opt/pp977.sh)
echo "--- state round trip, set [${FON:?}] vs [${FOFF:?}], $(date '+%F %T') $(basename $B) ${XF:-} ${XARGS:-}" >> $O
for z in 1 0; do
  pgrep -x llama-server >/dev/null && { echo "a server is already running, stopped" >> $O; exit 1; }
  SL=$D/server_state_func_$z.log
  env "${F[@]}" "${T5[@]}" $C $U $T15 LLAMA_SPLIT_LANES=3 LLAMA_QSA_SPLIT_INDEXER=2 ${XF:-} $([ $z = 1 ] && echo "$FON" || echo "$FOFF") BIN=$B NMAX=1 CTX=${CTX:-262144} $Q/serve_qwen4.sh -ub 512 --backend-sampling --slot-save-path $Q/prompts/slot_save/ ${XARGS:-} > $SL 2>&1 &
  ok=0; for i in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; pgrep -x llama-server >/dev/null || [ $i -lt 5 ] || break; sleep 1; done
  [ $ok = 1 ] || { echo "compact=$z LOAD FAILED" >> $O; exit 1; }
  Z=$z python3 - >> $O 2>> $Q/prompts/state_func_err.txt <<'PY'
import json, urllib.request, hashlib, os, threading, time
U="http://127.0.0.1:8081/completion"; t=open("$MODELS_DIR/qwen4/prompts/prompt_20k.txt", encoding="utf-8").read()
A=t+"\n\nResuma o texto acima em três frases."; Bp="Lista de compras e notas soltas, sem relação com o resto.\n"+t[::-1][:12000]+"\n\nDiga em uma frase do que trata o trecho acima."
h=lambda s: hashlib.md5(s.encode()).hexdigest()[:8]
def req(name, prompt, slot=0, out=None):
    b={"prompt":prompt,"id_slot":slot,"cache_prompt":True,"temperature":0,"n_predict":64}
    d=json.load(urllib.request.urlopen(urllib.request.Request(U, data=json.dumps(b).encode(), headers={"content-type":"application/json"}), timeout=600))
    line=f"v={os.environ['Z']} {name:26s} prompt_n {d['timings']['prompt_n']:6d} cached {d.get('tokens_cached',0):6d} content {h(d['content'])}"
    if out is None: print(line)
    else: out.append(line)
req("A first", A); req("B (evicts A to RAM)", Bp); req("A again (from the cache)", A); req("A suffix changed", A+" Em português."); req("B again", Bp)
res=[]; th=[threading.Thread(target=req, args=("A on slot 1, concurrent", A+" Seja breve.", 1, res)), threading.Thread(target=req, args=("B on slot 2, concurrent", Bp+" Seja breve.", 2, res))]
# A first: the arrival order decides what the prompt cache holds for the second one
th[0].start(); time.sleep(0.15); th[1].start(); [x.join() for x in th]; print("\n".join(sorted(res)))
req("A after the concurrent pair", A)
# two fresh prompts processed at once on two slots: their cells interleave, pools of cells that are not consecutive
def fresh(name, prompt, slot, out):
    b={"prompt":prompt,"id_slot":slot,"cache_prompt":False,"temperature":0,"n_predict":64}
    d=json.load(urllib.request.urlopen(urllib.request.Request(U, data=json.dumps(b).encode(), headers={"content-type":"application/json"}), timeout=600))
    out.append(f"v={os.environ['Z']} {name:26s} prompt_n {d['timings']['prompt_n']:6d} cached {d.get('tokens_cached',0):6d} content {h(d['content'])}")
res=[]; th=[threading.Thread(target=fresh, args=("fresh pair, slot 1", "Primeiro documento.\n"+t[:9000]+"\n\nResuma em duas frases.", 1, res)), threading.Thread(target=fresh, args=("fresh pair, slot 2", "Segundo documento.\n"+t[9000:18000]+"\n\nResuma em duas frases.", 2, res))]
th[0].start(); time.sleep(0.05); th[1].start(); [x.join() for x in th]; print("\n".join(sorted(res)))
req("A after the fresh pair", A)
# state file on disk: save A's slot, process B on it, restore the file, ask A again (the answer of "A first")
def slot(action, fn):
    r=json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:8081/slots/0?action={action}", data=json.dumps({"filename":fn}).encode(), headers={"content-type":"application/json"}), timeout=600))
    return r.get("n_saved", r.get("n_restored", -1))
fn=f"state_func_{os.environ['Z']}.bin"
n_s=slot("save", fn); req("B before the restore", Bp); n_r=slot("restore", fn)
print(f"v={os.environ['Z']} state file: saved {n_s} tokens, restored {n_r} tokens, {os.path.getsize('$MODELS_DIR/qwen4/prompts/slot_save/'+fn)/2**20:.0f} MiB")
req("A after the disk restore", A)
PY
  [ "$(tail -16 $O | grep -c "^v=$z ")" -ge 14 ] || echo "compact=$z INCOMPLETE: the server died or a request failed (server alive: $(pgrep -x llama-server | wc -l))" >> $O
  grep -c -i "prompt cache\|restor" $SL | sed "s/^/   log lines about the prompt cache (v=$z): /" >> $O
  SP=$(pgrep -x llama-server | head -1); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
echo "STATE FUNC DONE $(date +%T)" >> $O
