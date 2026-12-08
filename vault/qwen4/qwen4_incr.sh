#!/usr/bin/env bash
# qwen4_incr.sh (2026-12-04): same protocol as decode_longctx/incr_ab.sh (cold prompt, three ~5K turns with 256 generated,
# temp 0) for Qwen4-35B-A3B configs, streamed to live/live.log. Results in results/incr.txt.
Q=$MODELS_DIR/qwen4; L=$Q/results/incr.txt
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
pgrep -x llama-server && { log "ABORT server running"; exit 1; }
for cfg in ${CFGS:-B A}; do
  case $cfg in
    A) ENV=(CTX=1048576); ARGS=(-ub 256 --n-cpu-moe 4 -ot 'blk\.(2[4-9]|3[0-9])\.ffn_(up|gate|down)_exps=CPU'); PROMPTS="p128k p300k p637k p1m";;
    B) ENV=(CTX=655360); ARGS=(-ub 256 -ts 57,43); PROMPTS="p128k p300k p637k";;
  esac
  env "${ENV[@]}" $Q/serve_qwen4.sh "${ARGS[@]}" > $Q/results/server_$cfg.log 2>&1 &
  ok=0; for i in $(seq 1 300); do curl -sf -m 2 http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; sleep 1; done
  log "$cfg load ok=$ok"
  [ $ok = 1 ] && python3 - "$cfg" "$PROMPTS" 2>&1 <<'PY' | while IFS= read -r l; do log "$l"; done
import sys, hashlib
sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/live"); import live
cfg, prompts = sys.argv[1], sys.argv[2].split()
code = open("$MODELS_DIR/p2p_dual_rtx5080/mtp/code_src.txt", encoding="utf-8").read()
chunks = [code[:17000], code[17000:26000] + code[:8000], code[8000:25000]]
live.header(f"Qwen4-35B-A3B config {cfg}: prefill frio + 3 turnos de 5K")
for P in prompts:
    path = "$MODELS_DIR/qwen4/ctx1m/context.txt" if P == "p1m" else f"$MODELS_DIR/p2p_dual_rtx5080/decode_longctx/prompts/{P}.txt"
    base = open(path, encoding="utf-8").read()
    try:
        d = live.complete("http://127.0.0.1:8081/completion", {"prompt": base, "n_predict": 1, "temperature": 0, "id_slot": 0, "cache_prompt": True}, f"{cfg} {P} frio")
        t = d["timings"]
    except Exception as e:
        print(f"{cfg} {P} cold FAILED {e!r}"); break
    print(f"{cfg} {P} cold prompt_n={t['prompt_n']} pp={t['prompt_per_second']:.1f} prompt_s={t['prompt_ms']/1000:.1f}")
    prompt = base
    for k, ch in enumerate(chunks):
        prompt += "\n\n<tool_output>\n" + ch + "\n</tool_output>\n"
        try:
            d = live.complete("http://127.0.0.1:8081/completion", {"prompt": prompt, "n_predict": 256, "temperature": 0, "id_slot": 0, "cache_prompt": True}, f"{cfg} {P} turno {k+1}")
            t = d["timings"]
        except Exception as e:
            print(f"{cfg} {P} turn{k+1} FAILED {e!r}"); break
        dn, da = t.get("draft_n", 0), t.get("draft_n_accepted", 0)
        print(f"{cfg} {P} turn{k+1} cache_n={t.get('cache_n')} prompt_n={t['prompt_n']} pp={t['prompt_per_second']:.1f} gen_n={t['predicted_n']} tg={t['predicted_per_second']:.1f} acc={da}/{dn} md5={hashlib.md5(d['content'].encode()).hexdigest()[:8]}")
        prompt += d["content"]
PY
  SP=$(ps -eo pid,args | awk '$2 ~ /llama-server$/ && $0 ~ /--port 8081/ {print $1}'); [ -n "$SP" ] && kill -INT $SP
  for i in $(seq 1 60); do pgrep -x llama-server >/dev/null || break; sleep 1; done
done
log "QWEN4 INCR DONE"
