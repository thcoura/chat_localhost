#!/usr/bin/env python3
"""run_stress_live.py <out.jsonl> [port] [ids]: run_stress.py with streaming to live/live.log (same questions, seeds,
system prompt and slot pinning)."""
import json, os, sys, time
sys.path.insert(0, "$MODELS_DIR/p2p_dual_rtx5080/live"); import live
HERE = os.path.dirname(os.path.abspath(__file__))
port = sys.argv[2] if len(sys.argv) > 2 else "8081"
URL = f"http://localhost:{port}/v1/chat/completions"
ctx = open(os.environ.get("CTX_FILE", os.path.join(HERE, "context.txt")), encoding="utf-8").read()
qs = json.load(open(os.path.join(HERE, "questions.json"), encoding="utf-8"))
only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
out = open(sys.argv[1], "a", encoding="utf-8")
live.header(f"teste de estresse a ~637K: {len(qs)} perguntas")
for i, q in enumerate(qs):
    if only and q["id"] not in only:
        continue
    body = {"model": "qwen3.8-27b", "max_tokens": 16000, "seed": 1000 + i, "id_slot": 0, "cache_prompt": True,
            "messages": [{"role": "system", "content": ctx}, {"role": "user", "content": q["pergunta"]}]}
    t = time.time()
    try:
        d = live.chat(URL, body, f"pergunta {q['id']}: {q['pergunta'][:120]}"); err = None
    except Exception as e:
        d, err = {}, repr(e)
    dt = time.time() - t
    rec = {"id": q["id"], "t0": round(t, 2), "secs": round(dt, 1), "error": err, "usage": d.get("usage"), "timings": d.get("timings"),
           "finish": d.get("finish"), "answer": d.get("content", ""), "thinking": d.get("reasoning", "")}
    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
    print(f"{q['id']} {dt:.0f}s finish={rec['finish']} err={err} usage={d.get('usage')}", flush=True)
