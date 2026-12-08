#!/usr/bin/env python3
"""run_stress.py <out.jsonl>: asks every question of questions.json to the server on :8080 with the full
context (context.txt, ~637K tokens) as the system prompt.

- Same system prompt for every question and slot 0 pinned, so only the first request pays the prefill.
- Sampling = server defaults (temp 1.0, top-p 0.95, top-k 20), as the user runs the model, with a fixed seed
  per question (the same seed in both modes): any difference between modes comes from the numerics.
- max_tokens 16000 (context + output stays under the 675840 ctx).
Saves thinking, answer, usage, timings and wall time for each question.
"""
import json, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "http://localhost:8080/v1/chat/completions"
ctx = open(os.path.join(HERE, "context.txt"), encoding="utf-8").read()
qs = json.load(open(os.path.join(HERE, "questions.json"), encoding="utf-8"))
only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
out = open(sys.argv[1], "a", encoding="utf-8")
for i, q in enumerate(qs):
    if only and q["id"] not in only:
        continue
    body = {"model": "qwen3.8-27b", "max_tokens": 16000, "seed": 1000 + i, "id_slot": 0, "cache_prompt": True,
            "messages": [{"role": "system", "content": ctx}, {"role": "user", "content": q["pergunta"]}]}
    t = time.time()
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try:
        d = json.load(urllib.request.urlopen(req, timeout=36000))
        err = None
    except Exception as e:  # keep going, record the failure
        d, err = {}, repr(e)
    dt = time.time() - t
    msg = (d.get("choices") or [{}])[0].get("message", {})
    rec = {"id": q["id"], "secs": round(dt, 1), "error": err, "usage": d.get("usage"), "timings": d.get("timings"),
           "finish": (d.get("choices") or [{}])[0].get("finish_reason"),
           "answer": msg.get("content", ""), "thinking": msg.get("reasoning_content", "")}
    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
    print(f"{q['id']} {dt:.0f}s finish={rec['finish']} err={err} usage={d.get('usage')}", flush=True)
