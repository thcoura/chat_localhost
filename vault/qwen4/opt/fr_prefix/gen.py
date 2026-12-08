import json, sys, urllib.request
url = sys.argv[1]; out = open(sys.argv[2], "w", encoding="utf-8")
for i, p in enumerate(json.load(open("prompts.json", encoding="utf-8"))):
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": 512, "temperature": 0.8, "seed": i}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    m = json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["message"]
    out.write(json.dumps({"prompt": p, "reasoning": m.get("reasoning_content") or "", "content": m.get("content") or ""}, ensure_ascii=False) + "\n"); out.flush()
    print(i, len(m.get("content") or ""), len(m.get("reasoning_content") or ""), flush=True)
