"""Pool cheio: 4 agentes concorrentes com agulha cada, somando ~ctx inteiro."""
import json, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
URL = "http://localhost:8080"; H = {"content-type": "application/json", "x-api-key": "x"}
W = "the river runs past old stone walls where merchants traded grain salt and copper".split()
per = int(sys.argv[1])  # tokens por agente

def tok(t):
    r = urllib.request.Request(URL + "/tokenize", data=json.dumps({"content": t}).encode(), headers=H)
    return len(json.load(urllib.request.urlopen(r))["tokens"])

def job(i):
    r = random.Random(i); code = str(r.randint(100000, 999999))
    chunk = " ".join(r.choice(W) for _ in range(2000)); n = (per - 300) // tok(chunk)
    parts = [" ".join(r.choice(W) for _ in range(2000)) for _ in range(n)]
    parts.insert(n // 2, f"\nIMPORTANT FACT: the secret vault code is {code}.\n")
    body = {"model": "qwen3.8-27b", "max_tokens": 3000, "messages": [{"role": "user",
            "content": "\n".join(parts) + "\n\nWhat is the secret vault code? Answer with the number only."}]}
    t = time.time()
    req = urllib.request.Request(URL + "/v1/messages", data=json.dumps(body).encode(), headers=H)
    d = json.load(urllib.request.urlopen(req, timeout=36000))
    txt = "".join(c.get("text", "") for c in d["content"] if c["type"] == "text")
    return f"agente {i}: input={d['usage']['input_tokens']} ok={code in txt} got={txt.strip()!r} {time.time()-t:.0f}s"

with ThreadPoolExecutor(4) as ex:
    for line in ex.map(job, range(4)):
        print(line, flush=True)
