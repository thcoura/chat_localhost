"""Estouro com os 2 agentes ATIVOS: prompts de 335K (soma 670K) + geração longa,
para que nenhum slot fique ocioso quando o pool (675840) encher."""
import json, random, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
URL = "http://localhost:8080"; H = {"content-type": "application/json", "x-api-key": "x"}
W = "the river runs past old stone walls where merchants traded grain salt and copper".split()
PER = 335000

def tok(t):
    r = urllib.request.Request(URL + "/tokenize", data=json.dumps({"content": t}).encode(), headers=H)
    return len(json.load(urllib.request.urlopen(r))["tokens"])

def prompt(seed):
    r = random.Random(seed)
    n = (PER - 300) // tok(" ".join(r.choice(W) for _ in range(2000)))
    return "\n".join(" ".join(r.choice(W) for _ in range(2000)) for _ in range(n))

P = {s: prompt(s) for s in ("E", "F")}

def ask(tag):
    t = time.time()
    body = {"model": "qwen3.8-27b", "max_tokens": 12000, "messages": [{"role": "user", "content":
            P[tag] + "\n\nIgnore the text above. Write an extremely long, detailed novel chapter. Never stop."}]}
    req = urllib.request.Request(URL + "/v1/messages", data=json.dumps(body).encode(), headers=H)
    try:
        d = json.load(urllib.request.urlopen(req, timeout=36000))
        return f"{tag}: input={d['usage']['input_tokens']} out={d['usage']['output_tokens']} stop={d.get('stop_reason')} {time.time()-t:.0f}s"
    except urllib.error.HTTPError as e:
        return f"{tag}: HTTP {e.code} {e.read().decode()[:400]} {time.time()-t:.0f}s"
    except Exception as e:
        return f"{tag}: EXC {e!r} {time.time()-t:.0f}s"

with ThreadPoolExecutor(2) as ex:
    for line in ex.map(ask, ("E", "F")):
        print(line, flush=True)
