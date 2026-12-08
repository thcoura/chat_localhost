"""Pool unificado estourado: soma de 2 agentes > ctx. Cenário 1 sequencial, cenário 2 concorrente."""
import json, random, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
URL = "http://localhost:8080"; H = {"content-type": "application/json", "x-api-key": "x"}
W = "the river runs past old stone walls where merchants traded grain salt and copper".split()
PER = 400000

def tok(t):
    r = urllib.request.Request(URL + "/tokenize", data=json.dumps({"content": t}).encode(), headers=H)
    return len(json.load(urllib.request.urlopen(r))["tokens"])

def prompt(seed):
    r = random.Random(seed); code = str(r.randint(100000, 999999))
    n = (PER - 300) // tok(" ".join(r.choice(W) for _ in range(2000)))
    parts = [" ".join(r.choice(W) for _ in range(2000)) for _ in range(n)]
    parts.insert(n // 2, f"\nIMPORTANT FACT: the secret vault code is {code}.\n")
    return "\n".join(parts) + "\n\nWhat is the secret vault code? Answer with the number only.", code

P = {s: prompt(s) for s in ("A", "B", "C", "D")}

def ask(tag):
    text, code = P[tag]; t = time.time()
    body = {"model": "qwen3.8-27b", "max_tokens": 3000, "messages": [{"role": "user", "content": text}]}
    req = urllib.request.Request(URL + "/v1/messages", data=json.dumps(body).encode(), headers=H)
    try:
        d = json.load(urllib.request.urlopen(req, timeout=36000))
        txt = "".join(c.get("text", "") for c in d["content"] if c["type"] == "text")
        u = d["usage"]
        return f"{tag}: input={u['input_tokens']} cache_read={u.get('cache_read_input_tokens')} ok={code in txt} {time.time()-t:.0f}s"
    except urllib.error.HTTPError as e:
        return f"{tag}: HTTP {e.code} {e.read().decode()[:300]} {time.time()-t:.0f}s"
    except Exception as e:
        return f"{tag}: EXC {e!r} {time.time()-t:.0f}s"

print("== cenário 1: sequencial A(400K) -> B(400K) -> A de novo", flush=True)
for tag in ("A", "B", "A"):
    print(ask(tag), flush=True)
print("== cenário 2: concorrente C(400K) + D(400K)", flush=True)
with ThreadPoolExecutor(2) as ex:
    for line in ex.map(ask, ("C", "D")):
        print(line, flush=True)
