"""Bench do perfil multi-slot: decode 1 vs 4 concorrentes, retenção de cache, slot > ctx/4."""
import json, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://localhost:8080/v1/messages"
H = {"content-type": "application/json", "x-api-key": "x"}
W = ("the river runs past old stone walls where merchants traded grain salt and copper "
     "while children watched boats drift slowly under bridges built centuries ago").split()


def call(content, max_tokens=400, system=None):
    body = {"model": "qwen3.8-27b", "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}]}
    if system:
        body["system"] = system
    t = time.time()
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers=H)
    d = json.load(urllib.request.urlopen(req, timeout=36000))
    return d["usage"], time.time() - t


def filler(n_words, seed):
    r = random.Random(seed)
    return " ".join(r.choice(W) for _ in range(n_words))


GEN = "Write a long, detailed story about a lighthouse keeper. Keep writing; do not stop early."

# 1) decode sozinho
u, dt = call(GEN, 400)
print(f"[1 agente]   out={u['output_tokens']} {u['output_tokens']/dt:.1f} tok/s ({dt:.1f}s)", flush=True)

# 2) 4 concorrentes
t = time.time()
with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(lambda i: call(f"[{i}] " + GEN, 400), range(4)))
dt = time.time() - t
tot = sum(r[0]["output_tokens"] for r in res)
print(f"[4 agentes]  out={tot} agregado {tot/dt:.1f} tok/s, por agente "
      f"{[round(r[0]['output_tokens']/r[1],1) for r in res]} ({dt:.1f}s)", flush=True)

# 3) retenção de cache: A (30K), B (30K), A de novo
sysA, sysB = filler(23000, 1), filler(23000, 2)
for tag, s in (("A", sysA), ("B", sysB), ("A de novo", sysA), ("B de novo", sysB)):
    u, dt = call("Say OK.", 50, system=s)
    print(f"[cache {tag:9}] input={u['input_tokens']} cache_read={u.get('cache_read_input_tokens')} {dt:.1f}s", flush=True)

# 4) um slot acima de ctx/4
big = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
u, dt = call(filler(big, 3) + "\nSay OK.", 20)
print(f"[slot grande] input={u['input_tokens']} ok ({dt:.0f}s)", flush=True)
