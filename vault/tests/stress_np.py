"""Stress do perfil multi-slot: prefill e decode concorrentes em formas variadas de lote.
Saída 0 = todos os pedidos OK; 1 = algum falhou (servidor caiu)."""
import json, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://localhost:8080/v1/messages"
H = {"content-type": "application/json", "x-api-key": "x"}
W = "the river runs past old stone walls where merchants traded grain salt and copper".split()


def call(content, max_tokens):
    body = {"model": "qwen3.8-27b", "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers=H)
    return json.load(urllib.request.urlopen(req, timeout=3600))["usage"]


def job(i, words, delay, max_tokens):
    time.sleep(delay)
    r = random.Random(i * 7919 + words)
    text = " ".join(r.choice(W) for _ in range(words))
    return call(f"[{i}] {text}\nWrite a long story about a lighthouse.", max_tokens)


rounds = [
    # (palavras por agente, atraso entre inícios, max_tokens): mistura prefill + decode
    [(2000 * (i + 1), i * 1.5, 300) for i in range(4)],
    [(50, 0, 300) for _ in range(4)],            # decode puro em lote de 4
    [(12000, i * 0.5, 200) for i in range(4)],   # prefill concorrente maior
    [(50, 0, 200) for _ in range(2)] + [(8000, 0, 200) for _ in range(2)],
]
try:
    for n, rd in enumerate(rounds):
        with ThreadPoolExecutor(len(rd)) as ex:
            res = list(ex.map(lambda a: job(a[0], *a[1]), enumerate(rd)))
        print(f"round {n}: ok {[u['output_tokens'] for u in res]}", flush=True)
except Exception as e:
    print(f"FAIL: {e!r}", flush=True)
    sys.exit(1)
