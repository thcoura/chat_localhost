#!/usr/bin/env python3
# Does a fixed seed repeat the same text on this server? Raw /completion, temperature 0.8 and 1.0, short and long.
import json, urllib.request, hashlib, sys
URL = "http://127.0.0.1:8081/completion"
P = open("$MODELS_DIR/qwen4/prompts/prompt_20k.txt", encoding="utf-8").read()[:6000] + "\n\nResumo:"
def ask(n, temp, slot=None, seed=42):
    body = {"prompt": P, "n_predict": n, "seed": seed, "temperature": temp, "cache_prompt": False}
    if slot is not None: body["id_slot"] = slot
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(),
              headers={"content-type": "application/json"}), timeout=300))
    return hashlib.md5(d["content"].encode()).hexdigest()[:8], d.get("id_slot"), d["timings"].get("draft_n"), d["timings"].get("draft_n_accepted")
for n, temp in ((64, 0.8), (400, 0.8), (400, 1.0)):
    r = [ask(n, temp, slot=0) for _ in range(3)]
    print(f"n={n} temp={temp} slot 0 x3:", [x[0] for x in r], "same" if len({x[0] for x in r}) == 1 else "DIFFERENT", "draft", r[0][2], r[0][3])
r = [ask(400, 0.8, slot=s) for s in (0, 1, 2, 3)]
print("n=400 temp=0.8 slots 0..3:", [x[0] for x in r], "same" if len({x[0] for x in r}) == 1 else "DIFFERENT")
r = [ask(400, 0.8) for _ in range(3)]
print("n=400 temp=0.8 no slot given x3:", [(x[0], x[1]) for x in r])
