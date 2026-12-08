#!/usr/bin/env python3
"""kv_residual_test.py OUT.json: does a temperature-0 answer on slot 0 change when another slot holds cells in the
unified KV cache? Fresh server expected. Sequence: A = prompt0 on slot 0; prompt1 on slot 1 (leaves its cells, idle
slots are not cleared with --no-cache-idle-slots); B = prompt0 on slot 0 again; C = prompt0 on slot 2."""
import hashlib, json, sys, urllib.request
sys.path.insert(0, "$MODELS_DIR/qwen4/opt/multislot")
P = "$MODELS_DIR/qwen4/prompts/prompt_20k.txt"
text = open(P, encoding="utf-8", errors="replace").read()
span = len(text) - 6000
prompts = [text[k * span // 3:k * span // 3 + 6000] + "\n\nResumo:" for k in range(4)]


def run(k, slot, n=2000):
    b = {"prompt": prompts[k], "n_predict": n, "temperature": 0, "seed": 42, "cache_prompt": False, "id_slot": slot, "stream": False}
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8081/completion", data=json.dumps(b).encode(),
                                                                headers={"content-type": "application/json"}), timeout=600))
    c = r["content"]
    return {"prompt": k, "slot": slot, "md5": hashlib.md5(c.encode()).hexdigest(), "tokens": r["tokens_predicted"], "text": c}


out = []
out.append(run(0, 0)); print("A", out[-1]["md5"][:8], flush=True)
out.append(run(1, 1)); print("other slot 1", out[-1]["md5"][:8], flush=True)
out.append(run(0, 0)); print("B", out[-1]["md5"][:8], flush=True)
out.append(run(0, 2)); print("C slot 2", out[-1]["md5"][:8], flush=True)
a, b = out[0]["text"], out[2]["text"]
i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), None)
print("A==B", out[0]["md5"] == out[2]["md5"], "first diff char", i, "A==C", out[0]["md5"] == out[3]["md5"])
json.dump(out, open(sys.argv[1], "w"))
