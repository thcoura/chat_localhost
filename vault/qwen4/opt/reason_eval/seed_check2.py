#!/usr/bin/env python3
# Where do two identical seeded chat requests diverge? Backend path and budget path.
import json, urllib.request, os
URL = "http://127.0.0.1:8081/v1/chat/completions"
Q = ("Find the number of ordered pairs (a,b) of positive integers with a <= 60 and b <= 60 such that "
     "a*b is divisible by 12 and a+b is divisible by 5. Put your final answer within \\boxed{}.")
def ask(extra, n=6000, seed=11):
    body = {"messages": [{"role": "user", "content": Q}], "max_tokens": n, "seed": seed, "cache_prompt": False, "id_slot": 0}
    body.update(extra)
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(),
              headers={"content-type": "application/json"}), timeout=600))
    m = d["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + "|" + (m.get("content") or ""), d["usage"]["completion_tokens"]
for tag, extra in (("backend path", {}), ("budget path ", {"reasoning_budget_tokens": 1000000})):
    r = [ask(extra) for _ in range(3)]
    cp = [len(os.path.commonprefix([r[0][0], r[i][0]])) for i in (1, 2)]
    print(tag, "tokens", [x[1] for x in r], "chars", [len(x[0]) for x in r], "common prefix with run 1:", cp)
