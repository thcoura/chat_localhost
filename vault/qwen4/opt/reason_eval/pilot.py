#!/usr/bin/env python3
# Functional pilot of the reasoning budget on the local server: same seed with and without a budget.
import json, urllib.request, time, sys
URL = "http://127.0.0.1:8081/v1/chat/completions"
CUE = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"
Q = ("Find the number of ordered pairs (a,b) of positive integers with a <= 60 and b <= 60 such that "
     "a*b is divisible by 12 and a+b is divisible by 5. Put your final answer within \\boxed{}.")
def ask(extra, seed=11, max_tokens=6000):
    body = {"messages": [{"role": "user", "content": Q}], "max_tokens": max_tokens, "seed": seed, "cache_prompt": False}
    body.update(extra)
    t = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(),
              headers={"content-type": "application/json"}), timeout=600))
    m = d["choices"][0]["message"]; tm = d.get("timings", {})
    return {"reasoning": m.get("reasoning_content") or "", "content": m.get("content") or "",
            "finish": d["choices"][0].get("finish_reason"), "n": d["usage"]["completion_tokens"],
            "tps": round(tm.get("predicted_per_second", 0)), "wall": round(time.time() - t, 1)}
def show(tag, r):
    print(f"{tag}: finish={r['finish']} tokens={r['n']} tok/s={r['tps']} wall={r['wall']}s reasoning_chars={len(r['reasoning'])} "
          f"content_tail={r['content'][-70:]!r}")
a = ask({});                                   show("no budget      ", a)
b = ask({"reasoning_budget_tokens": 100000});  show("budget 100000   ", b)
c = ask({"reasoning_budget_tokens": 300, "reasoning_budget_message": CUE}); show("budget 300 + cue", c)
d = ask({"reasoning_budget_tokens": 300});     show("budget 300      ", d)
print("no budget == budget 100000 (reasoning, content):", a["reasoning"] == b["reasoning"], a["content"] == b["content"])
k = min(len(a["reasoning"]), len(c["reasoning"]))
import os
common = len(os.path.commonprefix([a["reasoning"], c["reasoning"]]))
print(f"common prefix no-budget vs budget-300: {common} chars of {len(c['reasoning'])} in the capped run")
print("capped reasoning tail:", repr(c["reasoning"][-160:]))
print("capped (no cue) reasoning tail:", repr(d["reasoning"][-80:]))
e = ask({"reasoning_effort": "xhigh"}); show("xhigh           ", e)
f = ask({"reasoning_effort": "low"});   show("low             ", f)
