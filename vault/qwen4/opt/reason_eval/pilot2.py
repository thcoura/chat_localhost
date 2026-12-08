#!/usr/bin/env python3
# Is a seeded request on the budget path reproducible, alone and with other slots busy? Aggregate speed with 4 slots.
import json, urllib.request, time, os, threading
URL = "http://127.0.0.1:8081/v1/chat/completions"
CUE = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n"
Q = ("Find the number of ordered pairs (a,b) of positive integers with a <= 60 and b <= 60 such that "
     "a*b is divisible by 12 and a+b is divisible by 5. Put your final answer within \\boxed{}.")
Q2 = "Let N be the number of positive divisors of 2025^3 that are perfect squares. Find N. Put your final answer within \\boxed{}."
def ask(q, extra, seed=11, max_tokens=6000):
    body = {"messages": [{"role": "user", "content": q}], "max_tokens": max_tokens, "seed": seed, "cache_prompt": False}
    body.update(extra)
    d = json.load(urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(),
              headers={"content-type": "application/json"}), timeout=900))
    m = d["choices"][0]["message"]
    return (m.get("reasoning_content") or "", m.get("content") or "", d["usage"]["completion_tokens"])
big = {"reasoning_budget_tokens": 1000000, "reasoning_budget_message": CUE}
a = ask(Q, big); b = ask(Q, big)
print("budget path, alone, twice: identical =", a[:2] == b[:2], "tokens", a[2], b[2])
c = ask(Q, {"reasoning_budget_tokens": 300, "reasoning_budget_message": CUE})
cut = c[0].split("\n\nConsidering the limited time")[0]
print("capped run equals the uncapped run up to the cut:", a[0].startswith(cut), "cut chars", len(cut))
out = {}
def w(i, q, seed): out[i] = ask(q, big, seed=seed)
t = time.time()
th = [threading.Thread(target=w, args=(0, Q, 11))] + [threading.Thread(target=w, args=(i, Q2, 20 + i)) for i in (1, 2, 3)]
for x in th: x.start(); time.sleep(0.2)
for x in th: x.join()
dt = time.time() - t
print("budget path, with 3 other slots busy: identical to alone =", out[0][:2] == a[:2], "tokens", out[0][2])
tot = sum(out[i][2] for i in out)
print(f"4 slots: {tot} tokens in {dt:.1f} s = {tot/dt:.0f} tok/s aggregate")
n1 = ask(Q, {}); n2 = ask(Q, {})
print("backend path (no budget), alone, twice: identical =", n1[:2] == n2[:2])
